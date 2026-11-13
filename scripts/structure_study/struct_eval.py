#!/usr/bin/env python3
"""unseen_eval with extra sources for the structure study (2026-11-13).

Extra sources, resolved per case:
  reenc      cond records = Base+'s own (prompt frame, GT mask); recent records = Base+'s memory encoder run on
             Base+'s backbone feature of that frame and Small's own mask and object score (the exact tensors Small's
             encoder saw). Pointers come from POINTER_SOURCE (default ftt). ORACLE: needs past RGB.
  reself     the same with Base+'s own masks; must reproduce the target records (sanity check only).
  ftsc       ftt + per-channel moment matching from GAINS_PATH.
  promote:<spec>  assemble <spec>, then mark Small's latest visible recent record (presence logit > 0) as a
             conditioning record, so Base+ keeps it for the rest of the video (RGB-free analogue of OLV's anchor).
  model:<k>  a translator from env MODEL_<K>_PATH (kind MODEL_<K>_KIND, default transformer); if it needs Small's
             masks (attribute `needs_masks`), they are passed in.
Output goes to $STRUCT_OUT/<tag>/cases (never into the design-review folder).
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
from torch.nn import functional as F

import unseen_eval as U
from jf_eval import Sources, assemble, parse_methods
from vos_memory_inspector.sam2_state import canonicalize_sam2_inference_state
from vos_memory_inspector.vos_metrics import load_official_metrics

OUT = Path(os.environ.get('STRUCT_OUT', '/workspace/translator-structure-20261113/unseen'))


class Capture:
    """Records the inputs of every memory-encoder call, keyed by frame (last call wins)."""

    def __init__(self, predictor):
        self.p, self.frame, self.data = predictor, None, {}
        self.orig = (predictor._run_single_frame_inference, predictor._run_memory_encoder, predictor._encode_new_memory)
        run, mem, enc = self.orig

        def run_w(*a, **k):
            self.frame = int(k['frame_idx'] if 'frame_idx' in k else a[2])
            return run(*a, **k)

        def mem_w(*a, **k):
            self.frame = int(k['frame_idx'] if 'frame_idx' in k else a[1])
            return mem(*a, **k)

        def enc_w(*a, **k):
            if self.frame is not None:
                self.data[self.frame] = dict(mask=k['pred_masks_high_res'].detach().float().cpu().clone(),
                                             score=k['object_score_logits'].detach().float().cpu().clone(),
                                             pts=bool(k['is_mask_from_pts']))
            return enc(*a, **k)
        predictor._run_single_frame_inference, predictor._run_memory_encoder, predictor._encode_new_memory = run_w, mem_w, enc_w

    def prune(self, frame):
        for f in [f for f in self.data if f < frame - 17]:
            del self.data[f]

    def close(self):
        self.p._run_single_frame_inference, self.p._run_memory_encoder, self.p._encode_new_memory = self.orig


def rollout(predictor, video, obj, start, end, switches, metrics):
    """unseen_eval.rollout plus the encoder inputs of each active record at each switch."""
    frames = U.Frames(video, predictor.image_size)
    state = U.fresh(predictor, frames)
    prompt = video.labels(start)[0] == obj
    scores, exported, anchors, inputs = {}, {}, {}, {}
    last = (start, prompt)
    cap = Capture(predictor)
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            predictor.add_new_mask(state, frame_idx=start, obj_id=1, mask=torch.as_tensor(prompt, dtype=torch.bool))
            for frame, ids, logits in predictor.propagate_in_video(state, start_frame_idx=start, max_frame_num_to_track=end - start):
                mask = (logits[0, 0] > 0).cpu().numpy()
                value = U.score(video, frame, mask, obj, metrics)
                if value is not None:
                    scores[frame] = value
                memory = state['output_dict_per_obj'][0]
                entry = memory['non_cond_frame_outputs'].get(frame) or memory['cond_frame_outputs'].get(frame)
                if entry is not None and float(entry['object_score_logits'].max()) > 0 and mask.any():
                    last = (frame, mask)
                if frame in switches:
                    exported[frame] = U.active_state(canonicalize_sam2_inference_state(state, switch_frame=frame, strict=True))
                    kept = exported[frame].frame_indices[0, 0].tolist()
                    inputs[frame] = {f: cap.data[f] for f in kept if f in cap.data}
                    mem = state['output_dict_per_obj'][0]
                    for f in kept:  # SAM 2's stored low-res mask beside each record: the mask model's input
                        entry_f = mem['cond_frame_outputs'].get(f) or mem['non_cond_frame_outputs'][f]
                        inputs[frame].setdefault(f, {})['stored'] = entry_f['pred_masks'].reshape(256, 256).float().cpu().clone()
                store = state['output_dict_per_obj'][0]['non_cond_frame_outputs']
                for old in [f for f in store if f < frame - 17]:
                    del store[old]
                cap.prune(frame)
    finally:
        cap.close()
    return scores, exported, anchors_fill(anchors, exported, last), inputs


def anchors_fill(anchors, exported, last):
    return anchors  # orig_lastvis is not used in this study


@torch.inference_mode()
def reencode(base, video, state, inputs):
    """Base+ memory encoder on Base+'s backbone feature of each record frame and the captured mask/score."""
    frames = U.Frames(video, base.image_size)
    out = state.spatial_memory[0, 0].clone()
    for k, frame in enumerate(state.frame_indices[0, 0].tolist()):
        if bool(state.is_conditioning[0, 0, k]):
            continue
        item = inputs[int(frame)]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            vision = base.forward_image(frames[int(frame)][None].cuda())
            _, feats, _, sizes = base._prepare_backbone_features(vision)
            m, _ = base._encode_new_memory(current_vision_feats=feats, feat_sizes=sizes, pred_masks_high_res=item['mask'].cuda(),
                                           object_score_logits=item['score'].cuda(), is_mask_from_pts=item['pts'])
        out[k] = m[0].to(torch.bfloat16).cpu()
    return out


class StructSources(Sources):
    def __init__(self, device):
        super().__init__(device)
        self.extra, self.models, self.gains = {}, {}, None

    def resolve(self, name, s, t):
        if name in ('reenc', 'reself'):
            _, p = super().resolve(os.environ.get('POINTER_SOURCE', 'ftt'), s, t)
            return self.extra[name].to(self.device).float(), p
        if name == 'ftsc':
            a, p = super().resolve('ftt', s, t)
            if self.gains is None:
                self.gains = {k: v.to(self.device) for k, v in torch.load(os.environ['GAINS_PATH'], weights_only=True).items() if torch.is_tensor(v)}
            g = self.gains
            shape = (1, -1, 1, 1)
            return g['mu_t'].view(shape) + g['gain'].view(shape) * (a - g['mu_h'].view(shape)), p
        if name.startswith('model:'):
            key = name[6:]
            if key not in self.models:
                from vos_memory_inspector.translator_artifact import load_learned_translator
                kind = os.environ.get(f'MODEL_{key.upper()}_KIND', 'transformer')
                self.models[key] = load_learned_translator(Path(os.environ[f'MODEL_{key.upper()}_PATH']), kind).to(self.device).float().eval()
            model = self.models[key]
            x, p = s.spatial_memory[0, 0].to(self.device).float(), s.object_pointer[0, 0].to(self.device).float()
            if getattr(model, 'needs_masks', False):
                a, b = model.translate_tensors(x[None, None], p[None, None], masks=self.extra['small_masks'][None, None].to(self.device),
                                               scores=self.extra['small_scores'][None, None].to(self.device))
            else:
                a, b = model.translate_tensors(x[None, None], p[None, None])
            return a[0, 0], b[0, 0]
        return super().resolve(name, s, t)


def promote(canonical, s):
    """Latest non-conditioning record with a visible object in the source becomes a conditioning record."""
    from dataclasses import replace
    cond = canonical.is_conditioning.clone()
    order = sorted(range(cond.shape[2]), key=lambda k: -int(s.frame_indices[0, 0, k]))
    for k in order:
        if bool(s.validity[0, 0, k]) and not bool(cond[0, 0, k]) and float(s.presence_logits[0, 0, k].max()) > 0:
            cond[0, 0, k] = True
            return replace(canonical, is_conditioning=cond).validate(), int(s.frame_indices[0, 0, k])
    return canonical, None


def low_res_masks(state, inputs):
    """Small's stored pred_masks per record (256x256 logits, kept by SAM 2 beside the record) and its object score."""
    masks, scores = [], []
    for k, frame in enumerate(state.frame_indices[0, 0].tolist()):
        item = inputs[int(frame)]
        masks.append(item['stored'].half().float())
        scores.append(item['score'].reshape(-1)[0])
    return torch.stack(masks), torch.stack(scores)


def run_case(args, video, name, obj, start, end, path, fractions, methods, sources, small, base, metrics):
    started = time.monotonic()
    points = {}
    for fraction in fractions:
        frame = min(max(start + round(fraction * (end - start)), start + 1), end - 1)
        points[str(round(fraction * 100))] = frame
    need = {p.removeprefix('promote:') for spec in methods.values() for p in spec}
    small_scores, source_states, _, small_inputs = rollout(small, video, obj, start, end, set(points.values()), metrics)
    base_scores, target_states, _, base_inputs = rollout(base, video, obj, start, end, set(points.values()), metrics)
    result = dict(dataset=args.dataset, video=name, object=obj, start=start, end=end, switches={})
    for label, switch in points.items():
        s, t = source_states[switch], target_states[switch]
        if not torch.equal(s.validity, t.validity) or not torch.equal(s.frame_indices, t.frame_indices):
            raise RuntimeError('source/target record mismatch')
        sources.extra = {}
        check = {}
        if 'reenc' in need:
            sources.extra['reenc'] = reencode(base, video, t, small_inputs[switch])
        if 'reself' in need:
            sources.extra['reself'] = reencode(base, video, t, base_inputs[switch])
            y = t.spatial_memory[0, 0].float()
            check['reself_max_abs'] = float((sources.extra['reself'].float() - y).abs().max())
        if any(p.startswith('model:') for p in need):
            sources.extra['small_masks'], sources.extra['small_scores'] = low_res_masks(s, small_inputs[switch])
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            canonicals = []
            for m, spec in methods.items():
                if spec[0].startswith('promote:'):
                    c, frame_p = promote(assemble(m, tuple(x.removeprefix('promote:') for x in spec), sources, s, t), s)
                    check[m + '_promoted'] = frame_p
                    canonicals.append((m, c, []))
                else:
                    canonicals.append((m, assemble(m, spec, sources, s, t), []))
        scored = U.continuations(base, video, canonicals, switch, obj, end, metrics)
        frames = list(range(switch + 1, end + 1))
        row = dict(switch=switch, small=U.summarize(small_scores, frames), base=U.summarize(base_scores, frames), check=check)
        row['trace'] = {m: [v.get(f, (None, None, None))[0] for f in frames] for m, v in dict(scored, small=small_scores, base=base_scores).items()}
        for method, values in scored.items():
            row[method] = U.summarize(values, frames)
        result['switches'][label] = row
    result['seconds'] = time.monotonic() - started
    path.write_text(json.dumps(result))
    line = result['switches'][next(iter(points))]
    gc.collect()
    torch.cuda.empty_cache()
    print(name, obj, {k: round(v['JF'], 3) for k, v in line.items() if isinstance(v, dict) and v.get('JF') is not None}, line['check'],
          f"{result['seconds']:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--method', action='append', required=True)
    parser.add_argument('--fractions', default='0.5')
    parser.add_argument('--max-videos', type=int)
    parser.add_argument('--names')
    parser.add_argument('--limit-cases', type=int)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('REVIEW_GPU_FRACTION', 0.4)))
    methods = parse_methods(args.method)
    fractions = [float(x) for x in args.fractions.split(',')]
    out = OUT / args.tag
    (out / 'cases').mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(dict(vars(args), env={k: v for k, v in os.environ.items() if k.startswith(('MODEL_', 'GAINS', 'POINTER'))}), indent=1))
    metrics, reason = load_official_metrics()
    if metrics is None:
        raise RuntimeError(reason)
    from sam2.build_sam import build_sam2_video_predictor
    small = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml', str(U.CHECKPOINTS / 'sam2.1_hiera_small.pt'), device='cuda')
    base = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_b+.yaml', str(U.CHECKPOINTS / 'sam2.1_hiera_base_plus.pt'), device='cuda')
    sources = StructSources(torch.device('cuda'))
    if args.dataset == 'm3vos':
        names = [x.strip() for x in (U.DATA / 'M3VOS-manual/data/ImageSets/val.txt').read_text().splitlines() if x.strip()]
    else:
        names = sorted(p.name for p in (U.DATA / 'PUMaVOS/extracted/PUBLIC_PUMaVOS/JPEGImages').iterdir() if p.is_dir())
    if args.max_videos:
        names = names[:args.max_videos]
    if args.names:
        names = args.names.split(',')
    failures, done = 0, 0
    for name in names:
        video = U.Video(args.dataset, name)
        for obj, start, end in video.objects():
            path = out / 'cases' / f'{name}_{obj}.json'
            if path.exists():
                continue
            if args.limit_cases is not None and done >= args.limit_cases:
                break
            try:
                run_case(args, video, name, obj, start, end, path, fractions, methods, sources, small, base, metrics)
                done += 1
            except Exception as error:
                print(f'CASE FAILED {name} {obj}: {type(error).__name__}: {str(error)[:300]}', flush=True)
                failures += 1
                gc.collect()
                torch.cuda.empty_cache()
    if failures:
        raise SystemExit(3)


if __name__ == '__main__':
    main()
