#!/usr/bin/env python3
"""Training cases for the mask-path study (2026-11-13). One .pt per case.

For MOSEv2 fit cases (one per video, switch <= --max-switch, hash order): run SAM 2.1 Small from the prompt
frame of the cached pair (GT mask) to the switch, export the active records, and keep per record
  x      Small's memory record (bf16)            p      Small's object pointer
  mask   Small's stored pred_masks (256x256 logits, what SAM 2 keeps beside the record)
  y_rm   Base+'s memory encoder on Base+'s backbone feature of that frame and Small's own encoder input
         (mask and object score): Base+'s record for Small's track
Base+'s own records stay in the flat arrays of the design review. Small's records are checked against the
cached source records of the same case where the timelines match.
"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import unseen_eval as U
from jf_eval import LazyFrames, video_paths
from struct_eval import Capture
from vos_memory_inspector.sam2_state import canonicalize_sam2_inference_state
from vos_memory_inspector.vos_metrics import read_indexed_png

ROOT = Path('/workspace/cmmt-design-review-20261104/data/fit')
CK = Path('/workspace/j700qtcgrg/CMMT/checkpoints')
DEV = os.environ.get('GEN_DEVICE', 'cuda')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', type=int, default=2500)
    ap.add_argument('--max-switch', type=int, default=150)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = torch.load(ROOT / 'meta.pt', map_location='cpu', weights_only=False)
    owner = meta['case_id'].numpy(); frame = meta['frame'].numpy(); cond = meta['cond'].numpy().astype(bool)
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]]); ends = np.r_[starts[1:], len(owner)]
    spans = {int(owner[s]): (int(s), int(e)) for s, e in zip(starts, ends)}
    rows = [(i, c) for i, c in enumerate(meta['cases']) if c['dataset'] == 'MOSEv2' and 1 <= c['runtime_switch'] <= args.max_switch]
    rows.sort(key=lambda r: hashlib.sha256(f"mask|{r[1]['video_id']}|{r[1]['case_id']}".encode()).hexdigest())
    chosen, seen = [], set()
    for i, c in rows:
        if c['video_id'] in seen:
            continue
        seen.add(c['video_id']); chosen.append((i, c))
        if len(chosen) >= args.cases:
            break
    (out / 'cases.json').write_text(json.dumps([dict(index=i, **c) for i, c in chosen]))
    from sam2.build_sam import build_sam2_video_predictor
    small = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml', str(CK / 'sam2.1_hiera_small.pt'), device=DEV)
    base = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_b+.yaml', str(CK / 'sam2.1_hiera_base_plus.pt'), device=DEV)
    fa = os.open(ROOT / 'src_sp.i16', os.O_RDONLY)
    rec = 64 * 64 * 64 * 2
    checked = dict(equal=0, differ=0, skipped=0)
    for n, (ci, c) in enumerate(chosen):
        path = out / f'{ci:06d}.pt'
        if path.exists():
            continue
        t0 = time.monotonic()
        try:
            s0, e0 = spans[ci]
            prompt_frames = frame[s0:e0][cond[s0:e0]]
            f0, switch, obj = int(prompt_frames.min()), int(c['runtime_switch']), int(c['object_id'])
            paths, gt = video_paths(c['dataset'], c['video_id'])
            prompt = read_indexed_png(gt / (paths[f0].stem + '.png')) == obj
            frames = LazyFrames(paths, small.image_size)
            state = U.fresh(small, frames)
            cap = Capture(small)
            try:
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    small.add_new_mask(state, frame_idx=f0, obj_id=1, mask=torch.as_tensor(prompt, dtype=torch.bool))
                    exported = None
                    for f, _, _ in small.propagate_in_video(state, start_frame_idx=f0, max_frame_num_to_track=switch - f0):
                        if f == switch:
                            exported = U.active_state(canonicalize_sam2_inference_state(state, switch_frame=f, strict=True))
                            kept = exported.frame_indices[0, 0].tolist()
                            mem = state['output_dict_per_obj'][0]
                            stored = [(mem['cond_frame_outputs'].get(k) or mem['non_cond_frame_outputs'][k])['pred_masks'] for k in kept]
                            inputs = {k: cap.data[k] for k in kept}
                        store = state['output_dict_per_obj'][0]['non_cond_frame_outputs']
                        for old in [k for k in store if k < f - 17]:
                            del store[old]
                        cap.prune(f)
            finally:
                cap.close()
            x = exported.spatial_memory[0, 0].clone()
            kept = [int(k) for k in exported.frame_indices[0, 0].tolist()]
            is_cond = exported.is_conditioning[0, 0].clone()
            bframes = LazyFrames(paths, base.image_size)
            y = torch.empty_like(x)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                for k, f in enumerate(kept):
                    item = inputs[f]
                    vision = base.forward_image(bframes[f][None].to(DEV))
                    _, feats, _, sizes = base._prepare_backbone_features(vision)
                    m, _ = base._encode_new_memory(current_vision_feats=feats, feat_sizes=sizes, pred_masks_high_res=item['mask'].to(DEV),
                                                   object_score_logits=item['score'].to(DEV), is_mask_from_pts=item['pts'])
                    y[k] = m[0].to(torch.bfloat16).cpu()
            masks = torch.stack([m.reshape(256, 256).float() for m in stored]).half()
            scores = torch.stack([inputs[f]['score'].reshape(-1)[0] for f in kept])
            # check against the cached Small records when the record frames match
            cached_frames = frame[s0:e0].tolist()
            if cached_frames == kept:
                z = np.empty((e0 - s0, 64, 64, 64), np.int16); os.preadv(fa, [memoryview(z)], s0 * rec)
                same = torch.equal(torch.from_numpy(z).view(torch.bfloat16), x.to(torch.bfloat16))
                checked['equal' if same else 'differ'] += 1
            else:
                checked['skipped'] += 1
            torch.save(dict(case=c, index=ci, prompt_frame=f0, switch=switch, frames=torch.tensor(kept), cond=is_cond,
                            x=x.to(torch.bfloat16), p=exported.object_pointer[0, 0].float().clone(), y_rm=y, mask=masks, score=scores,
                            num_frames=len(paths)), path)
            print(n, c['case_id'], len(kept), f'{time.monotonic() - t0:.1f}s', checked, flush=True)
        except Exception as error:
            print('FAILED', c['case_id'], type(error).__name__, str(error)[:200], flush=True)
    print('done', checked, flush=True)


if __name__ == '__main__':
    main()
