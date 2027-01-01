"""Explicit, separate plan / collect / index steps. Planning never imports SAM2."""
from collections import OrderedDict
from dataclasses import replace
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from vos_memory_inspector.state_training.storage import digest, save_json, sha256, writer_lock
from vos_memory_inspector.model_state_transfer import INDEX_SCHEMA, PAIR_SCHEMA

MODELS = {'tiny': 't', 'small': 's', 'large': 'l'}


class StreamingFrames:
    """Pinned SAM2 JPEG preprocessing with a one-frame CPU cache."""
    def __init__(self, paths, image_size):
        import torch
        self.paths, self.image_size = paths, image_size
        self.mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
        self.cached = None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from sam2.utils.misc import _load_img_as_tensor
        if self.cached is None or self.cached[0] != index:
            image, _, _ = _load_img_as_tensor(self.paths[index], self.image_size)
            image = image.float()
            image.sub_(self.mean).div_(self.std)
            self.cached = index, image
        return self.cached[1]


def streaming_runtime(predictor, rgb):
    """Mirror the pinned no-warmup initializer, replacing only JPEG storage.

    Based on vos_memory_inspector.sam2_state.init_sam2_inference_state_without_warmup.
    Long LVOS videos must not allocate all resized frames in RAM at once.
    """
    import torch
    from PIL import Image
    with Image.open(rgb[0]) as image:
        width, height = image.size
    return dict(images=StreamingFrames(rgb, predictor.image_size), num_frames=len(rgb),
        offload_video_to_cpu=True, offload_state_to_cpu=True, video_height=height, video_width=width,
        device=predictor.device, storage_device=torch.device('cpu'), point_inputs_per_obj={},
        mask_inputs_per_obj={}, cached_features={}, constants={}, obj_id_to_idx=OrderedDict(),
        obj_idx_to_id=OrderedDict(), obj_ids=[], output_dict_per_obj={},
        temp_output_dict_per_obj={}, frames_tracked_per_obj={})


def read_json(path):
    return json.loads(Path(path).read_text())


def signed_json(path, value):
    value = dict(value, content_sha256=digest(value))
    save_json(path, value)
    return value


def read_plan(path):
    value = read_json(path)
    if value.get('content_sha256') != digest({k: v for k, v in value.items() if k != 'content_sha256'}):
        raise ValueError('plan content hash mismatch')
    return value


def number(path):
    return int(re.search(r'(\d+)$', Path(str(path)).stem).group(1))


def make_plan(args):
    source = read_json(args.index)
    if source.get('schema_version') != 'cmmt.official_state_training_index.v1' or source.get('state') != 'tensor_validated':
        raise ValueError('verified original official index required')
    if source.get('content_sha256') != digest({k: v for k, v in source.items() if k != 'content_sha256'}):
        raise ValueError('original index hash mismatch')
    base = args.data_base.resolve()
    root = args.output.resolve()
    if root.is_relative_to(base) or base.is_relative_to(root):
        raise ValueError('output must be separate from protected original data')
    if root.exists():
        raise ValueError('plan output already exists')
    jobs, video_maps = [], {}
    for e in source['entries']:
        c = e['case']
        dataset = 'MOSEv2' if c['dataset'] == 'MOSEv2' else 'LVOSv2'
        split = 'train' if c['training_role'] == 'train' else 'valid'
        raw_root = base / 'CMMT/data' / dataset / 'extracted' / split
        video = raw_root / 'JPEGImages' / c['video_id']
        if str(video) not in video_maps:
            rgb = sorted([p for p in video.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg')], key=number)
            ids = [number(p) for p in rgb]
            if len(ids) != len(set(ids)) or not ids:
                raise ValueError(f'empty or duplicate RGB timeline: {video}')
            video_maps[str(video)] = (rgb, ids)
        rgb, ids = video_maps[str(video)]
        prompt = ids.index(int(c['first_prompt_frame']))
        switch = ids.index(int(c['switch_frame']))
        if prompt != e['runtime_prompt_frame'] or switch != e['runtime_switch_frame'] or not 0 <= prompt <= switch < len(ids) - 1:
            raise ValueError(f'official/runtime timeline mismatch: {c["case_id"]}')
        masks = [p for p in (raw_root / 'Annotations' / c['video_id']).glob('*.png') if number(p) == ids[prompt]]
        if len(masks) != 1:
            raise ValueError(f'prompt mask missing or ambiguous: {c["case_id"]}')
        old = Path(e['path'])
        original = base / old.relative_to('/workspace')
        if not original.is_file() or not Path(str(original) + '.sha256').is_file():
            raise ValueError(f'original state missing: {original}')
        if Path(str(original) + '.sha256').read_text().split()[0] != e['sha256']:
            raise ValueError(f'original index/cache sidecar mismatch: {original}')
        alignment = dict(case_id=c['case_id'], video_id=c['video_id'], object_id=int(c['object_id']),
            prompt_runtime_index=prompt, switch_runtime_index=switch,
            prompt_frame_id=ids[prompt], switch_frame_id=ids[switch],
            frame_map_sha256=digest([p.name for p in rgb]), prompt_mask_sha256=sha256(masks[0]),
            seed=7, memory_policy=e['memory_policy'])
        jobs.append(dict(case=c, key=digest(alignment), alignment=alignment, video_dir=str(video),
            prompt_mask=str(masks[0]), num_frames=len(ids), original_path=str(original),
            original_sha256=e['sha256'], valid_indices=e['valid_indices'], records=e['records']))
    if [j['case']['case_id'] for j in jobs] != source['identity']['expected_case_ids']:
        raise ValueError('original case coverage mismatch')
    roles = {role: {(j['case']['dataset'], j['case']['video_id']) for j in jobs if j['case']['training_role'] == role}
             for role in ('train', 'validation')}
    if not roles['train'] or not roles['validation'] or roles['train'] & roles['validation']:
        raise ValueError('invalid train/validation video membership')
    checkpoint_root = base / 'CMMT/checkpoints'
    checkpoints = {m: dict(path=str(checkpoint_root / f'sam2.1_hiera_{m}.pt'),
        sha256=sha256(checkpoint_root / f'sam2.1_hiera_{m}.pt')) for m in MODELS}
    value = dict(schema_version='cmmt.large_transfer_plan.v1', original_index_sha256=sha256(args.index),
        output_root=str(root), sam2_repo=str(args.sam2_repo.resolve()), checkpoints=checkpoints,
        jobs=jobs, state_extraction_started=False, training_started=False)
    signed_json(root / 'plan.json', value)
    print(json.dumps(dict(cases=len(jobs), train=sum(j['case']['training_role'] == 'train' for j in jobs),
        validation=sum(j['case']['training_role'] == 'validation' for j in jobs), gpu_executed=False)))


def template(job):
    from vos_memory_inspector.split_state_cache import _load
    path = Path(job['original_path'])
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != job['original_sha256'] or Path(str(path) + '.sha256').read_text().split()[0] != checksum:
        raise ValueError(f'original state checksum mismatch: {path}')
    value = _load(raw)
    if value['metadata'].get('source_model_id') != 'sam2.1-small' or value['metadata'].get('cache_mode') != 'state_only':
        raise ValueError('original Small state required')
    s = value['source_canonical'].validate()
    a = job['alignment']
    if s.switch_frame != a['switch_runtime_index'] or tuple(map(int, s.object_ids)) != (a['object_id'],):
        raise ValueError('original state switch/object mismatch')
    cond = s.frame_indices[s.is_conditioning & s.validity].tolist()
    if cond != [a['prompt_runtime_index']] or s.valid_record_count() != job['records']:
        raise ValueError('original prompt/record alignment mismatch')
    return s, value['metadata']


def state_path(plan, model, job):
    return Path(plan['output_root']) / 'states' / model / job['key'][:2] / (job['key'] + '.pt')


def state_ref(plan, model, job):
    from vos_memory_inspector.split_state_cache import _load
    p = state_path(plan, model, job)
    checksum = sha256(p)
    if Path(str(p) + '.sha256').read_text().split()[0] != checksum:
        raise ValueError('state sidecar mismatch')
    value = _load(p.read_bytes())
    if (value.get('schema_version') != 'cmmt.model_state.v1' or value.get('alignment') != job['alignment'] or
            value.get('case_id') != job['case']['case_id'] or value.get('model_id') != 'sam2.1-' + model):
        raise ValueError('state identity/provenance mismatch')
    provenance = value['provenance']
    expected = plan['checkpoints'][model]['sha256'] if model != 'small' else job['original_sha256']
    if provenance.get('input_sha256') != expected:
        raise ValueError('state input/checkpoint identity mismatch')
    return dict(path=str(p), bytes=p.stat().st_size, sha256=checksum, model_id=value['model_id']), value['canonical_state']


def write_state(plan, model, job, state, provenance):
    from vos_memory_inspector.split_state_cache import _write_torch
    from vos_memory_inspector.state_schema import validate_paired_state_contract
    s, _ = template(job)
    validate_paired_state_contract(s, state)
    # Only tensors needed for training/continuation; no archived prediction masks.
    state = replace(state, metadata={k: v for k, v in state.metadata.items() if k != 'preserved_pred_masks'},
                    positional_information={'policy': 'regenerate_at_target'})
    p = state_path(plan, model, job)
    root = Path(plan['output_root'])
    _write_torch(root, p.relative_to(root).as_posix(), dict(schema_version='cmmt.model_state.v1',
        model_id='sam2.1-' + model, case_id=job['case']['case_id'], alignment=job['alignment'],
        provenance=provenance, canonical_state=state))


def select_snapshot(runtime, example, switch):
    """Export exactly the template's records, retaining the native slot order."""
    from vos_memory_inspector.sam2_state import canonicalize_sam2_inference_state
    from vos_memory_inspector.state_schema import validate_paired_state_contract
    frames = example.frame_indices[example.validity].tolist()
    if len(frames) != len(set(frames)):
        raise ValueError('duplicate template frame identities')
    per_obj = {}
    for key, obj in runtime['output_dict_per_obj'].items():
        per_obj[key] = {kind: {f: out for f, out in obj.get(kind, {}).items() if f in frames}
                        for kind in ('cond_frame_outputs', 'non_cond_frame_outputs')}
    snapshot = canonicalize_sam2_inference_state({**runtime, 'output_dict_per_obj': per_obj}, switch_frame=switch)
    # Object IDs can be stored as strings in historical LVOS caches.
    snapshot.object_ids = example.object_ids
    validate_paired_state_contract(example, snapshot)
    return snapshot


def collect(args):
    # This command is deliberately never called by setup, plan or index.
    import torch
    plan = read_plan(args.plan)
    root = Path(plan['output_root'])
    jobs = plan['jobs'][:args.limit] if args.limit else plan['jobs']
    model = args.model
    if model not in plan.get('models', MODELS):
        raise ValueError('model is outside this extraction plan')
    started, completed = time.monotonic(), 0
    with writer_lock(root / 'locks' / model):
        pending = []
        for job in jobs:
            if state_path(plan, model, job).exists():
                state_ref(plan, model, job)
                completed += 1
            else:
                pending.append(job)
        if model == 'small':
            for job in pending:
                s, md = template(job)
                write_state(plan, model, job, s, dict(input_sha256=job['original_sha256'],
                    original_metadata=md, checkpoint_provenance='historical_unknown_unless_recorded'))
                completed += 1
                save_json(root / 'progress-small.json', dict(completed=completed, selected=len(jobs), total=len(plan['jobs'])))
            return
        if not pending:
            return
        from vos_memory_inspector.upstream import verify_sam2_checkout
        commit = verify_sam2_checkout(plan['sam2_repo'])
        checkpoint = plan['checkpoints'][model]
        if sha256(checkpoint['path']) != checkpoint['sha256']:
            raise ValueError('SAM2 checkpoint changed since plan')
        sys.path.insert(0, plan['sam2_repo'])
        from sam2.build_sam import build_sam2_video_predictor
        from vos_memory_inspector.roundtrip import load_binary_prompt, _seed_everything
        predictor = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_' + MODELS[model] + '.yaml',
            checkpoint['path'], device=args.device)
        if predictor.num_maskmem != 7 or predictor.max_obj_ptrs_in_encoder != 16 or predictor.memory_temporal_stride_for_eval != 1:
            raise ValueError('unsupported SAM2 memory policy')
        groups = {}
        for job in pending:
            a = job['alignment']
            groups.setdefault((job['video_dir'], a['object_id'], a['prompt_runtime_index']), []).append(job)
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for (video, obj, prompt), group in groups.items():
                rgb = sorted([p for p in Path(video).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg')], key=number)
                for job in group:
                    if digest([p.name for p in rgb]) != job['alignment']['frame_map_sha256'] or sha256(job['prompt_mask']) != job['alignment']['prompt_mask_sha256']:
                        raise ValueError('RGB timeline or prompt changed since plan')
                examples = {j['alignment']['switch_runtime_index']: (j, template(j)[0]) for j in group}
                if len(examples) != len(group):
                    raise ValueError('duplicate switch in collection group')
                _seed_everything(7)
                runtime = streaming_runtime(predictor, rgb)
                predictor.add_new_mask(runtime, frame_idx=prompt, obj_id=obj, mask=load_binary_prompt(group[0]['prompt_mask'], obj))
                maximum = max(examples)
                reached = set()
                for frame, _, _ in predictor.propagate_in_video(runtime, start_frame_idx=prompt,
                        max_frame_num_to_track=maximum-prompt, reverse=False):
                    if frame in examples:
                        job, example = examples[frame]
                        snapshot = select_snapshot(runtime, example, frame)
                        write_state(plan, model, job, snapshot, dict(input_sha256=checkpoint['sha256'],
                            upstream_commit=commit, torch_version=str(torch.__version__), precision='autocast_bfloat16',
                            collector_sha256=sha256(__file__)))
                        reached.add(frame)
                        completed += 1
                        save_json(root / ('progress-' + model + '.json'), dict(completed=completed,
                            selected=len(jobs), total=len(plan['jobs']), elapsed_seconds=time.monotonic()-started))
                        print(f'{model}: {completed}/{len(jobs)}', flush=True)
                    if frame >= maximum:
                        break
                if reached != set(examples):
                    raise ValueError('SAM2 did not reach all switch frames')
                del runtime


def make_index(args):
    import torch
    from vos_memory_inspector.state_schema import validate_paired_state_contract
    plan = read_plan(args.plan)
    if plan.get('scope') == 'large_state_only':
        raise ValueError('Large-only extraction plan does not prepare translator training')
    root = Path(plan['output_root'])
    output = root / 'indexes' / (args.source + '-to-large')
    entries = []
    with writer_lock(root / 'locks' / ('index-' + args.source)):
        for job in plan['jobs']:
            refs, states = {}, {}
            for role, model in (('source', args.source), ('target', 'large')):
                refs[role], states[role] = state_ref(plan, model, job)
            valid = validate_paired_state_contract(states['source'], states['target'])
            direction = dict(source_model_id='sam2.1-' + args.source, target_model_id='sam2.1-large')
            path = output / (job['key'] + '.state-pair.json')
            refs = {role: {**ref, 'path': os.path.relpath(ref['path'], path.parent)} for role, ref in refs.items()}
            md = dict(job['alignment']['memory_policy'], **direction, video_id=job['case']['video_id'],
                object_id=job['alignment']['object_id'], num_frames=job['num_frames'])
            md['cache_mode'] = 'state_only'
            descriptor = dict(schema_version=PAIR_SCHEMA, case_id=job['case']['case_id'],
                state_root=os.path.relpath(root / 'states', path.parent), alignment=job['alignment'], metadata=md, **refs)
            save_json(path, descriptor)
            checksum = sha256(path)
            Path(str(path) + '.sha256').write_text(checksum + '\n')
            entries.append(dict(path=str(path), sha256=checksum, model_direction=direction, case=job['case'],
                valid_indices=torch.nonzero(valid).tolist(), records=int(valid.sum()),
                runtime_switch_frame=states['source'].switch_frame, memory_policy=job['alignment']['memory_policy']))
        signed_json(output / 'index.json', dict(schema_version=INDEX_SCHEMA, state='tensor_validated',
            model_direction=direction, entries=entries, synthetic_declared=False,
            identity=dict(expected_case_ids=[j['case']['case_id'] for j in plan['jobs']],
                original_index_sha256=plan['original_index_sha256'], plan_sha256=plan['content_sha256'])))
    print(json.dumps(dict(index=str(output / 'index.json'), cases=len(entries))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('plan')
    q.add_argument('--index', type=Path, required=True)
    q.add_argument('--data-base', type=Path, required=True)
    q.add_argument('--sam2-repo', type=Path, required=True)
    q.add_argument('--output', type=Path, required=True)
    q = sub.add_parser('collect')
    q.add_argument('--plan', type=Path, required=True)
    q.add_argument('--model', choices=MODELS, required=True)
    q.add_argument('--device', choices=('cuda', 'cuda:0', 'cuda:1'), default='cuda')
    q.add_argument('--limit', type=int)
    q = sub.add_parser('index')
    q.add_argument('--plan', type=Path, required=True)
    q.add_argument('--source', choices=('tiny', 'small'), required=True)
    args = p.parse_args()
    if getattr(args, 'limit', None) is not None and args.limit < 1:
        p.error('--limit must be positive')
    {'plan': make_plan, 'collect': collect, 'index': make_index}[args.command](args)


if __name__ == '__main__':
    main()
