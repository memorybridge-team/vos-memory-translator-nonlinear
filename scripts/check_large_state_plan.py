"""CPU-only preparation audit. Does not run a predictor or write model states."""
import argparse
from collections import Counter
from pathlib import Path
import json

from prepare_large_transfer import read_plan, number, template
from vos_memory_inspector.state_training.storage import digest, sha256, save_json
from vos_memory_inspector.upstream import verify_sam2_checkout


def check(plan_path, output):
    plan = read_plan(plan_path)
    if plan.get('scope') != 'large_state_only' or plan.get('models') != ['large'] or set(plan['checkpoints']) != {'large'}:
        raise ValueError('Large-only extraction plan required')
    commit = verify_sam2_checkout(plan['sam2_repo'])
    checkpoint = plan['checkpoints']['large']
    if sha256(checkpoint['path']) != checkpoint['sha256']:
        raise ValueError('Large checkpoint changed since preparation')
    videos, masks = {}, {}
    roles, records = Counter(), 0
    seen, identities = set(), set()
    for job in plan['jobs']:
        a = job['alignment']
        if job['key'] != digest(a) or a['case_id'] != job['case']['case_id']:
            raise ValueError('case key/alignment mismatch')
        if job['key'] in seen:
            raise ValueError('duplicate extraction job')
        seen.add(job['key'])
        identities.add((job['case']['dataset'], a['video_id'], job['case']['training_role']))
        old = Path(job['original_path'])
        if not old.is_file() or Path(str(old) + '.writer.lock').exists():
            raise ValueError(f'original state missing or being written: {old}')
        if Path(str(old) + '.sha256').read_text().split()[0] != job['original_sha256']:
            raise ValueError('original state sidecar changed')
        video = job['video_dir']
        if video not in videos:
            rgb = sorted([p for p in Path(video).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg')], key=number)
            videos[video] = (rgb, [number(p) for p in rgb], digest([p.name for p in rgb]))
        rgb, ids, frame_hash = videos[video]
        if len(ids) != len(set(ids)) or len(ids) != job['num_frames'] or frame_hash != a['frame_map_sha256']:
            raise ValueError('RGB timeline changed')
        if ids[a['prompt_runtime_index']] != a['prompt_frame_id'] or ids[a['switch_runtime_index']] != a['switch_frame_id']:
            raise ValueError('official/runtime frame mapping changed')
        mask = job['prompt_mask']
        if mask not in masks:
            masks[mask] = sha256(mask)
        if masks[mask] != a['prompt_mask_sha256']:
            raise ValueError('prompt mask changed')
        if a['seed'] != 7:
            raise ValueError('unexpected collection seed')
        policy = a['memory_policy']
        if (policy.get('cache_mode'), policy.get('active_memory_only'), policy.get('num_maskmem'),
                policy.get('max_obj_ptrs_in_encoder')) != ('state_only', True, 7, 16):
            raise ValueError('unsupported reference memory policy')
        roles[job['case']['training_role']] += 1
        records += job['records']
    train = {(d, v) for d, v, role in identities if role == 'train'}
    valid = {(d, v) for d, v, role in identities if role == 'validation'}
    if train & valid or not train or not valid:
        raise ValueError('train/validation membership mismatch')
    jobs = plan['jobs']
    samples = {jobs[0]['key']: jobs[0], jobs[-1]['key']: jobs[-1]}
    for predicate in (lambda j: j['case']['dataset'] == 'LVOS v2', lambda j: j['alignment']['prompt_runtime_index'] > 0):
        sample = next((j for j in jobs if predicate(j)), None)
        if sample:
            samples[sample['key']] = sample
    for sample in samples.values():
        template(sample)  # Full SHA and tensor metadata validation on representative originals.
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('preparation check must not initialize CUDA')
    state_files = sum(1 for _ in (Path(plan['output_root']) / 'states' / 'large').glob('**/*.pt'))
    report = dict(status='state_outputs_present' if state_files else 'prepared_only',
        scope='large_state_only', model_id='sam2.1-large',
        cases=len(jobs), roles=dict(roles), videos=len(videos), original_tensor_samples_checked=len(samples),
        plan_sha256=sha256(plan_path), checkpoint_sha256=checkpoint['sha256'], upstream_commit=commit,
        physical_gpu_index=1, output_root=plan['output_root'],
        estimated_raw_state_bytes=records * (64*64*64*2 + 256*4 + 4 + 8 + 8 + 1 + 1),
        cuda_initialized=False, state_files_present=state_files)
    save_json(output, report)
    print(json.dumps(report))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    check(args.plan, args.output)
