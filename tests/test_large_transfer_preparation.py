"""CPU-only fixtures for separate-state loading and preparation gates."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vos_memory_inspector.model_state_transfer import descriptor_stamp
from vos_memory_inspector.state_training.data import load_index, load_pair
from vos_memory_inspector.state_training.policy import TrainConfig
from vos_memory_inspector.state_training.preflight import inspect, validate_readiness
from vos_memory_inspector.state_training.storage import sha256, digest, save_json

spec = importlib.util.spec_from_file_location('large_prep', Path(__file__).parents[1] / 'scripts/prepare_large_transfer.py')
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


@pytest.fixture
def transfer(tmp_path, make_state):
    root = tmp_path / 'derived'
    jobs = []
    for i, role in enumerate(('train', 'validation')):
        state = make_state(torch.randn(1, 1, 2, 64, 64, 64).bfloat16(), torch.randn(1, 1, 2, 256))
        original = tmp_path / ('original' + str(i) + '.pt')
        torch.save(dict(schema_version='cmmt.prepared_handoff_case.v2', source_canonical=state,
            target_canonical=state, metadata=dict(cache_mode='state_only', source_model_id='sam2.1-small')), original)
        checksum = sha256(original)
        Path(str(original) + '.sha256').write_text(checksum)
        case = dict(case_id=str(i), dataset='LVOS v2', official_split='train' if i == 0 else 'valid',
            training_role=role, video_id='video' + str(i), object_id=0, switch_frame=900)
        alignment = dict(case_id=str(i), video_id=case['video_id'], object_id=0,
            prompt_runtime_index=0, switch_runtime_index=1, seed=7,
            memory_policy=dict(cache_mode='state_only', active_memory_only=True, num_maskmem=7, max_obj_ptrs_in_encoder=16))
        jobs.append(dict(case=case, key=digest(alignment), alignment=alignment, records=2, num_frames=3,
            original_path=str(original), original_sha256=checksum))
    plan = dict(output_root=str(root), checkpoints={m: dict(sha256='a'*64) for m in ('tiny', 'small', 'large')},
        original_index_sha256='b'*64, jobs=jobs)
    plan = prep.signed_json(root / 'plan.json', plan)
    for model in ('tiny', 'small', 'large'):
        for job in jobs:
            s, _ = prep.template(job)
            prep.write_state(plan, model, job, s, dict(input_sha256=job['original_sha256'] if model == 'small' else 'a'*64))
    return root, plan


@pytest.mark.parametrize('source', ['tiny', 'small'])
def test_full_separate_state_index_preflight_and_shared_large(transfer, source, monkeypatch):
    root, plan = transfer
    monkeypatch.setattr(torch.cuda, 'init', lambda: pytest.fail('CUDA must not initialize'))
    prep.make_index(SimpleNamespace(plan=root / 'plan.json', source=source))
    index_path = root / 'indexes' / (source + '-to-large') / 'index.json'
    index = load_index(index_path)
    value, stamp = load_pair(index.entries[0])
    assert value['metadata']['source_model_id'] == 'sam2.1-' + source
    assert value['metadata']['target_model_id'] == 'sam2.1-large'
    assert value['source_canonical'].switch_frame == 1
    assert index.entries[0]['case']['switch_frame'] == 900
    assert len(stamp) == 10
    descriptor = json.loads(Path(index.entries[0]['path']).read_text())
    large = (Path(index.entries[0]['path']).parent / descriptor['target']['path']).resolve()
    assert large == prep.state_path(plan, 'large', plan['jobs'][0])
    report = inspect(index, TrainConfig(workers=0))
    assert report['full_data_ready'] and report['checked_cases'] == 2
    validate_readiness(index, report)
    # State changes must invalidate the receipt even when descriptor is unchanged.
    with large.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='file changed'):
        validate_readiness(index, report)


def test_index_requires_every_state_and_rejects_wrong_provenance(transfer):
    root, plan = transfer
    large = prep.state_path(plan, 'large', plan['jobs'][0])
    large.unlink()
    with pytest.raises(FileNotFoundError):
        prep.make_index(SimpleNamespace(plan=root / 'plan.json', source='tiny'))
    assert not (root / 'indexes/tiny-to-large/index.json').exists()
    s, _ = prep.template(plan['jobs'][0])
    prep.write_state(plan, 'large', plan['jobs'][0], s, dict(input_sha256='wrong'))
    with pytest.raises(ValueError, match='checkpoint identity'):
        prep.make_index(SimpleNamespace(plan=root / 'plan.json', source='small'))


def test_original_checksum_and_prompt_fail_closed(transfer):
    _, plan = transfer
    job = plan['jobs'][0]
    with pytest.raises(ValueError, match='prompt/record'):
        prep.template({**job, 'alignment': {**job['alignment'], 'prompt_runtime_index': 1}})
    Path(job['original_path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        prep.template(job)


def test_descriptor_direction_and_alignment_fail_closed(transfer):
    root, plan = transfer
    prep.make_index(SimpleNamespace(plan=root / 'plan.json', source='tiny'))
    index = load_index(root / 'indexes/tiny-to-large/index.json')
    e = index.entries[0]
    path = Path(e['path'])
    descriptor = json.loads(path.read_text())
    descriptor['alignment']['prompt_runtime_index'] = 99
    save_json(path, descriptor)
    e['sha256'] = sha256(path)
    Path(str(path) + '.sha256').write_text(e['sha256'])
    with pytest.raises(ValueError, match='provenance mismatch'):
        load_pair(e)


def test_plan_hash_cannot_be_silently_changed(transfer):
    root, _ = transfer
    value = json.loads((root / 'plan.json').read_text())
    value['jobs'][0]['alignment']['seed'] = 8
    save_json(root / 'plan.json', value)
    with pytest.raises(ValueError, match='plan content hash'):
        prep.read_plan(root / 'plan.json')


def test_large_only_plan_rejects_other_models_and_training_index(transfer):
    root, plan = transfer
    unsigned = {k: v for k, v in plan.items() if k != 'content_sha256'}
    prep.signed_json(root / 'large-only.json', dict(unsigned, scope='large_state_only', models=['large']))
    for model in ('tiny', 'small'):
        with pytest.raises(ValueError, match='outside this extraction plan'):
            prep.collect(SimpleNamespace(plan=root / 'large-only.json', model=model, limit=None))
    with pytest.raises(ValueError, match='does not prepare translator training'):
        prep.make_index(SimpleNamespace(plan=root / 'large-only.json', source='tiny'))
    assert not (root / 'locks').exists()


def test_streaming_jpeg_matches_pinned_eager_loader(tmp_path):
    misc = pytest.importorskip('sam2.utils.misc')
    from PIL import Image
    import numpy as np
    for i in range(2):
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (11, 13, 3), dtype=np.uint8)).save(tmp_path / f'{i:05}.jpg')
    paths = sorted(tmp_path.glob('*.jpg'))
    lazy = prep.StreamingFrames(paths, 8)
    eager, height, width = misc.load_video_frames_from_jpg_images(str(tmp_path), 8, True, compute_device=torch.device('cpu'))
    assert (height, width) == (11, 13)
    assert len(lazy) == 2
    for i in (0, 1, 0):
        assert torch.equal(lazy[i], eager[i])
        assert lazy.cached[0] == i


def test_snapshot_uses_exact_template_frames(make_state):
    s = make_state(torch.randn(1, 1, 2, 4, 4, 4).bfloat16(), torch.randn(1, 1, 2, 6))
    def output(k):
        return dict(maskmem_features=s.spatial_memory[0, :, k], obj_ptr=s.object_pointer[0, :, k],
                    object_score_logits=s.presence_logits[0, :, k])
    runtime = dict(output_dict_per_obj={0: dict(cond_frame_outputs={0: output(0)},
        non_cond_frame_outputs={1: output(1), 9: output(1)})}, obj_idx_to_id={0: 0}, device='cpu')
    snapshot = prep.select_snapshot(runtime, s, 1)
    assert torch.equal(snapshot.frame_indices, s.frame_indices)
    assert torch.equal(snapshot.spatial_memory, s.spatial_memory)
    assert 9 in runtime['output_dict_per_obj'][0]['non_cond_frame_outputs']
    del runtime['output_dict_per_obj'][0]['non_cond_frame_outputs'][1]
    with pytest.raises(ValueError, match='axes must match'):
        prep.select_snapshot(runtime, s, 1)
