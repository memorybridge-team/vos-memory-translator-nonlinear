"""Contracts of the per-channel contrast gain (models/contrast_gain.py) and record promotion."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from vos_memory_inspector.models import TransformerStateTranslator, ResidualMLPStateTranslator
from vos_memory_inspector.models.contrast_gain import ContrastGainTranslator, ContrastStatistics
from vos_memory_inspector.record_promotion import promote_latest_visible_record
from vos_memory_inspector.state_schema import StateSpec
from vos_memory_inspector.translator_artifact import load_learned_translator

SPEC = StateSpec(feature_channels=8, height=8, width=8, pointer_dim=12)


def _model(kind=ResidualMLPStateTranslator, seed=1):
    model = kind(SPEC, SPEC)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    return model.eval()


def _records(n=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 1, n, 8, 8, 8, generator=g), torch.randn(1, 1, n, 12, generator=g)


def test_gain_one_equals_the_inner_model():
    inner = _model()
    model = ContrastGainTranslator(inner)
    x, p = _records()
    with torch.no_grad():
        a, q = inner.translate_tensors(x, p)
        b, r = model.translate_tensors(x, p)
    torch.testing.assert_close(a, b)
    assert torch.equal(q, r)


def test_gain_scales_spread_and_keeps_each_record_mean():
    inner = _model()
    gain = torch.linspace(0.5, 2.0, 8)
    model = ContrastGainTranslator(inner, gain)
    x, p = _records()
    with torch.no_grad():
        a, _ = inner.translate_tensors(x, p)
        b, _ = model.translate_tensors(x, p)
    torch.testing.assert_close(a.mean((-2, -1)), b.mean((-2, -1)), atol=1e-5, rtol=0)
    ratio = (b - b.mean((-2, -1), keepdim=True)).std((-2, -1)) / (a - a.mean((-2, -1), keepdim=True)).std((-2, -1))
    torch.testing.assert_close(ratio[0, 0], gain.expand(3, 8), atol=1e-4, rtol=0)


def test_fit_recovers_a_known_shrinkage():
    """Target = inner output with each channel's within-record spread scaled by s: the fit returns s."""
    inner = _model(TransformerStateTranslator)
    model = ContrastGainTranslator(inner)
    s = torch.linspace(1.05, 1.3, 8)
    batches = []
    for seed in range(3):
        x, _ = _records(4, seed)
        with torch.no_grad():
            out = inner._translate_frames(x[0, 0])
        m = out.mean((2, 3), keepdim=True)
        batches.append((x[0, 0], m + s[None, :, None, None] * (out - m)))
    gain = model.fit_gain(batches, source="synthetic")
    torch.testing.assert_close(gain, s, atol=1e-5, rtol=0)
    assert model.fit["records"] == 12


def test_statistics_reject_bad_shapes_and_flat_channels():
    stats = ContrastStatistics(8)
    with pytest.raises(ValueError):
        stats.update(torch.zeros(2, 8, 4, 4), torch.zeros(2, 8, 4, 5))
    stats.update(torch.zeros(2, 8, 4, 4), torch.randn(2, 8, 4, 4))
    with pytest.raises(ValueError, match="no spread"):
        stats.gain()


def test_padding_copies_the_source_and_bad_gains_are_refused():
    model = ContrastGainTranslator(_model(), torch.full((8,), 1.2))
    x, p = _records()
    validity = torch.tensor([[[True, False, True]]])
    with torch.no_grad():
        a, q = model.translate_handoff_tensors(x, p, validity)
    assert torch.equal(a[0, 0, 1], x[0, 0, 1])
    with pytest.raises(ValueError):
        ContrastGainTranslator(_model(), torch.tensor([1.0, -1.0] * 4))
    with pytest.raises(ValueError):
        ContrastGainTranslator(_model(), torch.ones(3))


def test_payload_round_trip(tmp_path):
    model = ContrastGainTranslator(_model(TransformerStateTranslator), torch.linspace(1.0, 1.2, 8),
                                   fit={"source": "test", "records": 1})
    path = tmp_path / "paired_translators.pt"
    torch.save({model.name: model.to_payload()}, path)
    loaded = load_learned_translator(path, "contrast_gain")
    x, p = _records()
    with torch.no_grad():
        torch.testing.assert_close(model.translate_tensors(x, p)[0], loaded.translate_tensors(x, p)[0], rtol=0, atol=0)
    assert loaded.fit == {"source": "test", "records": 1}


def test_from_artifact_wraps_with_unit_gain(tmp_path):
    inner = _model(TransformerStateTranslator)
    path = tmp_path / "paired_translators.pt"
    torch.save({"transformer": inner.to_payload()}, path)
    model = ContrastGainTranslator.from_artifact(path, "transformer")
    assert torch.equal(model.gain, torch.ones(8))


def test_promotion_marks_the_latest_visible_recent_record(make_state):
    x, p = _records(4)
    conditioning = torch.tensor([[[True, False, False, False]]])
    state = make_state(x.bfloat16(), p, conditioning=conditioning)
    presence = torch.tensor([10.0, 5.0, 3.0, -2.0]).view(1, 1, 4, 1)
    frames = torch.tensor([0, 7, 8, 9]).view(1, 1, 4)
    state = replace(state, presence_logits=presence, frame_indices=frames).validate()
    out, promoted = promote_latest_visible_record(state)
    assert promoted == [[8]]  # frame 9 is not visible, frame 8 is the latest visible
    assert out.is_conditioning[0, 0].tolist() == [True, False, True, False]
    assert torch.equal(out.spatial_memory, state.spatial_memory)
    assert out.metadata["promoted_to_conditioning"] == [[8]]


def test_promotion_leaves_an_object_without_visible_records_unchanged(make_state):
    x, p = _records(3)
    state = make_state(x.bfloat16(), p, conditioning=torch.tensor([[[True, False, False]]]))
    state = replace(state, presence_logits=torch.full((1, 1, 3, 1), -1.0),
                    frame_indices=torch.tensor([0, 1, 2]).view(1, 1, 3)).validate()
    out, promoted = promote_latest_visible_record(state)
    assert promoted == [[None]]
    assert torch.equal(out.is_conditioning, state.is_conditioning)


def test_gain_on_the_mask_model_needs_masks_and_skips_padding():
    from vos_memory_inspector.models import SAM21_MEMORY_SPEC, MaskConditionedTransformerTranslator
    inner = MaskConditionedTransformerTranslator(SAM21_MEMORY_SPEC, SAM21_MEMORY_SPEC).eval()
    model = ContrastGainTranslator(inner, torch.full((64,), 1.5))
    assert model.needs_masks
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 1, 2, 64, 64, 64, generator=g)
    p = torch.randn(1, 1, 2, 256, generator=g)
    masks = torch.randn(1, 1, 2, 256, 256, generator=g)
    validity = torch.tensor([[[True, False]]])
    with torch.no_grad():
        a, _ = inner.translate_tensors(x, p, validity, masks=masks)
        b, _ = model.translate_tensors(x, p, validity, masks=masks)
    assert torch.equal(b[0, 0, 1], a[0, 0, 1])
    torch.testing.assert_close(b[0, 0, 0], model.apply_gain(a[0, 0, :1])[0])
    with pytest.raises(ValueError, match="masks"):
        model.translate_tensors(x, p, validity)
