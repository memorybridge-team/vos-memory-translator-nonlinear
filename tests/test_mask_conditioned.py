"""Contract of the mask-conditioned Transformer translator (models/mask_conditioned.py)."""

from __future__ import annotations

import pytest
import torch

from vos_memory_inspector.models import (
    SAM21_MEMORY_SPEC,
    MaskConditionedTransformerTranslator,
    TransformerStateTranslator,
)
from vos_memory_inspector.models.mask_conditioned import TargetMaskDownsampler
from vos_memory_inspector.translator_artifact import load_learned_translator

# Parameter names of SAM 2.1's memory_encoder.mask_downsampler (kernel 3, stride 2, total stride 16).
SAM2_KEYS = {
    f"encoder.{i}.{p}" for i in (0, 1, 3, 4, 6, 7, 9, 10, 12) for p in ("weight", "bias")
}


def _inputs(records: int = 3, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    spec = SAM21_MEMORY_SPEC
    spatial = torch.randn(1, 1, records, spec.feature_channels, spec.height, spec.width, generator=g)
    pointer = torch.randn(1, 1, records, spec.pointer_dim, generator=g)
    masks = 8 * torch.randn(1, 1, records, 256, 256, generator=g)
    return spatial, pointer, masks


def _downsampler_state(seed: int = 5):
    g = torch.Generator().manual_seed(seed)
    reference = TargetMaskDownsampler()
    return {f"memory_encoder.mask_downsampler.{k}": 0.1 * torch.randn(v.shape, generator=g)
            for k, v in reference.state_dict().items()}


def _trained_transformer(seed: int = 1) -> TransformerStateTranslator:
    model = TransformerStateTranslator(SAM21_MEMORY_SPEC, SAM21_MEMORY_SPEC)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=g))
    return model.eval()


def test_downsampler_names_and_shape_follow_sam2():
    module = TargetMaskDownsampler()
    assert set(module.state_dict()) == SAM2_KEYS
    out = module(torch.zeros(2, 256, 256))
    assert out.shape == (2, 256, 64, 64)


def test_zero_start_equals_the_transformer_it_is_built_from():
    base = _trained_transformer()
    model = MaskConditionedTransformerTranslator.from_transformer(base, _downsampler_state(), source="test").eval()
    spatial, pointer, masks = _inputs()
    with torch.no_grad():
        a, p = base.translate_tensors(spatial, pointer)
        b, q = model.translate_tensors(spatial, pointer, masks=masks)
    assert torch.equal(p, q)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_mask_enters_only_through_the_injection_and_downsampler_stays_frozen():
    model = MaskConditionedTransformerTranslator.from_transformer(
        _trained_transformer(), _downsampler_state(), source="test").train()
    assert not model.mask_downsampler.training
    with torch.no_grad():
        model.mask_injection.weight.normal_(0, 0.01)
    spatial, pointer, masks = _inputs(2)
    a, _ = model.translate_tensors(spatial, pointer, masks=masks)
    b, _ = model.translate_tensors(spatial, pointer, masks=-masks)
    assert (a - b).abs().max() > 1e-4
    a.square().mean().backward()
    assert all(p.grad is None for p in model.mask_downsampler.parameters())
    assert model.mask_injection.weight.grad is not None
    assert model.spatial.stitch.linear.weight.grad is not None


def test_masks_are_required():
    model = MaskConditionedTransformerTranslator(SAM21_MEMORY_SPEC, SAM21_MEMORY_SPEC)
    spatial, pointer, _ = _inputs(1)
    with pytest.raises(ValueError, match="masks"):
        model.translate_tensors(spatial, pointer)
    with pytest.raises(ValueError, match="masks must be"):
        model.translate_tensors(spatial, pointer, masks=torch.zeros(1, 1, 1, 64, 64))


def test_padding_records_copy_the_source():
    model = MaskConditionedTransformerTranslator.from_transformer(
        _trained_transformer(), _downsampler_state(), source="test").eval()
    spatial, pointer, masks = _inputs(3)
    validity = torch.tensor([[[True, False, True]]])
    with torch.no_grad():
        a, p = model.translate_handoff_tensors(spatial, pointer, validity, masks=masks)
    assert torch.equal(a[0, 0, 1], spatial[0, 0, 1])
    assert torch.equal(p[0, 0, 1], pointer[0, 0, 1])


def test_payload_round_trip(tmp_path):
    model = MaskConditionedTransformerTranslator.from_transformer(
        _trained_transformer(), _downsampler_state(), source="sam2.1_hiera_base_plus.pt").eval()
    with torch.no_grad():
        model.mask_injection.weight.normal_(0, 0.01)
    path = tmp_path / "paired_translators.pt"
    torch.save({model.name: model.to_payload()}, path)
    loaded = load_learned_translator(path, "mask_transformer")
    assert loaded.mask_downsampler_source == "sam2.1_hiera_base_plus.pt"
    assert not any(p.requires_grad for p in loaded.mask_downsampler.parameters())
    spatial, pointer, masks = _inputs(2)
    with torch.no_grad():
        a, _ = model.translate_tensors(spatial, pointer, masks=masks)
        b, _ = loaded.translate_tensors(spatial, pointer, masks=masks)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_forward_reads_masks_from_metadata(make_state):
    model = MaskConditionedTransformerTranslator.from_transformer(
        _trained_transformer(), _downsampler_state(), source="test").eval()
    spatial, pointer, masks = _inputs(2)
    state = make_state(spatial.bfloat16(), pointer)
    with pytest.raises(ValueError, match="record_masks"):
        model(state)
    from dataclasses import replace
    state = replace(state, metadata={**state.metadata, "record_masks": masks})
    with torch.no_grad():
        out = model(state)
        expected, _ = model.translate_handoff_tensors(state.spatial_memory, state.object_pointer, state.validity, masks=masks)
    assert torch.equal(out.spatial_memory, expected)
