"""Transformer translator with Small's own mask as a second input.

    Z     = S(M) + C(D_t(m))      D_t: the target model's frozen mask downsampler; C: 1x1, zero start
    Z     = Z + Attn(LN(Z))       as in the Transformer translator
    M_hat = Z + FFN(LN(Z))
    p_hat = A p + c

``m`` is the source model's predicted mask logits for the record's frame
(SAM 2 keeps them as ``pred_masks``, 256x256, next to every memory record), so
the input is still the source state at the switch: no past RGB is read.

Why: a SAM 2 memory record is ``E(image feature, mask)``. The stitching layer
has to recover the mask from the source record through the source encoder's
fusion. Here the target model's own mask path encodes the source mask the way
the target encodes every mask, and the block only has to add it to the
stitched record. With the training target set to the target model's encoding
of the *source* mask (``E_t(target feature, source mask)``), the record keeps
the source model's track instead of regressing to the target model's own one.

Sources for the parts (see ``docs/translator_model_design.md`` for the rest):

- ``D_t`` is SAM 2's ``MaskDownSampler`` (Ravi et al., ICLR 2025), copied with
  its weights from the target checkpoint and frozen, together with the
  ``sigmoid * 20 - 10`` scaling SAM 2 applies before it. Reusing frozen layers
  of the target network behind a stitch is the model-stitching setting
  (Bansal et al., NeurIPS 2021; Csiszarik et al., NeurIPS 2021).
- ``C`` is a 1x1 convolution that starts at zero, so the model starts as the
  trained Transformer translator it is built from. This is the "zero
  convolution" of ControlNet (Zhang, Rao & Agrawala, ICCV 2023), which adds a
  condition to a trained network through 1x1 convolutions initialised to zero
  so that training starts from the original model; the same start as rule 1
  of Fixup (Zhang et al., ICLR 2019) used for the block's sublayers.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from ..state_schema import CanonicalState, StateSpec
from ._base import _valid_record_index, _gather_records, _scatter_records, _padding_only
from ._stitched import PAYLOAD_SCHEMA as STITCHED_SCHEMA, TranslatorConfig
from .transformer import TransformerStateTranslator

PAYLOAD_SCHEMA = "cmmt.mask_conditioned_translator.v1"
MASK_SIZE = 256  # SAM 2 low-resolution mask logits
IMAGE_SIZE = 1024  # SAM 2 input size; the memory encoder reads masks at this size
# SAM 2.1 configs: sigmoid_scale_for_mem_enc 20.0, sigmoid_bias_for_mem_enc -10.0.
SIGMOID_SCALE = 20.0
SIGMOID_BIAS = -10.0


class LayerNorm2d(nn.Module):
    """Channel LayerNorm on [N,C,H,W], as SAM 2's ``LayerNorm2d`` (eps 1e-6)."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class TargetMaskDownsampler(nn.Module):
    """SAM 2's ``MaskDownSampler`` with the SAM 2.1 settings (kernel 3, stride 2,
    padding 1, total stride 16, GELU): 1 -> 4 -> 16 -> 64 -> 256 channels, then a
    1x1 convolution to ``embed_dim``. Parameter names match
    ``memory_encoder.mask_downsampler.*`` so the target's weights load directly.
    """

    def __init__(self, embed_dim: int = 256, kernel_size: int = 3, stride: int = 2,
                 padding: int = 1, total_stride: int = 16):
        super().__init__()
        layers = int(math.log2(total_stride) // math.log2(stride))
        self.encoder = nn.Sequential()
        channels_in = 1
        for _ in range(layers):
            channels_out = channels_in * stride ** 2
            self.encoder.append(nn.Conv2d(channels_in, channels_out, kernel_size, stride, padding))
            self.encoder.append(LayerNorm2d(channels_out))
            self.encoder.append(nn.GELU())
            channels_in = channels_out
        self.encoder.append(nn.Conv2d(channels_in, embed_dim, kernel_size=1))
        self.embed_dim = embed_dim
        self.total_stride = total_stride

    def forward(self, mask_logits: torch.Tensor) -> torch.Tensor:
        """``[N,256,256]`` low-res logits -> ``[N,embed_dim,64,64]``.

        Same steps as SAM 2: bilinear upsampling to 1024 (as ``_forward_sam_heads``
        builds ``high_res_masks``), sigmoid, scale and bias, then the downsampler.
        """

        if mask_logits.ndim != 3:
            raise ValueError(f"mask logits must be [N,H,W], got {tuple(mask_logits.shape)}")
        high = F.interpolate(mask_logits[:, None].float(), size=(IMAGE_SIZE, IMAGE_SIZE),
                             mode="bilinear", align_corners=False)
        mask = torch.sigmoid(high) * SIGMOID_SCALE + SIGMOID_BIAS
        return self.encoder(mask.to(self.encoder[0].weight.dtype))


class MaskConditionedTransformerTranslator(TransformerStateTranslator):
    """Transformer translator plus the source mask through the target's mask path.

    ``translate_tensors`` and ``translate_handoff_tensors`` take ``masks``
    ``[B,O,K,256,256]`` (source mask logits per record). ``forward`` reads them
    from ``state.metadata["record_masks"]``. The official state trainer does not
    provide masks; this model is trained by the end-to-end script that does.
    """

    name = "mask_transformer"
    needs_masks = True

    def __init__(self, source_spec: StateSpec, target_spec: StateSpec, *,
                 config: TranslatorConfig | None = None, preset: str | None = None):
        super().__init__(source_spec, target_spec, config=config, preset=preset)
        self.mask_downsampler = TargetMaskDownsampler()
        self.mask_downsampler.requires_grad_(False)
        self.mask_injection = nn.Conv2d(self.mask_downsampler.embed_dim, target_spec.feature_channels, 1)
        nn.init.zeros_(self.mask_injection.weight)
        nn.init.zeros_(self.mask_injection.bias)
        self.mask_downsampler_source: str | None = None

    @classmethod
    def from_transformer(cls, model: TransformerStateTranslator,
                         mask_downsampler_state: Mapping[str, torch.Tensor], *,
                         source: str) -> "MaskConditionedTransformerTranslator":
        """Start from a trained Transformer translator; the new model equals it."""

        result = cls(model.source_spec, model.target_spec, config=model.config, preset=model.preset)
        missing, unexpected = result.load_state_dict(model.state_dict(), strict=False)
        if unexpected or any(not k.startswith(("mask_downsampler.", "mask_injection.")) for k in missing):
            raise ValueError(f"state mismatch: missing {missing}, unexpected {unexpected}")
        result.load_mask_downsampler(mask_downsampler_state, source=source)
        result.ridge_initialization = model.ridge_initialization
        return result.to(next(model.parameters()).device)

    def load_mask_downsampler(self, state: Mapping[str, torch.Tensor], *, source: str) -> None:
        """Weights of the target's ``memory_encoder.mask_downsampler`` (prefix stripped or not)."""

        prefix = "memory_encoder.mask_downsampler."
        clean = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state.items()
                 if k.startswith(prefix) or not k.startswith("memory_encoder.")}
        self.mask_downsampler.load_state_dict(clean, strict=True)
        self.mask_downsampler.requires_grad_(False)
        self.mask_downsampler_source = source

    def train(self, mode: bool = True) -> "MaskConditionedTransformerTranslator":
        super().train(mode)
        self.mask_downsampler.eval()  # frozen target module
        return self

    def spatial_with_masks(self, frames: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """``[N,64,64,64]`` records and ``[N,256,256]`` mask logits -> ``[N,64,64,64]``."""

        spatial = self.spatial
        count, channels, height, width = frames.shape
        if channels != spatial.source_channels or (height, width) != spatial.grid:
            raise ValueError(f"frame [C,H,W]={(channels, height, width)} does not match the translator")
        if masks.shape != (count, MASK_SIZE, MASK_SIZE):
            raise ValueError(f"masks must be [{count},{MASK_SIZE},{MASK_SIZE}], got {tuple(masks.shape)}")
        tokens = spatial.stitch(frames.flatten(2).transpose(1, 2))  # [N, H*W, Ct]
        with torch.no_grad():
            embedded = self.mask_downsampler(masks)
        condition = self.mask_injection(embedded.to(frames.dtype))  # [N, Ct, H, W]
        if condition.shape[-2:] != (height, width):
            raise ValueError("mask path grid does not match the memory grid")
        tokens = tokens + condition.flatten(2).transpose(1, 2)
        for block in spatial.blocks:
            tokens = block(tokens)
        return tokens.transpose(1, 2).reshape(count, spatial.target_channels, height, width)

    def _translate_with_masks(self, spatial, pointer, masks, validity, *, spatial_dtype, pointer_dtype):
        reference = self._compute_reference()
        device, compute_dtype = reference.device, reference.dtype
        spatial, pointer = spatial.to(device), pointer.to(device)
        if masks is None:
            raise ValueError("mask_transformer needs the source mask of every record (masks=)")
        if tuple(masks.shape[:3]) != tuple(spatial.shape[:3]) or tuple(masks.shape[3:]) != (MASK_SIZE, MASK_SIZE):
            raise ValueError(f"masks must be [B,O,K,{MASK_SIZE},{MASK_SIZE}], got {tuple(masks.shape)}")
        index = _valid_record_index(validity, device)
        record_shape = tuple(spatial.shape[:3])
        target = self.target_spec
        spatial_fill = spatial if self._spatial_padding_copies_source() else None
        pointer_fill = pointer if self._pointer_padding_copies_source() else None
        if index.numel() == 0:
            return (
                _padding_only(spatial_fill, (*record_shape, target.feature_channels, target.height, target.width),
                              device=device, dtype=spatial_dtype),
                _padding_only(pointer_fill, (*record_shape, target.pointer_dim), device=device, dtype=pointer_dtype),
            )
        frames = _gather_records(spatial, index).to(compute_dtype)
        pointers = _gather_records(pointer, index).to(compute_dtype)
        record_masks = _gather_records(masks.to(device), index).to(compute_dtype)
        out_frames = self.spatial_with_masks(frames, record_masks).to(spatial_dtype)
        out_pointers = self._translate_pointers(pointers).to(pointer_dtype)
        return (
            _scatter_records(out_frames, index, record_shape, spatial_fill),
            _scatter_records(out_pointers, index, record_shape, pointer_fill),
        )

    def translate_tensors(self, spatial, pointer, validity=None, *, masks=None):
        validity = self._check_tensors(spatial, pointer, validity)
        dtype = self._compute_reference().dtype
        return self._translate_with_masks(spatial, pointer, masks, validity, spatial_dtype=dtype, pointer_dtype=dtype)

    def translate_handoff_tensors(self, spatial, pointer, validity=None, *, masks=None):
        validity = self._check_tensors(spatial, pointer, validity)
        spatial_dtype, pointer_dtype = self.output_dtypes(spatial.dtype, pointer.dtype)
        return self._translate_with_masks(spatial, pointer, masks, validity,
                                          spatial_dtype=spatial_dtype, pointer_dtype=pointer_dtype)

    def forward(self, source: CanonicalState) -> CanonicalState:
        masks = source.metadata.get("record_masks") if isinstance(source.metadata, Mapping) else None
        if not isinstance(masks, torch.Tensor):
            raise ValueError("mask_transformer reads source masks from metadata['record_masks'] [B,O,K,256,256]")
        original = self.translate_handoff_tensors

        def with_masks(spatial, pointer, validity=None):
            return original(spatial, pointer, validity, masks=masks)

        self.translate_handoff_tensors = with_masks  # type: ignore[method-assign]
        try:
            return super().forward(source)
        finally:
            del self.translate_handoff_tensors

    translate = forward

    def _feature_head(self, tensor: torch.Tensor) -> torch.Tensor:
        raise ValueError("mask_transformer needs whole records and their masks")

    def parameter_breakdown(self) -> dict[str, int]:
        result = super().parameter_breakdown()
        frozen = sum(p.numel() for p in self.mask_downsampler.parameters())
        injection = sum(p.numel() for p in self.mask_injection.parameters())
        result["mask_injection"] = injection
        result["mask_downsampler_frozen"] = frozen
        return result

    @property
    def description(self) -> str:
        return super().description + "; source mask through the target's frozen mask downsampler + zero-start 1x1"

    def _translation_metadata(self) -> dict[str, Any]:
        return {**super()._translation_metadata(), "mask_input": "source pred_masks per record",
                "mask_downsampler_source": self.mask_downsampler_source}

    def to_payload(self) -> dict[str, Any]:
        payload = super().to_payload()
        payload["schema_version"] = PAYLOAD_SCHEMA
        payload["mask_downsampler_source"] = self.mask_downsampler_source
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "MaskConditionedTransformerTranslator":
        if payload.get("schema_version") != PAYLOAD_SCHEMA:
            raise ValueError(f"unsupported mask_transformer payload {payload.get('schema_version')!r}")
        inner = dict(payload, schema_version=STITCHED_SCHEMA)
        translator = super().from_payload(inner)
        translator.mask_downsampler_source = payload.get("mask_downsampler_source")
        translator.mask_downsampler.requires_grad_(False)
        return translator
