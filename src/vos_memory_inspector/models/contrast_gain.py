"""Per-channel contrast gain on top of a trained translator ("vm" in the linear-transfer runs).

    Z     = T(M)                         any stitched translator (ridge start, MSE or fine-tuned)
    m     = mean over positions of Z     per record and channel
    M_hat = m + g * (Z - m)              g: 64 constants, fitted in closed form, never trained

    g_c = sqrt( sum_records sum_pos (Y - mean_pos Y)_c^2 / sum_records sum_pos (Z - mean_pos Z)_c^2 )

on fit-split pairs only. A least-squares map returns the conditional mean, so its output varies less
around each record's mean than the target does; ``g`` restores that spread channel by channel and
leaves each record's channel mean, and so the record's mean over positions, unchanged.

Sources (see the Korean structure report for page numbers):

- Formula: the "inflation" of statistical downscaling, ``y~ = sqrt(var(y)/var(y^)) * y^`` (Karl et
  al., J. Climate 1990, as given by von Storch, J. Climate 12, 1999, p.3505-3506, Eq. 4). Direct
  precedent for the operation. von Storch shows (Eq. 5) that it raises the mean squared error and
  argues for adding noise instead; the live runs here measured the same MSE increase (+5 to 9%)
  together with a J&F gain, so the reason to use it is the downstream reader, not the error.
- Statistics per channel over the positions of one sample: Instance Normalization and AdaIN (Huang &
  Belongie, ICCV 2017, Sec. 3.2 Eqs. 5-6 and Sec. 5 Eq. 8), which align channel-wise mean and spread
  computed across spatial locations. Close analogy: AdaIN takes the target spread from a second input;
  here one fixed ratio per channel, from fit statistics, scales the spread and the mean is kept.
- Why state R^2 is the wrong guide: Heo et al. (arXiv 2608.03893, p.2 and p.10) find that where the
  residual error lands, not its size, decides how much accuracy a mapped KV cache keeps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch import nn

from ._base import _LearnedStateTranslator

PAYLOAD_SCHEMA = "cmmt.contrast_gain_translator.v1"
INNER_KINDS = ("transformer", "residual_mlp", "mask_transformer")


def _inner_from_payload(kind: str, payload: Mapping[str, Any]):
    if kind == "residual_mlp":
        from .residual_mlp import ResidualMLPStateTranslator
        return ResidualMLPStateTranslator.from_payload(payload)
    if kind == "transformer":
        from .transformer import TransformerStateTranslator
        return TransformerStateTranslator.from_payload(payload)
    if kind == "mask_transformer":
        from .mask_conditioned import MaskConditionedTransformerTranslator
        return MaskConditionedTransformerTranslator.from_payload(payload)
    raise ValueError(f"unsupported inner translator {kind!r}; expected one of {INNER_KINDS}")


class ContrastStatistics:
    """FP64 sums of squared deviations from each record's channel mean, for output and target."""

    def __init__(self, channels: int):
        self.output = torch.zeros(channels, dtype=torch.float64)
        self.target = torch.zeros(channels, dtype=torch.float64)
        self.records = 0

    @staticmethod
    def _spread(x: torch.Tensor) -> torch.Tensor:  # [N,C,H,W] -> [C]
        x = x.double()
        return (x - x.mean((2, 3), keepdim=True)).square().sum((0, 2, 3)).cpu()

    def update(self, output: torch.Tensor, target: torch.Tensor) -> None:
        if output.shape != target.shape or output.ndim != 4:
            raise ValueError(f"output and target must be equal [N,C,H,W], got {tuple(output.shape)} / {tuple(target.shape)}")
        self.output += self._spread(output)
        self.target += self._spread(target)
        self.records += output.shape[0]

    def gain(self) -> torch.Tensor:
        if self.records == 0:
            raise ValueError("no records accumulated")
        if (self.output <= 0).any():
            raise ValueError("an output channel has no spread; the gain is undefined")
        return (self.target / self.output).sqrt().float()


class ContrastGainTranslator(_LearnedStateTranslator):
    """A trained translator followed by a fixed per-channel contrast gain (see the module docstring)."""

    name = "contrast_gain"
    grid_adapter = "none"
    _spatial_module_prefix = "inner"
    _pointer_module_prefix = "inner"

    def __init__(self, inner: _LearnedStateTranslator, gain: torch.Tensor | None = None, *,
                 fit: Mapping[str, Any] | None = None):
        if getattr(inner, "name", None) not in INNER_KINDS:
            raise ValueError(f"inner translator must be one of {INNER_KINDS}, got {getattr(inner, 'name', None)!r}")
        super().__init__(inner.source_spec, inner.target_spec, output_dtype=inner.output_dtype)
        self.inner = inner
        channels = inner.target_spec.feature_channels
        gain = torch.ones(channels) if gain is None else torch.as_tensor(gain, dtype=torch.float32).flatten()
        if gain.shape != (channels,) or not torch.isfinite(gain).all() or (gain <= 0).any():
            raise ValueError(f"gain must be {channels} positive finite values")
        self.register_buffer("gain", gain.clone())
        self.fit = None if fit is None else dict(fit)

    @property
    def needs_masks(self) -> bool:
        return bool(getattr(self.inner, "needs_masks", False))

    def apply_gain(self, frames: torch.Tensor) -> torch.Tensor:
        """``m + g * (Z - m)`` with ``m`` the per-record channel mean over positions."""

        mean = frames.mean((2, 3), keepdim=True)
        return mean + self.gain.to(frames)[None, :, None, None] * (frames - mean)

    def _translate_frames(self, frames: torch.Tensor) -> torch.Tensor:
        return self.apply_gain(self.inner._translate_frames(frames))

    def _translate_pointers(self, pointers: torch.Tensor) -> torch.Tensor:
        return self.inner._translate_pointers(pointers)

    def _translation_metadata(self) -> dict[str, Any]:
        return {**self.inner._translation_metadata(), "contrast_gain": "per-channel, closed form, fit split",
                "inner": self.inner.name}

    def translate_tensors(self, spatial, pointer, validity=None, **kwargs):
        if self.needs_masks:
            return self._through_mask_model("translate_tensors", spatial, pointer, validity, **kwargs)
        return super().translate_tensors(spatial, pointer, validity)

    def translate_handoff_tensors(self, spatial, pointer, validity=None, **kwargs):
        if self.needs_masks:
            return self._through_mask_model("translate_handoff_tensors", spatial, pointer, validity, **kwargs)
        return super().translate_handoff_tensors(spatial, pointer, validity)

    def _through_mask_model(self, method, spatial, pointer, validity, **kwargs):
        frames, pointers = getattr(self.inner, method)(spatial, pointer, validity, **kwargs)
        valid = self._check_tensors(spatial, pointer, validity)
        shape = frames.shape
        flat = frames.reshape(-1, *shape[3:])
        index = valid.reshape(-1).to(flat.device).nonzero().flatten()
        out = flat.clone()
        out[index] = self.apply_gain(flat[index].float()).to(flat.dtype)
        return out.reshape(shape), pointers

    def macs_per_frame(self) -> int:
        return self.inner.macs_per_frame()

    def pointer_macs_per_record(self) -> int:
        return self.inner.pointer_macs_per_record()

    def parameter_breakdown(self) -> dict[str, int]:
        result = dict(self.inner.parameter_breakdown())
        result["contrast_gain_constants"] = int(self.gain.numel())
        return result

    @torch.no_grad()
    def fit_gain(self, pairs: Iterable[tuple[torch.Tensor, torch.Tensor]], *, source: str,
                 masks: Iterable[torch.Tensor] | None = None) -> torch.Tensor:
        """Closed-form gain from ``(source records [N,C,H,W], target records [N,C,H,W])`` of the fit split.

        The inner translator's output is measured with the gain switched off. ``masks`` (one
        ``[N,256,256]`` per batch) is required when the inner model reads source masks.
        """

        stats = ContrastStatistics(self.target_spec.feature_channels)
        mask_iter = iter(masks) if masks is not None else None
        reference = self._compute_reference()
        for source_records, target_records in pairs:
            x = source_records.to(reference.device, reference.dtype)
            if self.needs_masks:
                if mask_iter is None:
                    raise ValueError("the inner model needs masks for the fit")
                out = self.inner.spatial_with_masks(x, next(mask_iter).to(reference.device, reference.dtype))
            else:
                out = self.inner._translate_frames(x)
            stats.update(out, target_records.to(out.device))
        gain = stats.gain()
        self.gain.copy_(gain)
        self.fit = {"source": source, "records": stats.records, "gain_median": float(gain.median()),
                    "gain_min": float(gain.min()), "gain_max": float(gain.max())}
        return gain

    def to_payload(self) -> dict[str, Any]:
        return {"schema_version": PAYLOAD_SCHEMA, "translator": self.name, "inner_kind": self.inner.name,
                "inner": self.inner.to_payload(), "gain": self.gain.detach().cpu().clone(), "fit": self.fit}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ContrastGainTranslator":
        if payload.get("schema_version") != PAYLOAD_SCHEMA:
            raise ValueError(f"unsupported contrast_gain payload {payload.get('schema_version')!r}")
        inner = _inner_from_payload(str(payload["inner_kind"]), payload["inner"])
        fit = payload.get("fit")
        return cls(inner, payload["gain"], fit=None if fit is None else dict(fit)).eval()

    @classmethod
    def from_artifact(cls, path: Path, inner_kind: str) -> "ContrastGainTranslator":
        """Wrap the ``inner_kind`` model of a ``paired_translators.pt`` with gain 1 (fit it next)."""

        artifact = torch.load(path, map_location="cpu", weights_only=True)
        payload = artifact.get(inner_kind) if isinstance(artifact, dict) else None
        if not isinstance(payload, dict):
            raise ValueError(f"{path} has no {inner_kind} payload")
        return cls(_inner_from_payload(inner_kind, payload)).eval()
