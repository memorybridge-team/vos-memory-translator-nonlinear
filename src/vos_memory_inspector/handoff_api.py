"""Minimal SAM 2.1 memory wire API, independent of the learned architecture.

Supports continuation in one fixed direction, not historical prompt correction.
Target SAM 2 owns temporal positions and memory selection at every new frame.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn

from .sam2_state import make_target_sam2_positional_factory


SCHEMA = "cmmt.memory_handoff.v1"
KINDS = ("cond_frame_outputs", "non_cond_frame_outputs")


@dataclass(frozen=True)
class MemoryRecord:
    frame_idx: int
    is_conditioning: bool
    maskmem_features: torch.Tensor  # SAM 2 per-object [1,64,H,W]
    obj_ptr: torch.Tensor  # SAM 2 per-object [1,256]


@dataclass(frozen=True)
class MemoryPacket:
    object_ids: tuple[int | str, ...]
    records: tuple[tuple[MemoryRecord, ...], ...]  # aligned with object_ids
    current_frame_idx: int  # last completed source frame
    reverse: bool = False  # SAM2VideoPredictor.propagate_in_video argument

    def validate(self) -> None:
        if type(self.current_frame_idx) is not int or self.current_frame_idx < 0:
            raise ValueError("current_frame_idx must be a nonnegative integer")
        if type(self.reverse) is not bool:
            raise ValueError("reverse must be bool")
        if not self.object_ids or len(self.object_ids) != len(self.records):
            raise ValueError("nonempty object_ids and aligned records required")
        if any(type(x) not in (int, str) for x in self.object_ids):
            raise ValueError("wire object IDs must be integers or strings")
        if len(set(self.object_ids)) != len(self.object_ids):
            raise ValueError("duplicate object IDs")
        grid = None
        for records in self.records:
            seen = set()
            if not any(r.is_conditioning for r in records):
                raise ValueError("each object needs a conditioning memory")
            for r in records:
                if type(r.frame_idx) is not int or r.frame_idx < 0:
                    raise ValueError("frame_idx must be a nonnegative integer")
                if type(r.is_conditioning) is not bool:
                    raise ValueError("is_conditioning must be bool")
                if r.frame_idx in seen:
                    raise ValueError("duplicate frame for object")
                seen.add(r.frame_idx)
                if (r.frame_idx < self.current_frame_idx if self.reverse else
                        r.frame_idx > self.current_frame_idx):
                    raise ValueError("record lies beyond the completed source boundary")
                f, p = r.maskmem_features, r.obj_ptr
                if not isinstance(f, torch.Tensor) or not isinstance(p, torch.Tensor):
                    raise ValueError("memory and pointer must be tensors")
                if f.ndim != 4 or f.shape[:2] != (1, 64) or min(f.shape[2:]) < 1:
                    raise ValueError("maskmem_features must be [1,64,H,W]")
                if p.shape != (1, 256):
                    raise ValueError("obj_ptr must be [1,256]")
                if grid is not None and grid != f.shape[2:]:
                    raise ValueError("all memory grids must match")
                grid = f.shape[2:]
                for tensor in (f, p):
                    if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                        raise ValueError("tensor must contain finite floating values")

    def to_bytes(self) -> bytes:
        """CPU tensor transport; no SAM2 state dictionaries or Python objects."""
        self.validate()
        payload = {
            "schema_version": SCHEMA,
            "object_ids": list(self.object_ids),
            "current_frame_idx": self.current_frame_idx,
            "reverse": self.reverse,
            "records": [[{
                "frame_idx": r.frame_idx,
                "is_conditioning": r.is_conditioning,
                "maskmem_features": r.maskmem_features.detach().cpu().clone(),
                "obj_ptr": r.obj_ptr.detach().cpu().clone(),
            } for r in records] for records in self.records],
        }
        stream = io.BytesIO()
        torch.save(payload, stream)
        return stream.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "MemoryPacket":
        payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        keys = {"schema_version", "object_ids", "current_frame_idx", "reverse", "records"}
        if not isinstance(payload, dict) or set(payload) != keys:
            raise ValueError("unexpected packet fields")
        if payload["schema_version"] != SCHEMA:
            raise ValueError("unsupported handoff schema")
        records = []
        for group in payload["records"]:
            converted = []
            for record in group:
                if set(record) != {"frame_idx", "is_conditioning", "maskmem_features", "obj_ptr"}:
                    raise ValueError("unexpected record fields")
                converted.append(MemoryRecord(**record))
            records.append(tuple(converted))
        packet = cls(tuple(payload["object_ids"]), tuple(records),
                     payload["current_frame_idx"], payload["reverse"])
        packet.validate()
        return packet


def export_source(state: Mapping[str, Any], *, current_frame_idx: int,
                  reverse: bool = False) -> MemoryPacket:
    """Export completed per-object outputs after source propagation yields."""
    if not 0 <= current_frame_idx < state["num_frames"]:
        raise ValueError("source boundary outside video")
    groups = []
    for obj_id in state["obj_ids"]:
        idx = state["obj_id_to_idx"][obj_id]
        if any(state["temp_output_dict_per_obj"][idx][kind] for kind in KINDS):
            raise ValueError("source has pending prompts; consolidate before exporting")
        records = []
        for kind in KINDS:
            for frame, out in sorted(state["output_dict_per_obj"][idx][kind].items()):
                if out.get("maskmem_features") is None:
                    raise ValueError("source memory has not been encoded")
                records.append(MemoryRecord(frame, kind == KINDS[0],
                                           out["maskmem_features"].detach().clone(),
                                           out["obj_ptr"].detach().clone()))
        groups.append(tuple(records))
    packet = MemoryPacket(tuple(state["obj_ids"]), tuple(groups), current_frame_idx, reverse)
    packet.validate()
    return packet


class MemoryTranslator(nn.Module):
    """Plug in any differentiable heads with last-axis contracts 64→64/256→256.

    Spatial head sees [1,H,W,64]; pointer head sees [1,256]. No fixed MLP depth,
    activation or residual policy is imposed. forward retains autograd.
    """

    def __init__(
        self,
        spatial_head: nn.Module | None = None,
        pointer_head: nn.Module | None = None,
        *,
        state_translator: nn.Module | None = None,
    ):
        super().__init__()
        heads_provided = spatial_head is not None and pointer_head is not None
        heads_absent = spatial_head is None and pointer_head is None
        if (state_translator is None and not heads_provided) or (
            state_translator is not None and not heads_absent
        ):
            raise ValueError(
                "provide either spatial/pointer heads or one state_translator"
            )
        self.spatial_head = spatial_head
        self.pointer_head = pointer_head
        self.state_translator = state_translator

    @classmethod
    def from_state_translator(cls, translator: nn.Module) -> "MemoryTranslator":
        """Adapt a trained state translator without dropping residual behavior."""
        for method in ("translate_spatial", "translate_pointer"):
            if not callable(getattr(translator, method, None)):
                raise TypeError(f"state translator lacks {method}()")
        if tuple(getattr(translator, "learned_components", ())) != (
            "spatial_memory",
            "object_pointer",
        ):
            raise ValueError(
                "wire v1 state translator must learn spatial memory and object pointer only"
            )
        source_spec = getattr(translator, "source_spec", None)
        target_spec = getattr(translator, "target_spec", None)
        expected = (64, 256)
        for label, spec in (("source", source_spec), ("target", target_spec)):
            actual = (
                getattr(spec, "feature_channels", None),
                getattr(spec, "pointer_dim", None),
            )
            if actual != expected:
                raise ValueError(
                    f"{label} translator spec {actual} does not match wire v1 {expected}"
                )
        return cls(state_translator=translator)

    def forward(self, packet: MemoryPacket) -> MemoryPacket:
        packet.validate()
        groups = []
        for records in packet.records:
            group = []
            for r in records:
                if self.state_translator is not None:
                    source_spec = self.state_translator.source_spec
                    target_spec = self.state_translator.target_spec
                    grid = tuple(r.maskmem_features.shape[-2:])
                    if grid != (source_spec.height, source_spec.width) or grid != (
                        target_spec.height,
                        target_spec.width,
                    ):
                        raise ValueError(
                            "packet grid does not match state translator source/target specs"
                        )
                    f = self.state_translator.translate_spatial(
                        r.maskmem_features.movedim(1, -1)
                    ).movedim(-1, 1)
                    p = self.state_translator.translate_pointer(r.obj_ptr)
                else:
                    def adapt(tensor, head):
                        parameter = next(head.parameters(), None)
                        return tensor if parameter is None else tensor.to(parameter)
                    f = self.spatial_head(
                        adapt(r.maskmem_features.movedim(1, -1), self.spatial_head)
                    ).movedim(-1, 1)
                    p = self.pointer_head(adapt(r.obj_ptr, self.pointer_head))
                if f.shape != r.maskmem_features.shape or p.shape != r.obj_ptr.shape:
                    raise ValueError("head changed the SAM 2 memory shape")
                group.append(MemoryRecord(r.frame_idx, r.is_conditioning, f, p))
            groups.append(tuple(group))
        result = MemoryPacket(packet.object_ids, tuple(groups), packet.current_frame_idx, packet.reverse)
        result.validate()
        return result

    def translate_bytes(self, data: bytes) -> bytes:
        """Inference boundary; move each input to its head's parameter device/dtype."""
        with torch.no_grad():
            return self(MemoryPacket.from_bytes(data)).to_bytes()


@dataclass
class TargetSession:
    predictor: Any
    state: dict[str, Any]
    current_frame_idx: int
    reverse: bool

    def propagate(self):
        start = self.current_frame_idx + (-1 if self.reverse else 1)
        if not 0 <= start < self.state["num_frames"]:
            return
        # Pinned predictor skips reverse frame zero when used as a starting frame.
        if self.reverse and start == 0:
            self.predictor.propagate_in_video_preflight(self.state)
            masks = []
            with torch.inference_mode():
                for idx in range(len(self.state["obj_ids"])):
                    history = self.state["output_dict_per_obj"][idx]
                    out, mask = self.predictor._run_single_frame_inference(
                        inference_state=self.state, output_dict=history, frame_idx=0,
                        batch_size=1, is_init_cond_frame=False, point_inputs=None,
                        mask_inputs=None, reverse=True, run_mem_encoder=True)
                    history[KINDS[1]][0] = out
                    self.state["frames_tracked_per_obj"][idx][0] = {"reverse": True}
                    masks.append(mask)
                _, video_masks = self.predictor._get_orig_video_res_output(
                    self.state, torch.cat(masks))
                self.current_frame_idx = 0
                yield 0, self.state["obj_ids"], video_masks
            return
        else:
            iterator = self.predictor.propagate_in_video(
                self.state, start_frame_idx=start, reverse=self.reverse)
        for output in iterator:
            self.current_frame_idx = output[0]
            yield output


def receive_target(predictor: Any, fresh_state: dict[str, Any], data: bytes) -> TargetSession:
    """Rebuild target history, spatial PE and registry from a translated packet.

    Fresh state must refer to the same video/preprocessing (out-of-band contract).
    No source masks, scores, PE, prompts, cache or model weights are accepted.
    """
    packet = MemoryPacket.from_bytes(data)
    if fresh_state["obj_ids"] or fresh_state["output_dict_per_obj"]:
        raise ValueError("target must be a fresh unregistered state")
    if not 0 <= packet.current_frame_idx < fresh_state["num_frames"]:
        raise ValueError("target boundary outside video")
    expected = predictor.image_size // predictor.backbone_stride
    if any(r.maskmem_features.shape[-2:] != (expected, expected)
           for records in packet.records for r in records):
        raise ValueError("packet grid does not match target preprocessing")
    if any(r.frame_idx >= fresh_state["num_frames"]
           for records in packet.records for r in records):
        raise ValueError("record outside target video")
    # Work on a new container so a construction error does not mutate the caller.
    state = dict(fresh_state)
    for key in ("obj_id_to_idx", "obj_idx_to_id", "point_inputs_per_obj", "mask_inputs_per_obj",
                "output_dict_per_obj", "temp_output_dict_per_obj", "frames_tracked_per_obj",
                "constants", "cached_features"):
        state[key] = {}
    state["obj_ids"] = []
    factory = make_target_sam2_positional_factory(predictor, state)
    for obj_id, records in zip(packet.object_ids, packet.records):
        idx = predictor._obj_id_to_idx(state, obj_id)
        for r in records:
            feature = r.maskmem_features.to(state["storage_device"])
            state["output_dict_per_obj"][idx][KINDS[0] if r.is_conditioning else KINDS[1]][r.frame_idx] = {
                "maskmem_features": feature,
                "obj_ptr": r.obj_ptr.to(state["device"]),
                "maskmem_pos_enc": factory(obj_id, r.frame_idx, r.is_conditioning, feature),
            }
            state["frames_tracked_per_obj"][idx][r.frame_idx] = {"reverse": packet.reverse}
    return TargetSession(predictor, state, packet.current_frame_idx, packet.reverse)
