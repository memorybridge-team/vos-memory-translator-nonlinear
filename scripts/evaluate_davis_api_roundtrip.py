"""Evaluate the minimal handoff API on one real DAVIS sequence."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from vos_memory_inspector.handoff_api import (
    KINDS,
    MemoryPacket,
    MemoryTranslator,
    TargetSession,
    export_source,
    receive_target,
)
from vos_memory_inspector.sam2_state import init_sam2_inference_state_without_warmup
from vos_memory_inspector.upstream import verify_sam2_checkout


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_comparison(left: torch.Tensor, right: torch.Tensor) -> dict[str, Any]:
    if left.shape != right.shape:
        return {"shape_equal": False, "left": list(left.shape), "right": list(right.shape)}
    left = left.detach().cpu()
    right = right.detach().cpu().to(left.dtype)
    delta = left.float() - right.float()
    return {
        "shape_equal": True,
        "dtype_equal": left.dtype == right.dtype,
        "bitwise_equal": bool(torch.equal(left, right)),
        "max_abs_error": float(delta.abs().max()) if delta.numel() else 0.0,
        "mse": float(delta.square().mean()) if delta.numel() else 0.0,
    }


def _record_map(state: dict[str, Any], object_id: int) -> dict[tuple[str, int], dict[str, Any]]:
    idx = state["obj_id_to_idx"][object_id]
    result = {}
    for kind in KINDS:
        for frame, output in state["output_dict_per_obj"][idx][kind].items():
            result[(kind, int(frame))] = output
    return result


def _compare_handoff_state(source: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for object_id in source["obj_ids"]:
        source_records = _record_map(source, object_id)
        target_records = _record_map(target, object_id)
        if source_records.keys() != target_records.keys():
            raise AssertionError("handoff history keys differ")
        for key in source_records:
            src, dst = source_records[key], target_records[key]
            rows.append({
                "object_id": object_id,
                "kind": key[0],
                "frame": key[1],
                "maskmem_features": _tensor_comparison(src["maskmem_features"], dst["maskmem_features"]),
                "obj_ptr": _tensor_comparison(src["obj_ptr"], dst["obj_ptr"]),
                "maskmem_pos_enc": _tensor_comparison(src["maskmem_pos_enc"][-1], dst["maskmem_pos_enc"][-1]),
                "source_only_fields": sorted(set(src) - set(dst)),
            })
    exact_fields = ("maskmem_features", "obj_ptr", "maskmem_pos_enc")
    return {
        "object_ids_equal": source["obj_ids"] == target["obj_ids"],
        "obj_id_to_idx_equal": source["obj_id_to_idx"] == target["obj_id_to_idx"],
        "frames_tracked_equal": source["frames_tracked_per_obj"] == target["frames_tracked_per_obj"],
        "records": rows,
        "continuation_inputs_bitwise_equal": all(
            row[field]["bitwise_equal"] for row in rows for field in exact_fields
        ),
        "full_inference_state_equal": False,
        "full_state_difference_reason": (
            "The minimal API intentionally omits prompt inputs, pred_masks, "
            "object_score_logits, caches, images, and runtime-owned fields."
        ),
    }


def _compare_future(native: dict[int, torch.Tensor], transferred: dict[int, torch.Tensor]):
    if native.keys() != transferred.keys():
        raise AssertionError("future frame sets differ")
    rows = []
    for frame in native:
        comparison = _tensor_comparison(native[frame], transferred[frame])
        left, right = native[frame] > 0, transferred[frame] > 0
        comparison.update({
            "frame": frame,
            "binary_equal": bool(torch.equal(left, right)),
            "binary_agreement": float((left == right).float().mean()),
        })
        rows.append(comparison)
    return {
        "frames": rows,
        "all_logits_bitwise_equal": all(row["bitwise_equal"] for row in rows),
        "all_binary_masks_equal": all(row["binary_equal"] for row in rows),
        "max_abs_error": max((row["max_abs_error"] for row in rows), default=0.0),
        "mean_binary_agreement": float(np.mean([row["binary_agreement"] for row in rows])),
    }


def _compare_generated_history(source: dict[str, Any], target: dict[str, Any], start: int):
    rows = []
    tensor_fields = ("maskmem_features", "obj_ptr", "pred_masks", "object_score_logits")
    for object_id in source["obj_ids"]:
        src_records = _record_map(source, object_id)
        dst_records = _record_map(target, object_id)
        for key in sorted(k for k in src_records if k[1] >= start):
            src, dst = src_records[key], dst_records[key]
            fields = {field: _tensor_comparison(src[field], dst[field]) for field in tensor_fields}
            fields["maskmem_pos_enc"] = _tensor_comparison(
                src["maskmem_pos_enc"][-1], dst["maskmem_pos_enc"][-1])
            rows.append({"object_id": object_id, "kind": key[0], "frame": key[1], **fields})
    names = (*tensor_fields, "maskmem_pos_enc")
    return {
        "records": rows,
        "all_future_record_tensors_bitwise_equal": all(
            row[name]["bitwise_equal"] for row in rows for name in names),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam2-repo", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--davis-root", required=True, type=Path)
    parser.add_argument("--sequence", default="motocross-jump")
    parser.add_argument("--switch-frame", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    upstream_sha = verify_sam2_checkout(args.sam2_repo.resolve())
    from sam2.build_sam import build_sam2_video_predictor

    video = args.davis_root / "JPEGImages" / "480p" / args.sequence
    annotation = args.davis_root / "Annotations" / "480p" / args.sequence / "00000.png"
    frames = sorted(video.glob("*.jpg"))
    if not frames or not annotation.is_file() or not 0 <= args.switch_frame < len(frames) - 1:
        raise ValueError("invalid DAVIS sequence or switch frame")
    labels = np.array(Image.open(annotation))
    object_ids = [int(value) for value in np.unique(labels) if value != 0]
    if not object_ids:
        raise ValueError("first annotation has no objects")

    torch.manual_seed(7)
    torch.set_num_threads(4)
    config = "configs/sam2.1/sam2.1_hiera_b+.yaml"

    def build():
        return build_sam2_video_predictor(
            config, str(args.checkpoint), device=args.device, apply_postprocessing=False)

    with torch.inference_mode():
        source = build()
        source_state = source.init_state(
            str(video), offload_video_to_cpu=True, offload_state_to_cpu=True)
        for object_id in object_ids:
            source.add_new_mask(source_state, frame_idx=0, obj_id=object_id,
                                mask=labels == object_id)
        processed = []
        for frame, _, _ in source.propagate_in_video(source_state, start_frame_idx=0):
            processed.append(int(frame))
            if frame == args.switch_frame:
                break
        if processed[-1] != args.switch_frame:
            raise AssertionError("source did not reach switch frame")

        source_packet = export_source(
            source_state, current_frame_idx=args.switch_frame, reverse=False)
        source_wire = source_packet.to_bytes()
        translated_wire = MemoryTranslator(nn.Identity(), nn.Identity()).translate_bytes(source_wire)
        translated_packet = MemoryPacket.from_bytes(translated_wire)
        wire_exact = all(
            torch.equal(before.maskmem_features.cpu(), after.maskmem_features)
            and torch.equal(before.obj_ptr.cpu(), after.obj_ptr)
            for before_group, after_group in zip(source_packet.records, translated_packet.records)
            for before, after in zip(before_group, after_group)
        )

        target = build()
        target_state = init_sam2_inference_state_without_warmup(
            target, video_path=str(video), offload_video_to_cpu=True,
            offload_state_to_cpu=True)
        session = receive_target(target, target_state, translated_wire)
        handoff_state = _compare_handoff_state(source_state, session.state)

        native_future = {
            int(frame): masks.detach().cpu().float()
            for frame, _, masks in TargetSession(
                source, source_state, args.switch_frame, False).propagate()
        }
        transferred_future = {
            int(frame): masks.detach().cpu().float()
            for frame, _, masks in session.propagate()
        }
        future = _compare_future(native_future, transferred_future)
        generated_history = _compare_generated_history(
            source_state, session.state, args.switch_frame + 1)

    report = {
        "schema_version": "cmmt.davis_api_roundtrip.v1",
        "scope": "one DAVIS sequence; Base+ to Base+ Identity API",
        "sequence": args.sequence,
        "frame_count": len(frames),
        "object_ids": object_ids,
        "switch_frame": args.switch_frame,
        "future_frames": sorted(native_future),
        "wire_bytes": len(source_wire),
        "wire_transferred_tensors_bitwise_equal": wire_exact,
        "handoff_state": handoff_state,
        "future_inference": future,
        "future_generated_history": generated_history,
        "verdict": {
            "continuation_state_preserved_100_percent": (
                wire_exact
                and handoff_state["continuation_inputs_bitwise_equal"]
                and future["all_logits_bitwise_equal"]
                and generated_history["all_future_record_tensors_bitwise_equal"]
            ),
            "full_source_inference_state_preserved_100_percent": False,
        },
        "limitations": [
            "Single DAVIS sequence and one switch point.",
            "CPU deterministic run with identical Base+ checkpoint and Identity heads.",
            "The API intentionally excludes fields needed for historical prompt correction.",
        ],
        "provenance": {
            "seed": 7,
            "device": args.device,
            "torch_version": torch.__version__,
            "upstream_sha": upstream_sha,
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": _sha256(args.checkpoint),
            "dataset_root": str(args.davis_root.resolve()),
            "video_directory": str(video.resolve()),
            "code_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "working_tree_dirty": bool(subprocess.check_output(
                ["git", "status", "--porcelain"], text=True)),
            "elapsed_seconds": time.monotonic() - started,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(report["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    main()
