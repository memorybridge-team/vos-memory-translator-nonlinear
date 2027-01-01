"""Evaluate one DAVIS Small->Base+ Identity memory handoff."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from vos_memory_inspector.handoff_api import MemoryPacket, MemoryTranslator, TargetSession, export_source, receive_target
from vos_memory_inspector.sam2_state import init_sam2_inference_state_without_warmup
from vos_memory_inspector.upstream import verify_sam2_checkout


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metrics(sam2_repo: Path):
    path = sam2_repo / "experiments" / "direct_memory_transfer" / "davis_eval.py"
    spec = importlib.util.spec_from_file_location("local_davis_eval", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load metric implementation: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.db_eval_iou, module.db_eval_boundary, path


def collect(iterator) -> dict[int, torch.Tensor]:
    return {int(frame): logits.detach().cpu().float() for frame, _, logits in iterator}


def compare(left: dict[int, torch.Tensor], right: dict[int, torch.Tensor]) -> dict[str, Any]:
    if left.keys() != right.keys():
        raise AssertionError("comparison frame sets differ")
    rows = []
    for frame in left:
        a, b = left[frame], right[frame]
        if a.shape != b.shape:
            raise AssertionError(f"logit shape mismatch at frame {frame}: {a.shape} != {b.shape}")
        delta = a - b
        binary = a > 0, b > 0
        rows.append({
            "frame": frame,
            "logits_bitwise_equal": bool(torch.equal(a, b)),
            "max_abs_error": float(delta.abs().max()),
            "mse": float(delta.square().mean()),
            "binary_masks_equal": bool(torch.equal(*binary)),
            "binary_agreement": float((binary[0] == binary[1]).float().mean()),
        })
    return {
        "frames": rows,
        "all_logits_bitwise_equal": all(row["logits_bitwise_equal"] for row in rows),
        "all_binary_masks_equal": all(row["binary_masks_equal"] for row in rows),
        "max_abs_error": max(row["max_abs_error"] for row in rows),
        "mean_mse": float(np.mean([row["mse"] for row in rows])),
        "mean_binary_agreement": float(np.mean([row["binary_agreement"] for row in rows])),
    }


def score(method: dict[int, torch.Tensor], annotation_dir: Path, object_ids: list[int],
          db_eval_iou, db_eval_boundary) -> dict[str, Any]:
    per_object: dict[str, Any] = {}
    all_j, all_f = [], []
    for object_index, object_id in enumerate(object_ids):
        rows = []
        for frame, logits in method.items():
            gt = np.asarray(Image.open(annotation_dir / f"{frame:05d}.png")) == object_id
            pred = logits[object_index, 0].numpy() > 0
            j = float(db_eval_iou(gt, pred))
            f = float(db_eval_boundary(gt, pred))
            rows.append({"frame": frame, "J": j, "F": f, "J&F": (j + f) / 2})
            all_j.append(j)
            all_f.append(f)
        mean_j, mean_f = float(np.mean([x["J"] for x in rows])), float(np.mean([x["F"] for x in rows]))
        per_object[str(object_id)] = {"J": mean_j, "F": mean_f, "J&F": (mean_j + mean_f) / 2, "frames": rows}
    mean_j, mean_f = float(np.mean(all_j)), float(np.mean(all_f))
    return {"J": mean_j, "F": mean_f, "J&F": (mean_j + mean_f) / 2, "per_object": per_object}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam2-repo", required=True, type=Path)
    parser.add_argument("--small-checkpoint", required=True, type=Path)
    parser.add_argument("--base-checkpoint", required=True, type=Path)
    parser.add_argument("--davis-root", required=True, type=Path)
    parser.add_argument("--sequence", default="motocross-jump")
    parser.add_argument("--switch-frame", default=20, type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    sam2_repo = args.sam2_repo.resolve()
    upstream_sha = verify_sam2_checkout(sam2_repo)
    from sam2.build_sam import build_sam2_video_predictor

    video = args.davis_root / "JPEGImages" / "480p" / args.sequence
    annotations = args.davis_root / "Annotations" / "480p" / args.sequence
    frames = sorted(video.glob("*.jpg"))
    labels = np.asarray(Image.open(annotations / "00000.png"))
    object_ids = [int(x) for x in np.unique(labels) if x != 0]
    if not frames or not object_ids or not 0 <= args.switch_frame < len(frames) - 1:
        raise ValueError("invalid DAVIS sequence, objects, or switch frame")

    torch.manual_seed(7)
    torch.set_num_threads(4)

    def build(config: str, checkpoint: Path):
        return build_sam2_video_predictor(config, str(checkpoint), device=args.device,
                                          apply_postprocessing=False)

    with torch.inference_mode():
        small = build("configs/sam2.1/sam2.1_hiera_s.yaml", args.small_checkpoint)
        small_state = small.init_state(str(video), offload_video_to_cpu=True, offload_state_to_cpu=True)
        for object_id in object_ids:
            small.add_new_mask(small_state, frame_idx=0, obj_id=object_id, mask=labels == object_id)
        reached = None
        for frame, _, _ in small.propagate_in_video(small_state, start_frame_idx=0):
            reached = int(frame)
            if reached == args.switch_frame:
                break
        if reached != args.switch_frame:
            raise AssertionError("Small source did not reach switch frame")
        source_packet = export_source(small_state, current_frame_idx=args.switch_frame)
        source_wire = source_packet.to_bytes()
        translated_wire = MemoryTranslator(nn.Identity(), nn.Identity()).translate_bytes(source_wire)
        translated_packet = MemoryPacket.from_bytes(translated_wire)
        wire_exact = all(
            torch.equal(a.maskmem_features.cpu(), b.maskmem_features)
            and torch.equal(a.obj_ptr.cpu(), b.obj_ptr)
            for ga, gb in zip(source_packet.records, translated_packet.records)
            for a, b in zip(ga, gb)
        )
        small_native = collect(TargetSession(small, small_state, args.switch_frame, False).propagate())
        del small_state, small
        gc.collect()

        base_handoff = build("configs/sam2.1/sam2.1_hiera_b+.yaml", args.base_checkpoint)
        handoff_state = init_sam2_inference_state_without_warmup(
            base_handoff, video_path=str(video), offload_video_to_cpu=True, offload_state_to_cpu=True)
        session = receive_target(base_handoff, handoff_state, translated_wire)
        reconstructed = {
            "object_ids_equal": session.state["obj_ids"] == object_ids,
            "history_record_count": sum(
                len(records) for object_output in session.state["output_dict_per_obj"].values()
                for records in object_output.values()),
            "packet_record_count": sum(len(records) for records in translated_packet.records),
        }
        transferred = collect(session.propagate())
        del session, handoff_state, base_handoff
        gc.collect()

        base_native_model = build("configs/sam2.1/sam2.1_hiera_b+.yaml", args.base_checkpoint)
        base_state = base_native_model.init_state(
            str(video), offload_video_to_cpu=True, offload_state_to_cpu=True)
        for object_id in object_ids:
            base_native_model.add_new_mask(base_state, frame_idx=0, obj_id=object_id,
                                           mask=labels == object_id)
        base_native = {
            int(frame): logits.detach().cpu().float()
            for frame, _, logits in base_native_model.propagate_in_video(base_state, start_frame_idx=0)
            if frame > args.switch_frame
        }

    db_eval_iou, db_eval_boundary, metric_path = load_metrics(sam2_repo)
    methods = {"small_native": small_native, "small_to_base_identity": transferred,
               "base_native": base_native}
    scores = {name: score(value, annotations, object_ids, db_eval_iou, db_eval_boundary)
              for name, value in methods.items()}
    report = {
        "schema_version": "cmmt.davis_small_to_base.v1",
        "scope": "one DAVIS sequence; Small to Base+ Identity handoff baseline",
        "sequence": args.sequence,
        "frame_count": len(frames),
        "object_ids": object_ids,
        "switch_frame": args.switch_frame,
        "evaluated_frames": sorted(transferred),
        "translator": "Identity (no trained nonlinear translator checkpoint)",
        "wire_bytes": len(source_wire),
        "wire_transferred_tensors_bitwise_equal": wire_exact,
        "target_reconstruction": reconstructed,
        "comparisons": {
            "handoff_vs_small_native": compare(transferred, small_native),
            "handoff_vs_base_native": compare(transferred, base_native),
        },
        "davis_style_metrics": scores,
        "verdict": {
            "api_handoff_completed": len(transferred) == len(frames) - args.switch_frame - 1,
            "wire_identity_preserved_100_percent": wire_exact,
            "cross_model_inference_state_preserved_100_percent": False,
        },
        "limitations": [
            "Single DAVIS sequence, one first-frame prompt, and one switch point.",
            "Identity directly copies compatible tensor shapes; no learned nonlinear translator checkpoint was used.",
            "Cross-model output equality is not expected and cannot establish inference-state preservation.",
            "J/F are lightweight per-video DAVIS-style metrics, not the official DAVIS benchmark harness.",
        ],
        "provenance": {
            "seed": 7,
            "device": args.device,
            "torch_version": torch.__version__,
            "upstream_sha": upstream_sha,
            "small_checkpoint": str(args.small_checkpoint.resolve()),
            "small_checkpoint_sha256": sha256(args.small_checkpoint),
            "base_checkpoint": str(args.base_checkpoint.resolve()),
            "base_checkpoint_sha256": sha256(args.base_checkpoint),
            "dataset_root": str(args.davis_root.resolve()),
            "metric_implementation": str(metric_path),
            "code_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
            "elapsed_seconds": time.monotonic() - started,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"], "metrics": {
        key: {name: value for name, value in metric.items() if name != "per_object"}
        for key, metric in scores.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
