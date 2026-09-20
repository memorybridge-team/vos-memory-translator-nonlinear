"""Checkpoint-backed minimal API smoke on a generated three-frame video."""
import argparse
import hashlib
import json
import subprocess
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from vos_memory_inspector.handoff_api import MemoryTranslator, export_source, receive_target
from vos_memory_inspector.sam2_state import init_sam2_inference_state_without_warmup
from vos_memory_inspector.upstream import verify_sam2_checkout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam2-repo", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--source", choices=("small", "base_plus"), default="small")
    parser.add_argument("--head", choices=("identity", "example_mlp"), default="identity")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sha = verify_sam2_checkout(args.sam2_repo.resolve())
    from sam2.build_sam import build_sam2_video_predictor
    torch.manual_seed(7)
    torch.set_num_threads(4)
    configs = {"small": "s", "base_plus": "b+"}

    def build(size):
        return build_sam2_video_predictor(
            f"configs/sam2.1/sam2.1_hiera_{configs[size]}.yaml",
            str(args.checkpoint_dir / f"sam2.1_hiera_{size}.pt"),
            device=args.device, apply_postprocessing=False)

    with tempfile.TemporaryDirectory(prefix="cmmt-api-") as tmp, torch.inference_mode():
        path = Path(tmp)
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:40, 20:40] = True
        for frame in range(3):
            rgb = np.zeros((64,64,3), dtype=np.uint8)
            rgb[mask] = (220, 90, 40)
            Image.fromarray(rgb).save(path / f"{frame:05d}.jpg")
        source = build(args.source)
        state = source.init_state(str(path), offload_video_to_cpu=True)
        prompt_frame = 2 if args.reverse else 0
        source.add_new_mask(state, frame_idx=prompt_frame, obj_id=1, mask=mask)
        for frame, _, _ in source.propagate_in_video(state, start_frame_idx=prompt_frame,
                                                    reverse=args.reverse):
            if frame == 1:
                break
        wire = export_source(state, current_frame_idx=1, reverse=args.reverse).to_bytes()
        def head(dim):
            return nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, dim))
        translator = (MemoryTranslator(nn.Identity(), nn.Identity()) if args.head == "identity"
                      else MemoryTranslator(head(64), head(256)))
        translated = translator.translate_bytes(wire)
        target = build("base_plus")
        target_feature_frames = []
        original_get_image_feature = target._get_image_feature
        def counted_features(self, inference_state, frame_idx, batch_size):
            target_feature_frames.append(frame_idx)
            return original_get_image_feature(inference_state, frame_idx, batch_size)
        target._get_image_feature = types.MethodType(counted_features, target)
        target_state = init_sam2_inference_state_without_warmup(
            target, video_path=str(path), offload_video_to_cpu=True)
        session = receive_target(target, target_state, translated)
        outputs = list(session.propagate())
        expected_frame = 0 if args.reverse else 2
        assert len(outputs) == 1 and outputs[0][0] == expected_frame
        assert target_feature_frames and set(target_feature_frames) == {expected_frame}
        report = dict(source=args.source, target="base_plus", reverse=args.reverse,
                      seed=7, upstream_sha=sha, wire_bytes=len(wire),
                      frames=[x[0] for x in outputs], translator=args.head,
                      note="Synthetic checkpoint smoke, not segmentation benchmark")
        report["device"] = args.device
        report["target_feature_frames"] = target_feature_frames
        report["torch_version"] = torch.__version__
        def checksum(path):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
        report["checkpoint_sha256"] = {
            size: checksum(args.checkpoint_dir / f"sam2.1_hiera_{size}.pt")
            for size in {args.source, "base_plus"}}
        report["code_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        report["working_tree_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))
        if args.source == "base_plus" and args.head == "identity":
            # Use the same API wrapper for the upstream reverse-at-zero workaround.
            from vos_memory_inspector.handoff_api import TargetSession
            native = list(TargetSession(source, state, 1, args.reverse).propagate())
            diff = (outputs[0][2] - native[0][2]).abs().max().item()
            report["native_max_abs_error"] = diff
            report["native_mask_agreement"] = float(
                ((outputs[0][2] > 0) == (native[0][2] > 0)).float().mean())
            assert diff < 1e-4, report
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))


if __name__ == "__main__":
    main()
