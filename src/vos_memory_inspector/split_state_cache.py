"""Lossless, resumable separation of v2 pair archives into model states.

Only CPU serialization is used. The input archives are never modified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import uuid

import torch

from .state_schema import CanonicalState, StateSpec, validate_paired_state_contract

PAIR_SCHEMA = "cmmt.prepared_handoff_case.v2"
STATE_SCHEMA = "cmmt.model_state.v1"
RECORD_SCHEMA = "cmmt.split_state_pair.v1"
MODELS = {"sam2.1-tiny": "tiny", "sam2.1-small": "small",
          "sam2.1-base-plus": "base_plus", "sam2.1-large": "large"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _inside(root, relative):
    path = root / relative
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"path escapes output root: {relative}")
    return path


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _json(path, value):
    _atomic(path, (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode())


def _load(data):
    with torch.serialization.safe_globals([CanonicalState, StateSpec]):
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def _equal(a, b, label="payload"):
    """Compare every tensor bit, including NaN payloads and signed zeros."""
    if type(a) is not type(b):
        raise ValueError(f"type changed: {label}")
    if isinstance(a, torch.Tensor):
        if a.dtype != b.dtype or a.shape != b.shape or a.layout != b.layout:
            raise ValueError(f"tensor specification changed: {label}")
        if a.layout != torch.strided:
            raise ValueError(f"unsupported tensor layout: {label}")
        aa = a.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        bb = b.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        if not torch.equal(aa, bb):
            raise ValueError(f"tensor bits changed: {label}")
    elif is_dataclass(a):
        for f in fields(a):
            _equal(getattr(a, f.name), getattr(b, f.name), label + "." + f.name)
    elif isinstance(a, Mapping):
        if a.keys() != b.keys():
            raise ValueError(f"mapping keys changed: {label}")
        for k in a:
            _equal(a[k], b[k], label + "." + str(k))
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise ValueError(f"sequence length changed: {label}")
        for i, (x, y) in enumerate(zip(a, b)):
            _equal(x, y, label + f"[{i}]")
    elif a != b:
        raise ValueError(f"value changed: {label}")


def _write_torch(root, relative, value):
    path = _inside(root, relative)
    # Clone tensor storage so a tensor view cannot serialize an entire pair's storage.
    def compact(v):
        if isinstance(v, torch.Tensor):
            return v.detach().cpu().clone(memory_format=torch.contiguous_format)
        if is_dataclass(v):
            return type(v)(**{f.name: compact(getattr(v, f.name)) for f in fields(v)})
        if isinstance(v, dict):
            return {k: compact(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(compact(x) for x in v)
        return v
    buffer = io.BytesIO()
    torch.save(compact(value), buffer)
    _atomic(path, buffer.getvalue())
    digest = sha256(path)
    _atomic(Path(str(path) + ".sha256"), f"{digest}  {path.name}\n".encode())
    _equal(value, _load(path.read_bytes()))
    return dict(path=relative, sha256=digest, bytes=path.stat().st_size)


def _read_ref(root, ref):
    path = _inside(root, ref["path"])
    if path.stat().st_size != ref["bytes"] or sha256(path) != ref["sha256"]:
        raise ValueError(f"output checksum mismatch: {path}")
    if Path(str(path) + ".sha256").read_text().split()[0] != ref["sha256"]:
        raise ValueError(f"output sidecar mismatch: {path}")
    return path


def load_split_pair(root: str | Path, record: dict) -> dict:
    """Rebuild the original v2 payload from a pairs.jsonl entry; verify all hashes."""
    root = Path(root).resolve()
    if record.get("schema_version") != RECORD_SCHEMA:
        raise ValueError("unsupported split pair record")
    value = _load(_read_ref(root, record["context"]).read_bytes())
    for role in ("source", "target"):
        state = _load(_read_ref(root, record[role]).read_bytes())
        if state.get("schema_version") != STATE_SCHEMA or state["model_id"] != record[role]["model_id"]:
            raise ValueError("split state model identity mismatch")
        if state["case_id"] != record["case_id"]:
            raise ValueError("split state case identity mismatch")
        value[role + "_canonical"] = state["canonical_state"]
    validate_paired_state_contract(value["source_canonical"], value["target_canonical"])
    return value


def split_one(path, input_root, output_root):
    relative = path.relative_to(input_root).as_posix()
    if not path.resolve().is_relative_to(input_root):
        raise ValueError(f"input symlink escapes root: {path}")
    before = _stamp(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    sidecar = Path(str(path) + ".sha256")
    tokens = sidecar.read_text().split()
    if not tokens or not re.fullmatch(r"[0-9a-f]{64}", tokens[0]) or tokens[0] != digest:
        raise ValueError(f"input checksum mismatch: {path}")
    if Path(str(path) + ".writer.lock").exists():
        raise ValueError(f"input has active writer: {path}")
    value = _load(raw)
    if not isinstance(value, dict) or value.get("schema_version") != PAIR_SCHEMA:
        raise ValueError(f"only v2 prepared caches are supported: {path}")
    md = value["metadata"]
    if md.get("cache_mode") != "state_only":
        raise ValueError(f"state_only cache required: {path}")
    models = [md.get(role + "_model_id") for role in ("source", "target")]
    if any(m not in MODELS for m in models) or models[0] == models[1]:
        raise ValueError(f"unsupported model direction: {models}")
    for role in ("source", "target"):
        if not isinstance(value[role + "_canonical"], CanonicalState):
            raise TypeError("CanonicalState required")
    validate_paired_state_contract(value["source_canonical"], value["target_canonical"])
    case_id = hashlib.sha256(relative.encode()).hexdigest()
    prefix = f"pairs/{case_id[:2]}/{case_id}"
    commit = _inside(output_root, prefix + ".json")
    prepare = Path(str(path)[:-3] + ".prepare.json")
    prepare_data = prepare.read_bytes() if prepare.is_file() else None
    resumed = commit.exists()
    if resumed:
        record = json.loads(commit.read_text())
        if record["input_relative_path"] != relative or record["input_sha256"] != digest:
            raise ValueError(f"input changed since split: {path}")
        _equal(value, load_split_pair(output_root, record))
        if ("prepare" in record) != (prepare_data is not None):
            raise ValueError(f"preparation metadata presence changed: {path}")
        if "prepare" in record:
            if prepare_data != _read_ref(output_root, record["prepare"]).read_bytes():
                raise ValueError(f"preparation metadata changed: {path}")
    else:
        record = dict(schema_version=RECORD_SCHEMA, case_id=case_id,
                      input_relative_path=relative, input_sha256=digest, input_bytes=len(raw))
        for role, model in zip(("source", "target"), models):
            state_path = f"states/{MODELS[model]}/{case_id[:2]}/{case_id}.pt"
            state = dict(schema_version=STATE_SCHEMA, model_id=model, case_id=case_id,
                         canonical_state=value[role + "_canonical"])
            record[role] = dict(_write_torch(output_root, state_path, state), model_id=model)
        context = {k: v for k, v in value.items() if k not in ("source_canonical", "target_canonical")}
        record["context"] = _write_torch(output_root, prefix + ".metadata.pt", context)
        if prepare_data is not None:
            data = prepare_data
            dest = prefix + ".prepare.json"
            _atomic(_inside(output_root, dest), data)
            checksum = hashlib.sha256(data).hexdigest()
            _atomic(_inside(output_root, dest + ".sha256"), f"{checksum}\n".encode())
            record["prepare"] = dict(path=dest, sha256=checksum, bytes=len(data))
        _equal(value, load_split_pair(output_root, record))
    if _stamp(path) != before or sidecar.read_text().split()[0] != digest:
        raise ValueError(f"input changed during split: {path}")
    if (prepare.read_bytes() if prepare.is_file() else None) != prepare_data:
        raise ValueError(f"preparation metadata changed during split: {path}")
    if Path(str(path) + ".writer.lock").exists():
        raise ValueError(f"input has active writer: {path}")
    if not resumed:
        _json(commit, record)  # Commit only after both states and context pass round-trip verification.
    return record, resumed


def split_dataset(input_root, output_root, *, pattern="**/cache/**/*.pt", limit=None, workers=1):
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if not input_root.is_dir():
        raise ValueError("input root must be a directory")
    if output_root.is_relative_to(input_root) or input_root.is_relative_to(output_root):
        raise ValueError("input and output roots must be separate, non-nested directories")
    if workers < 1:
        raise ValueError("workers must be positive")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / ".split.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(schema_version=RECORD_SCHEMA, input_root=str(input_root), pattern=pattern)
        config_path = output_root / "split-config.json"
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("output belongs to a different input root or pattern")
        else:
            if any(p.name != ".split.lock" for p in output_root.iterdir()):
                raise ValueError("new output root must be empty")
            _json(config_path, config)
        paths = sorted(p for p in input_root.glob(pattern) if p.is_file())
        if not paths:
            raise ValueError("no input pair files matched")
        selected = paths if limit is None else paths[:limit]
        progress = dict(state="running", total_matched=len(paths), selected=len(selected),
                        limited=len(selected) != len(paths), verified=0, resumed=0, workers=workers)
        started = time.monotonic()
        index_tmp = output_root / "pairs.jsonl.partial"
        _json(output_root / "progress.json", progress)
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool, index_tmp.open("w", encoding="utf-8") as stream:
                task = partial(split_one, input_root=input_root, output_root=output_root)
                for record, resumed in pool.map(task, selected, chunksize=1):
                    stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                    progress.update(verified=progress["verified"] + 1, resumed=progress["resumed"] + int(resumed),
                                    elapsed_seconds=round(time.monotonic() - started, 1))
                    _json(output_root / "progress.json", progress)
                    if progress["verified"] % 100 == 0:
                        print(json.dumps(progress), flush=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(index_tmp, output_root / "pairs.jsonl")
            progress.update(state="complete", index_sha256=sha256(output_root / "pairs.jsonl"))
            _json(output_root / "progress.json", progress)
        except BaseException as exc:
            progress.update(state="failed", error=str(exc))
            _json(output_root / "progress.json", progress)
            raise
        return progress


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--pattern", default="**/cache/**/*.pt")
    parser.add_argument("--workers", type=int, default=1, help="Parallel CPU worker processes")
    parser.add_argument("--limit", type=int, help="Convert only the first N matched pairs for a sample run")
    args = parser.parse_args(argv)
    print(json.dumps(split_dataset(**vars(args)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
