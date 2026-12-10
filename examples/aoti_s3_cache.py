"""Pod-startup AOTInductor (.pt2) S3 cache manager for AWS EKS (c7i / c8i).

Runs once BEFORE FastAPI starts:
  1. Cache HIT (normal scale-up): downloads the CPU- and thread-matched model.pt2
     from S3, validates its embedded CPU/architecture metadata before dlopen, and exits.
  2. Cache MISS (first deploy on a given CPU family/thread count/checkpoint):
     isolates TORCHINDUCTOR_CACHE_DIR in a TemporaryDirectory (wiping 3-4 GB of
     C++ build intermediates), builds model.pt2, uploads it to S3 (best-effort),
     and exits so build RAM is freed before serving.

Storage note for EKS:
  Mount a disk-backed emptyDir (not memory tmpfs) for --output and TMPDIR
  (>= 5 Gi on cache hit, >= 10 Gi on first deploy).

Recommended Docker entrypoint:
    export OMP_NUM_THREADS=8
    export MKL_NUM_THREADS=8            # do NOT set GOMP_SPINCOUNT=0
    export TORCHINDUCTOR_COMPILE_THREADS=8
    export TMPDIR=/var/tmp/vflorence    # dedicated disk-backed emptyDir on EKS
    export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4
    /app/.venv/bin/python examples/aoti_s3_cache.py \\
        --model /models/Florence-2-large \\
        --dtype bfloat16 \\
        --output /var/tmp/vflorence/model.pt2
    exec /app/.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 10080
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
import xxhash

from vflorence.config import Config
from vflorence.engine.aoti import (
    collect_env_metadata,
    export_aoti,
    read_aoti_metadata,
    validate_aoti_metadata,
)

_DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}
_SHARED_TMPDIRS = {"/tmp", "/var/tmp", "/dev/shm"}


def log(msg: str) -> None:
    print(f"[aoti_s3_cache] {msg}", file=sys.stderr, flush=True)


def checkpoint_fingerprint(model: str) -> str:
    """Deterministic xxh3_128 fingerprint of checkpoint configs and weights (no st_mtime)."""
    h = xxhash.xxh3_128()
    path = Path(model)
    if path.is_dir():
        for name in (
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
        ):
            f = path / name
            if f.is_file():
                data = f.read_bytes()
                h.update(f"cfg:{name}:{len(data)}\0".encode())
                h.update(data)
        for wf in sorted(path.iterdir()):
            if wf.is_file() and (
                wf.suffix in (".safetensors", ".bin") or wf.name.endswith(".index.json")
            ):
                h.update(f"wt:{wf.name}:{wf.stat().st_size}\0".encode())
                with wf.open("rb") as fh:
                    while chunk := fh.read(4 * 1024 * 1024):
                        h.update(chunk)
    else:
        from transformers.utils import cached_file

        h.update(f"hf:{model}\0".encode())
        for name in (
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
        ):
            cfg_file = cached_file(
                model, name, _raise_exceptions_for_missing_entries=False
            )
            if cfg_file is not None:
                # Do not resolve(): HF cache links snapshots/<commit>/<file> -> ../../blobs/<sha>.
                p = Path(cfg_file)
                data = p.read_bytes()
                h.update(f"snap:{p.parent.name}:{name}:{len(data)}\0".encode())
                h.update(data)
    return h.hexdigest()[:12]


def _s3_key(model: str, dtype: torch.dtype, base_prefix: str = "") -> str:
    env = collect_env_metadata()
    cpu_tag = (
        f"{env['cpu_arch']}-{env['cpu_vendor']}-{env['cpu_family']}-{env['cpu_model']}"
    )
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    dtype_norm = str(dtype).removeprefix("torch.")
    model_name = Path(model).name
    rel = (
        f"aoti/{cpu_tag}/t{env['num_threads']}/py{py_ver}-torch{env['torch_version']}-vca{env['vllm_cpu_attn_version']}/"
        f"{dtype_norm}/{model_name}-{checkpoint_fingerprint(model)}/model.pt2"
    )
    return f"{base_prefix}/{rel}".lstrip("/")


def _parse_s3_uri(store_uri: str) -> tuple[str, str]:
    if not store_uri.startswith("s3://"):
        raise ValueError(f"store_uri must start with 's3://', got {store_uri!r}")
    bucket, _, base_prefix = store_uri.removeprefix("s3://").partition("/")
    if not bucket or any(ch.isspace() for ch in bucket):
        raise ValueError(
            f"store_uri must include a non-empty bucket name, got {store_uri!r}"
        )
    return bucket, base_prefix.strip("/")


def _make_s3_client(endpoint_url: str | None = None):
    import boto3
    from boto3.s3.transfer import TransferConfig
    from botocore.config import Config as BotoConfig

    kwargs: dict = {"retries": {"total_max_attempts": 3, "mode": "standard"}}
    if endpoint_url:
        kwargs["s3"] = {"addressing_style": "path"}
    client = boto3.client(
        "s3",
        endpoint_url=endpoint_url or None,
        config=BotoConfig(connect_timeout=5, read_timeout=120, **kwargs),
    )
    transfer_cfg = TransferConfig(
        multipart_threshold=16 * 1024 * 1024,
        multipart_chunksize=16 * 1024 * 1024,
        max_concurrency=10,
        use_threads=True,
    )
    return client, transfer_cfg


def _is_missing_error(err: BaseException) -> bool:
    resp = getattr(err, "response", None)
    code = str(resp.get("Error", {}).get("Code", "")) if isinstance(resp, dict) else ""
    if code in ("404", "NoSuchKey", "NotFound"):
        return True
    if code in ("403", "AccessDenied"):
        # S3 returns 403 for missing keys when the pod IAM role lacks s3:ListBucket.
        log(
            "S3 returned 403 (missing key without s3:ListBucket, or access denied); treating as miss"
        )
        return True
    return False


def _download_if_exists(
    client, bucket: str, key: str, dst: Path, transfer_cfg=None
) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dst.parent, prefix=".dl_", suffix=dst.suffix, delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        client.download_file(bucket, key, str(tmp_path), Config=transfer_cfg)
        os.replace(tmp_path, dst)
        return True
    except BaseException as e:
        tmp_path.unlink(missing_ok=True)
        if _is_missing_error(e):
            return False
        raise


def _validate_pt2(path: Path, cfg: Config) -> bool:
    try:
        validate_aoti_metadata(read_aoti_metadata(path), cfg)
        return True
    except (RuntimeError, ValueError, TypeError, OSError) as e:
        log(f"package validation failed for {path} ({e})")
        return False


def _prepare_tmpdir() -> None:
    """Create dedicated $TMPDIR and sweep leftover AOTI temp dirs after OOMKilled restarts."""
    env_tmpdir = os.environ.get("TMPDIR")
    if not env_tmpdir:
        return
    tmpdir = Path(env_tmpdir)
    tmpdir.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = None
    if os.path.realpath(tmpdir) not in _SHARED_TMPDIRS:
        for pattern in ("aotinductor_*", "vflorence_aoti_build_*"):
            for d in tmpdir.glob(pattern):
                if d.is_dir() and not d.is_symlink():
                    shutil.rmtree(d, ignore_errors=True)


def prepare(
    *,
    model: str,
    dtype_name: str,
    output: Path,
    store_uri: str | None,
    endpoint_url: str | None = None,
    max_num_seqs: int = 32,
    s3_client=None,
) -> Path:
    """Ensure a host-compatible .pt2 exists at ``output`` (S3 fetch or local build + upload)."""
    t0 = time.monotonic()
    dtype = _DTYPE_MAP[dtype_name]
    cfg = Config(model=model, max_num_seqs=max_num_seqs, dtype=dtype)
    _prepare_tmpdir()

    if output.is_file():
        if _validate_pt2(output, cfg):
            log(f"local .pt2 valid at {output}")
            return output
        output.unlink(missing_ok=True)

    client = bucket = pt2_key = transfer_cfg = None
    remote_invalid = False
    if store_uri:
        bucket, base = _parse_s3_uri(store_uri)
        if s3_client is not None:
            client = s3_client
        else:
            client, transfer_cfg = _make_s3_client(endpoint_url)
        pt2_key = _s3_key(model, dtype, base)
        try:
            downloaded = _download_if_exists(
                client, bucket, pt2_key, output, transfer_cfg=transfer_cfg
            )
        except Exception as e:  # noqa: BLE001
            log(
                f"S3 download failed for {pt2_key} ({e!r}); falling back to local build"
            )
            downloaded = False
        if downloaded:
            if _validate_pt2(output, cfg):
                log(
                    f"restored {pt2_key} ({output.stat().st_size / 1024**2:.1f} MB) in {time.monotonic() - t0:.1f}s"
                )
                return output
            log(f"downloaded {pt2_key} failed validation; will rebuild and replace")
            output.unlink(missing_ok=True)
            remote_invalid = True
        else:
            log(
                f"no precompiled .pt2 at s3://{bucket}/{pt2_key}; building on first deploy"
            )

    # Isolate TORCHINDUCTOR_CACHE_DIR so 3-4 GB of C++ build intermediates are deleted right after export.
    with tempfile.TemporaryDirectory(prefix="vflorence_aoti_build_") as build_tmp:
        from torch._inductor.codecache import CacheBase

        prev_inductor_env = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = build_tmp
        CacheBase.get_local_cache_path.cache_clear()
        try:
            export_aoti(cfg, output)
        finally:
            if prev_inductor_env is None:
                os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
            else:
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = prev_inductor_env
            CacheBase.get_local_cache_path.cache_clear()

    log(
        f"built {output} ({output.stat().st_size / 1024**2:.1f} MB) in {time.monotonic() - t0:.1f}s"
    )

    # Best-effort upload so read-only IAM or transient network errors never abort pod startup.
    if client is not None:
        try:
            exists = False
            if not remote_invalid:
                try:
                    client.head_object(Bucket=bucket, Key=pt2_key)
                    exists = True
                except Exception as e:
                    if not _is_missing_error(e):
                        raise
            if exists:
                log(f"sibling pod already published {pt2_key}; skipping upload")
            else:
                up_start = time.monotonic()
                client.upload_file(str(output), bucket, pt2_key, Config=transfer_cfg)
                log(f"uploaded {pt2_key} in {time.monotonic() - up_start:.1f}s")
        except Exception as e:  # noqa: BLE001
            log(f"S3 upload failed ({e!r}); continuing with local {output}")

    return output


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch or first-deploy-build a CPU-matched vflorence AOTI .pt2 bundle."
    )
    parser.add_argument(
        "--model", required=True, help="HF model ID or local checkpoint dir."
    )
    parser.add_argument(
        "--store-uri", default=None, help="S3 URI (defaults to $VFLORENCE_AOTI_S3_URI)."
    )
    parser.add_argument("--dtype", default="bfloat16", choices=sorted(_DTYPE_MAP))
    parser.add_argument(
        "--output", default="/tmp/vflorence/model.pt2", help="Local .pt2 destination."
    )
    parser.add_argument("--max-num-seqs", type=int, default=32)
    args = parser.parse_args()

    try:
        prepare(
            model=args.model,
            dtype_name=args.dtype,
            output=Path(args.output),
            store_uri=args.store_uri or os.environ.get("VFLORENCE_AOTI_S3_URI"),
            endpoint_url=os.environ.get("S3_ENDPOINT_URL"),
            max_num_seqs=args.max_num_seqs,
        )
        return 0
    except Exception as e:  # noqa: BLE001
        log(f"prepare failed: {e!r}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
