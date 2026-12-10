"""AOTInductor (.pt2) export, load, and pre-dlopen CPU/architecture validation."""

from __future__ import annotations

import gc
import json
import logging
import os
import platform
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import torch

from ..config import AARCH64, Config, should_freeze
from ..layers import (
    attention as _attention,  # noqa: F401 - register custom ops before dlopen
)
from ..utils.loader import load_hf_weights

logger = logging.getLogger(__name__)

META_FILENAME = "vflorence_meta.json"
META_ARCHIVE_PATH = f"extra/{META_FILENAME}"
SCHEMA_VERSION = 1


@dataclass
class AOTIRunners:
    """Loaded AOTInductor callables and embedded metadata from a .pt2 package."""

    decode: Any
    encode: Any
    vision: Any | None
    meta: dict[str, Any]


def _read_cpuinfo() -> dict[str, str]:
    info: dict[str, str] = {}
    path = Path("/proc/cpuinfo")
    if not path.is_file():
        return info
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            if info:
                break
            continue
        key, sep, val = line.partition(":")
        if sep:
            info.setdefault(key.strip(), val.strip())
    return info


def collect_env_metadata() -> dict[str, Any]:
    """Collect host CPU microarchitecture and runtime versions (<1 ms, /proc/cpuinfo only)."""
    info = _read_cpuinfo()
    if AARCH64:
        vendor = info.get("CPU implementer", "unknown")
        family = info.get("CPU architecture", "unknown")
        if info.get("CPU variant"):
            family = f"{family}v{info['CPU variant']}"
        model = info.get("CPU part", "unknown")
    else:
        vendor = info.get("vendor_id", "unknown")
        family = info.get("cpu family", "unknown")
        model = info.get("model", "unknown")
    try:
        vca_ver = pkg_version("vllm-cpu-attn")
    except PackageNotFoundError:
        vca_ver = "unknown"
    return {
        "schema_version": SCHEMA_VERSION,
        "cpu_arch": platform.machine().lower(),
        "cpu_vendor": vendor,
        "cpu_family": family,
        "cpu_model": model,
        "num_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "vllm_cpu_attn_version": vca_ver,
    }


def read_aoti_metadata(aoti_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read extra/vflorence_meta.json and verify archive completeness without calling dlopen."""
    from torch.export.pt2_archive import PT2ArchiveReader

    path = Path(aoti_path)
    if not path.is_file() or path.suffix != ".pt2":
        raise RuntimeError(f"Expected a .pt2 archive file, got {path}")

    try:
        with PT2ArchiveReader(os.fspath(path)) as reader:
            names = reader.get_file_names()
            if META_ARCHIVE_PATH not in names:
                raise RuntimeError(
                    f"Missing {META_ARCHIVE_PATH} in AOTI archive {path}"
                )
            meta = json.loads(reader.read_string(META_ARCHIVE_PATH))
    except AssertionError as e:
        raise RuntimeError(f"Invalid AOTI archive {path}: {e}") from e
    if not isinstance(meta, dict):
        raise TypeError(
            f"Malformed {META_ARCHIVE_PATH} in {path}: expected JSON object, got {type(meta).__name__}"
        )
    required = ("decode", "encode", *(["vision"] if meta.get("has_vision") else []))
    missing = [
        n
        for n in required
        if not any(f.startswith(f"data/aotinductor/{n}/") for f in names)
    ]
    if missing:
        raise RuntimeError(f"Incomplete AOTI package {path}: missing {missing}")
    return meta


def validate_aoti_metadata(
    meta: dict[str, Any],
    config: Config,
    *,
    current_env: dict[str, Any] | None = None,
) -> None:
    """Validate .pt2 metadata against the live host and config BEFORE calling dlopen.

    AOTI compiles with -march=native, so packages require matching CPU microarch
    (arch, vendor, family, model — blocking e.g. c8i on c7i and c8g on c7g), plus
    matching PyTorch/vllm-cpu-attn versions and model architecture/shape bounds.
    """
    cur = collect_env_metadata() if current_env is None else current_env
    text_cfg = config.text_config
    heads = text_cfg.decoder_attention_heads
    expected: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        **{
            k: cur.get(k)
            for k in (
                "cpu_arch",
                "cpu_vendor",
                "cpu_family",
                "cpu_model",
                "torch_version",
                "vllm_cpu_attn_version",
            )
        },
        "dtype": str(config.dtype),
        "model_type": config.hf_config.model_type,
        "vocab_size": text_cfg.vocab_size,
        "num_decoder_layers": text_cfg.decoder_layers,
        "num_heads": heads,
        "head_dim": text_cfg.d_model // heads,
        "block_size": config.block_size,
        "has_vision": config.hf_config.model_type == "florence2"
        and config.image_size is not None,
        "image_size": list(config.image_size)
        if config.image_size is not None
        else None,
    }
    if config.image_seq_length is not None:
        expected["image_seq_length"] = config.image_seq_length

    errors = [
        f"{k} mismatch: package={meta.get(k)!r}, expected={v!r}"
        for k, v in expected.items()
        if meta.get(k) != v
    ]
    for cfg_name, cfg_val, meta_key in (
        ("max_num_seqs", config.max_num_seqs, "max_batch_size"),
        ("max_encoder_len", config.max_encoder_len, "max_encoder_len"),
        ("num_blocks", config.num_blocks, "max_num_blocks"),
    ):
        limit = meta.get(meta_key)
        if not isinstance(limit, int) or isinstance(limit, bool) or cfg_val > limit:
            errors.append(f"{cfg_name}={cfg_val} exceeds package {meta_key}={limit}")

    if errors:
        raise RuntimeError(
            "Incompatible AOTInductor package (refusing to dlopen):\n  - "
            + "\n  - ".join(errors)
        )
    if meta.get("num_threads") != cur.get("num_threads"):
        logger.warning(
            "AOTI package was compiled with num_threads=%s, running with num_threads=%s; "
            "compiled C++ kernels bake num_threads at export time",
            meta.get("num_threads"),
            cur.get("num_threads"),
        )


class _EncodeWithKV(torch.nn.Module):
    """Run encoder + all decoder cross-attn kv_proj layers in one frozen graph."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.kv_projs = torch.nn.ModuleList(
            [l.encoder_attn.kv_proj for l in model.decoder_layers]
        )

    def forward(
        self, input_ids: torch.Tensor, image_embeds: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, ...]:
        hidden = (
            self.model.encode(input_ids)
            if image_embeds is None
            else self.model.encode(input_ids, image_embeds=image_embeds)
        )
        return tuple(proj(hidden) for proj in self.kv_projs)


def _export_and_compile(
    name: str,
    module: torch.nn.Module,
    example_inputs: tuple[Any, ...],
    *,
    dynamic_shapes: Any = None,
    freezing: bool,
    max_autotune: bool = False,
) -> list[Any]:
    ts = time.perf_counter()
    ep = torch.export.export(
        module.eval(), example_inputs, dynamic_shapes=dynamic_shapes
    )
    args, kwargs = ep.example_inputs
    options: dict[str, Any] = {"aot_inductor.package": True, "freezing": freezing}
    if max_autotune:
        options["max_autotune"] = True
        options["coordinate_descent_tuning"] = True
    files = torch._inductor.aot_compile(
        ep.module(check_guards=False), args, kwargs or {}, options=options
    )
    del ep
    gc.collect()
    logger.info("AOTI exported %s in %.1f s", name, time.perf_counter() - ts)
    return files


@torch.inference_mode()
def export_aoti(config: Config, output_path: str | os.PathLike[str]) -> Path:
    """Export and AOTInductor-compile a vflorence model into a single .pt2 package."""
    t0 = time.perf_counter()
    out = Path(output_path)
    if out.suffix != ".pt2":
        raise ValueError(f"AOTInductor output_path must end with '.pt2', got {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    from torch._inductor.package.package import package_pt2

    compile_threads_ctx = (
        torch._inductor.config.patch(
            compile_threads=min(4, torch._inductor.config.compile_threads)
        )
        if "TORCHINDUCTOR_COMPILE_THREADS" not in os.environ
        else nullcontext()
    )

    model = load_hf_weights(config).eval()
    text_cfg = config.text_config
    decoder_layers = list(model.decoder_layers)
    num_decoder_layers = len(decoder_layers)
    num_heads = decoder_layers[0].self_attn.num_heads
    head_dim = decoder_layers[0].self_attn.head_dim
    vocab_size = model.lm_head.out_features
    has_vision = hasattr(model, "get_image_features") and config.image_size is not None

    max_batch = max(config.max_num_seqs, 256)
    max_enc_len = text_cfg.max_position_embeddings
    max_blocks = max(config.num_blocks, 4096)
    use_autotune = config.dtype == torch.bfloat16 and not AARCH64

    aoti_files: dict[str, list[Any]] = {}
    image_seq_length = config.image_seq_length
    min_encoder_len = 1

    with compile_threads_ctx:
        b_dim = torch.export.Dim("batch", min=1, max=max_batch)

        # 1. Vision tower + encoder (Florence-2 image path or BART text path).
        if has_vision:
            px = torch.zeros(1, 3, *config.image_size, dtype=config.dtype)
            vision = torch.nn.Sequential(
                model.model.vision_tower, model.model.multi_modal_projector
            )
            if image_seq_length is None:
                image_seq_length = vision(px).shape[1]
            aoti_files["vision"] = _export_and_compile(
                "vision", vision, (px,), freezing=should_freeze(config.dtype, "tower")
            )
            del vision

            min_encoder_len = image_seq_length + 1
            ex_seq = min(min_encoder_len + 2, max_enc_len)
            enc_ids = torch.tensor(
                [
                    [config.hf_config.image_token_id] * image_seq_length
                    + [text_cfg.eos_token_id] * (ex_seq - image_seq_length)
                ]
                * 2,
                dtype=torch.long,
            )
            enc_inputs: tuple[Any, ...] = (
                enc_ids,
                torch.zeros(2, image_seq_length, text_cfg.d_model, dtype=config.dtype),
            )
            enc_dyn_extra: tuple[Any, ...] = ({0: b_dim},)
        else:
            ex_seq = min(4, max_enc_len)
            enc_ids = torch.full((2, ex_seq), text_cfg.eos_token_id, dtype=torch.long)
            enc_inputs = (enc_ids,)
            enc_dyn_extra = ()

        s_dim = (
            torch.export.Dim("seq", min=min_encoder_len, max=max_enc_len)
            if max_enc_len > min_encoder_len
            else None
        )
        enc_dyn_ids = {0: b_dim, **({1: s_dim} if s_dim is not None else {})}
        aoti_files["encode"] = _export_and_compile(
            "encode",
            _EncodeWithKV(model),
            enc_inputs,
            dynamic_shapes=(enc_dyn_ids, *enc_dyn_extra),
            freezing=should_freeze(config.dtype, "encode"),
        )

        # 2. Decoder + lm_head (single dynamic batch graph, explicit mutable KV caches).
        nb_dim = torch.export.Dim("num_blocks", min=1, max=max_blocks)
        kv_shape = (8, num_heads, config.block_size, head_dim)
        ex_kvs = [
            torch.zeros(kv_shape, dtype=config.dtype)
            for _ in range(2 * num_decoder_layers)
        ]
        kv_dyn = [{0: nb_dim} for _ in ex_kvs]
        aoti_files["decode"] = _export_and_compile(
            "decode",
            model,
            (
                torch.full((2,), text_cfg.decoder_start_token_id, dtype=torch.long),
                torch.zeros(2, dtype=torch.long),
                ex_kvs,
            ),
            dynamic_shapes=({0: b_dim}, {0: b_dim}, kv_dyn),
            freezing=should_freeze(config.dtype, "decode", rows=2),
            max_autotune=use_autotune,
        )

        del ex_kvs, decoder_layers, model
        gc.collect()

    # 3. Package all sub-models + embedded metadata atomically into one .pt2 archive.
    meta = {
        **collect_env_metadata(),
        "dtype": str(config.dtype),
        "model_type": config.hf_config.model_type,
        "vocab_size": vocab_size,
        "num_decoder_layers": num_decoder_layers,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "block_size": config.block_size,
        "image_size": list(config.image_size)
        if config.image_size is not None
        else None,
        "image_seq_length": image_seq_length,
        "min_encoder_len": min_encoder_len,
        "max_batch_size": max_batch,
        "max_encoder_len": max_enc_len,
        "max_num_blocks": max_blocks,
        "has_vision": has_vision,
    }

    with tempfile.NamedTemporaryFile(
        dir=out.parent, prefix=".vflorence_", suffix=".pt2", delete=False
    ) as tmp_out:
        tmp_out_path = Path(tmp_out.name)
    try:
        package_pt2(
            os.fspath(tmp_out_path),
            aoti_files=aoti_files,
            extra_files={META_FILENAME: json.dumps(meta, indent=2, sort_keys=True)},
        )
        os.replace(tmp_out_path, out)
    except BaseException:
        tmp_out_path.unlink(missing_ok=True)
        raise

    logger.info(
        "Packaged AOTI bundle %s (%.1f MB) in %.1f s",
        out,
        out.stat().st_size / (1024**2),
        time.perf_counter() - t0,
    )
    return out


def load_aoti(config: Config, aoti_path: str | os.PathLike[str]) -> AOTIRunners:
    """Validate metadata before dlopen, then load AOTI runners via PyTorch's load_pt2()."""
    from torch._inductor.package.package import load_pt2

    t0 = time.perf_counter()
    path = Path(aoti_path)
    meta = read_aoti_metadata(path)
    validate_aoti_metadata(meta, config)

    # Ensure $TMPDIR exists before AOTIModelPackageLoader extracts sub-models into it.
    tmpdir = os.environ.get("TMPDIR") or tempfile.gettempdir()
    os.makedirs(tmpdir, exist_ok=True)
    tempfile.tempdir = None

    runners = load_pt2(os.fspath(path)).aoti_runners
    logger.info(
        "Loaded AOTI package %s (%s) in %.2f s",
        path,
        ", ".join(sorted(runners)),
        time.perf_counter() - t0,
    )
    return AOTIRunners(
        decode=runners["decode"],
        encode=runners["encode"],
        vision=runners["vision"] if meta["has_vision"] else None,
        meta=meta,
    )
