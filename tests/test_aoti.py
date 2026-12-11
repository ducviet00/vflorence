"""Unit and parity tests for AOTInductor (.pt2) export, load, CPU/arch guards, and S3 sync.

Run with:  PYTHONPATH=. .venv/bin/python tests/test_aoti.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import (
    BartConfig,
    Florence2Config,
)
from transformers import (
    BartForConditionalGeneration as HFBart,
)
from transformers import (
    Florence2ForConditionalGeneration as HFFlorence2,
)

from vflorence import LLM, Request, SamplingParams, export_aoti
from vflorence.config import Config
from vflorence.engine.aoti import (
    META_ARCHIVE_PATH,
    collect_env_metadata,
    load_aoti,
    read_aoti_metadata,
    validate_aoti_metadata,
)


def _make_tiny_florence2_checkpoint(
    root: Path,
    image_size: int = 32,
    *,
    d_model: int = 64,
    decoder_layers: int = 2,
    num_heads: int = 2,
) -> int:
    torch.manual_seed(0)
    cfg = Florence2Config(
        vision_config={
            "in_channels": 3,
            "num_heads": [2, 2, 2, 2],
            "num_groups": [2, 2, 2, 2],
            "patch_size": [7, 3, 3, 3],
            "patch_stride": [4, 2, 2, 2],
            "patch_padding": [3, 1, 1, 1],
            "patch_prenorm": [False, True, True, True],
            "embed_dim": [32, 64, 64, 128],
            "depths": [1, 1, 1, 1],
            "window_size": 4,
            "projection_dim": d_model,
            "max_position_embeddings": 64,
            "max_temporal_embeddings": 10,
        },
        text_config={
            "vocab_size": 256,
            "d_model": d_model,
            "encoder_layers": 2,
            "decoder_layers": decoder_layers,
            "encoder_attention_heads": num_heads,
            "decoder_attention_heads": num_heads,
            "encoder_ffn_dim": d_model * 2,
            "decoder_ffn_dim": d_model * 2,
            "max_position_embeddings": 128,
            "bos_token_id": 0,
            "pad_token_id": 1,
            "eos_token_id": 2,
            "decoder_start_token_id": 2,
        },
        image_token_id=250,
    )
    hf = HFFlorence2(cfg).eval()
    hf.save_pretrained(root)
    with torch.no_grad():
        img_len = hf.get_image_features(
            torch.zeros(1, 3, image_size, image_size)
        ).pooler_output.shape[1]
    (root / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "crop_size": {"height": image_size, "width": image_size},
                "image_seq_length": img_len,
            }
        )
    )
    return img_len


def _make_tiny_bart_checkpoint(root: Path) -> None:
    torch.manual_seed(1)
    cfg = BartConfig(
        vocab_size=256,
        d_model=64,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        max_position_embeddings=128,
        bos_token_id=0,
        pad_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=2,
    )
    HFBart(cfg).eval().save_pretrained(root)


def _assert_raises(exc: type[BaseException], substr: str, fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc as e:
        assert substr in str(e), f"expected {substr!r} in {e!r}"
    else:
        raise AssertionError(f"expected {exc.__name__}({substr!r}) from {fn.__name__}")


def _rewrite_pt2(
    src: Path, dst: Path, *, new_meta: object = None, drop_prefix: str | None = None
) -> None:
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w") as zout:
        for item in zin.infolist():
            if drop_prefix and drop_prefix in item.filename:
                continue
            if new_meta is not None and item.filename.endswith(META_ARCHIVE_PATH):
                zout.writestr(item, json.dumps(new_meta))
            else:
                zout.writestr(item, zin.read(item.filename))


def test_cpu_and_architecture_guards():
    base = collect_env_metadata()
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        small_ckpt = tmp_path / "small"
        large_ckpt = tmp_path / "large"
        img_len = _make_tiny_florence2_checkpoint(
            small_ckpt, d_model=64, decoder_layers=2, num_heads=2
        )
        _make_tiny_florence2_checkpoint(
            large_ckpt, d_model=128, decoder_layers=4, num_heads=4
        )
        small_cfg = Config(str(small_ckpt), max_num_seqs=8, dtype=torch.bfloat16)
        large_cfg = Config(str(large_ckpt), max_num_seqs=8, dtype=torch.bfloat16)

        c8i_meta = {
            **base,
            "cpu_arch": "x86_64",
            "cpu_vendor": "GenuineIntel",
            "cpu_family": "6",
            "cpu_model": "173",
            "dtype": "torch.bfloat16",
            "model_type": "florence2",
            "vocab_size": 256,
            "num_decoder_layers": 2,
            "num_heads": 2,
            "head_dim": 32,
            "block_size": small_cfg.block_size,
            "image_size": [32, 32],
            "image_seq_length": img_len,
            "has_vision": True,
            "max_batch_size": 32,
            "max_encoder_len": 128,
            "max_num_blocks": 4096,
        }
        c7i_host = {**c8i_meta, "cpu_model": "143"}

        # 1. Exact match passes; c8i -> c7i rejected before dlopen.
        validate_aoti_metadata(c8i_meta, small_cfg, current_env=c8i_meta)
        _assert_raises(
            RuntimeError,
            "cpu_model",
            validate_aoti_metadata,
            c8i_meta,
            small_cfg,
            current_env=c7i_host,
        )

        # 2. ARM64 c8g (Neoverse-V2) vs c7g (Neoverse-V1) rejected before dlopen.
        c8g_meta = {
            **c8i_meta,
            "cpu_arch": "aarch64",
            "cpu_vendor": "0x41",
            "cpu_family": "8v0x0",
            "cpu_model": "0xd4f",
        }
        c7g_host = {**c8g_meta, "cpu_family": "8v0x1", "cpu_model": "0xd40"}
        validate_aoti_metadata(c8g_meta, small_cfg, current_env=c8g_meta)
        _assert_raises(
            RuntimeError,
            "cpu_model",
            validate_aoti_metadata,
            c8g_meta,
            small_cfg,
            current_env=c7g_host,
        )

        # 3. Runtime version, corrupt limit type, architecture, suffix, and directory guards.
        _assert_raises(
            RuntimeError,
            "vllm_cpu_attn_version",
            validate_aoti_metadata,
            {**c8i_meta, "vllm_cpu_attn_version": "9.9.9"},
            small_cfg,
            current_env=c8i_meta,
        )
        _assert_raises(
            RuntimeError,
            "max_batch_size",
            validate_aoti_metadata,
            {**c8i_meta, "max_batch_size": None},
            small_cfg,
            current_env=c8i_meta,
        )
        _assert_raises(
            RuntimeError,
            "num_decoder_layers",
            validate_aoti_metadata,
            c8i_meta,
            large_cfg,
            current_env=c8i_meta,
        )
        _assert_raises(
            ValueError, ".pt2", export_aoti, large_cfg, tmp_path / "not_pt2.bin"
        )
        _assert_raises(ValueError, ".pt2", Config, str(small_ckpt), aoti_path=tmp_path)
        _assert_raises(RuntimeError, ".pt2", read_aoti_metadata, tmp_path)

    print(
        f"[OK] CPU, ARM64, suffix, directory, and arch guards ({base['cpu_arch']}-{base['cpu_vendor']}-{base['cpu_family']}-{base['cpu_model']})"
    )


def test_florence2_aoti_fp32_and_bf16():
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "florence2_ckpt"
        img_len = _make_tiny_florence2_checkpoint(ckpt, image_size=32)

        # Copy config-only files (no weights) to prove AOTI skips HF weight load.
        cfg_only = tmp_path / "florence2_cfg_only"
        cfg_only.mkdir()
        for name in (
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
        ):
            src = ckpt / name
            if src.is_file():
                shutil.copy2(src, cfg_only / name)

        torch.manual_seed(42)
        px1 = torch.randn(3, 32, 32)
        px2 = torch.randn(3, 32, 32)
        reqs = [
            Request([250] * img_len + [0, 10, 11, 2], px1),
            Request([250] * img_len + [0, 20, 21, 22, 23, 2], px2),
            Request([250] * img_len + [0, 30, 31, 2], px1),
        ]

        # 1. FP32 exact parity (greedy + beams=3), plus compile_threads non-mutation check.
        pt2_fp32 = tmp_path / "f2_fp32.pt2"
        orig_compile_threads = torch._inductor.config.compile_threads
        export_aoti(Config(str(ckpt), max_num_seqs=8, dtype=torch.float32), pt2_fp32)
        assert torch._inductor.config.compile_threads == orig_compile_threads
        meta = read_aoti_metadata(pt2_fp32)
        assert (
            meta["model_type"] == "florence2"
            and meta["has_vision"]
            and meta["min_encoder_len"] == img_len + 1
        )

        # Missing required runner ("vision") and non-dict metadata rejected before dlopen.
        missing_vis_pt2 = tmp_path / "missing_vision.pt2"
        _rewrite_pt2(pt2_fp32, missing_vis_pt2, drop_prefix="data/aotinductor/vision/")
        _assert_raises(RuntimeError, "vision", read_aoti_metadata, missing_vis_pt2)
        _assert_raises(
            RuntimeError,
            "vision",
            load_aoti,
            Config(str(cfg_only), max_num_seqs=8, dtype=torch.float32),
            missing_vis_pt2,
        )

        bad_meta_pt2 = tmp_path / "non_dict_meta.pt2"
        _rewrite_pt2(pt2_fp32, bad_meta_pt2, new_meta=["not", "a", "dict"])
        _assert_raises(TypeError, "JSON object", read_aoti_metadata, bad_meta_pt2)

        # Wrong archive_format triggers PT2ArchiveReader AssertionError -> converted to RuntimeError.
        bad_fmt_pt2 = tmp_path / "wrong_fmt.pt2"
        with zipfile.ZipFile(bad_fmt_pt2, "w") as z:
            z.writestr("model/version", "3\n")
            z.writestr("model/archive_format", "not_pt2")
        _assert_raises(
            RuntimeError, "Invalid AOTI archive", read_aoti_metadata, bad_fmt_pt2
        )

        eager = LLM(str(ckpt), max_num_seqs=16, dtype=torch.float32, compile=False)
        aoti = LLM(
            str(cfg_only), max_num_seqs=16, dtype=torch.float32, aoti_path=pt2_fp32
        )
        assert aoti.runner.model is None and aoti.runner.aoti is not None

        for label, params, batch in [
            ("fp32 greedy b1", SamplingParams(max_tokens=8, num_beams=1), [reqs[0]]),
            ("fp32 greedy b3", SamplingParams(max_tokens=8, num_beams=1), reqs),
            ("fp32 beams=3 b1", SamplingParams(max_tokens=8, num_beams=3), [reqs[0]]),
            ("fp32 beams=3 b2", SamplingParams(max_tokens=8, num_beams=3), reqs[:2]),
        ]:
            ref = [
                o.completion_token_ids
                for o in eager.generate(batch, params, use_tqdm=False)
            ]
            got = [
                o.completion_token_ids
                for o in aoti.generate(batch, params, use_tqdm=False)
            ]
            assert ref == got, f"{label} mismatch:\n  ref={ref}\n  got={got}"
        print(
            "[OK] Florence-2 FP32 AOTI exact parity (greedy + beams=3, config-only dir)"
        )

        # Subprocess test: missing TMPDIR auto-created before load_pt2() and exact output preserved.
        params_g = SamplingParams(max_tokens=8, num_beams=1)
        expected_ok = eager.generate([reqs[0]], params_g, use_tqdm=False)[
            0
        ].completion_token_ids
        missing_tmpdir = tmp_path / "does_not_exist_yet" / "subtmp"
        sub_code = (
            "import json, os, sys, torch\n"
            "from pathlib import Path\n"
            "import vflorence.engine.aoti as aoti\n"
            "assert 'torch._inductor' not in sys.modules, 'inductor imported eagerly'\n"
            "env_meta = aoti.collect_env_metadata()\n"
            "assert 'torch._inductor' not in sys.modules, 'collect_env_metadata imported inductor'\n"
            "cfg_dir, pt2, img_len = sys.argv[1], sys.argv[2], int(sys.argv[3])\n"
            "from vflorence import LLM, Request, SamplingParams\n"
            "llm = LLM(cfg_dir, max_num_seqs=16, dtype=torch.float32, aoti_path=pt2)\n"
            "assert Path(os.environ['TMPDIR']).is_dir(), 'TMPDIR not created'\n"
            "torch.manual_seed(42)\n"
            "px1 = torch.randn(3, 32, 32)\n"
            "req = Request([250] * img_len + [0, 10, 11, 2], px1)\n"
            "out = llm.generate([req], SamplingParams(max_tokens=8, num_beams=1), use_tqdm=False)\n"
            "print('SUB_OUT:', json.dumps({'cpu_model': env_meta['cpu_model'], 'tokens': out[0].completion_token_ids}))\n"
        )
        r_sub = subprocess.run(
            [
                sys.executable,
                "-c",
                sub_code,
                str(cfg_only),
                str(pt2_fp32),
                str(img_len),
            ],
            env={
                **os.environ,
                "PYTHONPATH": os.getcwd(),
                "TMPDIR": str(missing_tmpdir),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_sub.returncode == 0, (
            f"subprocess load failed:\n{r_sub.stdout}\n{r_sub.stderr}"
        )
        sub_line = [l for l in r_sub.stdout.splitlines() if l.startswith("SUB_OUT:")][
            -1
        ]
        sub_res = json.loads(sub_line.removeprefix("SUB_OUT:").strip())
        assert sub_res["tokens"] == expected_ok, sub_res
        print("[OK] load_pt2 subprocess load + missing TMPDIR auto-create")

        # Non-contiguous pixel_values (e.g. HWC.permute(2, 0, 1)) must work in AOTI mode.
        px_noncontig = px1.permute(1, 2, 0).contiguous().permute(2, 0, 1)
        assert not px_noncontig.is_contiguous()
        noncontig_out = aoti.generate(
            [Request(reqs[0].input_ids, px_noncontig)], params_g, use_tqdm=False
        )
        assert noncontig_out[0].completion_token_ids == expected_ok

        # Invalid requests (incl. wrong image_token_id count) rejected per-request without aborting batch.
        mixed_batch = [
            reqs[0],
            Request([0, 10, 2], None),
            Request(reqs[0].input_ids, torch.zeros(4, 32, 32)),
            Request(reqs[0].input_ids, torch.zeros(1, 32, 32)),
            Request(reqs[0].input_ids, torch.zeros(3, 64, 64)),
            Request([250] * img_len, px1),
            Request([250] * (img_len + 2) + [0, 10, 2], px1),
            Request([250] * (img_len - 1) + [0, 10, 11, 2], px1),
        ]
        mixed_out = aoti.generate(mixed_batch, params_g, use_tqdm=False)
        assert mixed_out[0].completion_token_ids == expected_ok
        assert all(o.completion_token_ids == [] for o in mixed_out[1:])
        print(
            "[OK] LLMEngine._validate rejects bad AOTI requests (incl. image_token_id count)"
        )

        # 2. BF16 AOTI: greedy (b1 + b3), beams=3, and fp32/bf16 pixel_values.
        pt2_bf16 = tmp_path / "f2_bf16.pt2"
        export_aoti(Config(str(ckpt), max_num_seqs=8, dtype=torch.bfloat16), pt2_bf16)
        aoti_bf16 = LLM(
            str(cfg_only), max_num_seqs=16, dtype=torch.bfloat16, aoti_path=pt2_bf16
        )
        req_bf16_px = Request(reqs[0].input_ids, px1.to(torch.bfloat16))
        out_g1 = aoti_bf16.generate(
            [reqs[0]], SamplingParams(max_tokens=8, num_beams=1), use_tqdm=False
        )
        out_g1_bf16 = aoti_bf16.generate(
            [req_bf16_px], SamplingParams(max_tokens=8, num_beams=1), use_tqdm=False
        )
        assert out_g1[0].completion_token_ids == out_g1_bf16[0].completion_token_ids
        out_g3 = aoti_bf16.generate(
            reqs, SamplingParams(max_tokens=8, num_beams=1), use_tqdm=False
        )
        out_b3 = aoti_bf16.generate(
            reqs[:2], SamplingParams(max_tokens=8, num_beams=3), use_tqdm=False
        )
        assert len(out_g1) == 1 and len(out_g3) == 3 and len(out_b3) == 2
        assert all(len(o.completion_token_ids) > 0 for o in out_g1 + out_g3 + out_b3)
        print("[OK] Florence-2 BF16 AOTI (greedy + beams=3, fp32/bf16 pixels)")


def test_bart_aoti_fp32():
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "bart_ckpt"
        _make_tiny_bart_checkpoint(ckpt)
        pt2 = tmp_path / "bart_fp32.pt2"
        export_aoti(Config(str(ckpt), max_num_seqs=8, dtype=torch.float32), pt2)
        reqs = [
            Request([0, 5, 6, 7, 2]),
            Request([0, 12, 13, 14, 15, 16, 2]),
        ]
        eager = LLM(str(ckpt), max_num_seqs=12, dtype=torch.float32, compile=False)
        aoti = LLM(str(ckpt), max_num_seqs=12, dtype=torch.float32, aoti_path=pt2)
        for params in (
            SamplingParams(max_tokens=8, num_beams=1),
            SamplingParams(max_tokens=8, num_beams=3),
        ):
            ref = [
                o.completion_token_ids
                for o in eager.generate(reqs, params, use_tqdm=False)
            ]
            got = [
                o.completion_token_ids
                for o in aoti.generate(reqs, params, use_tqdm=False)
            ]
            assert ref == got, f"BART AOTI mismatch: ref={ref} got={got}"
        # Existing .pt2 bundles support do_sample=True with zero re-export (exact match vs eager).
        for params in (
            SamplingParams(max_tokens=8, num_beams=1, do_sample=True, top_k=1),
            SamplingParams(
                max_tokens=8,
                num_beams=1,
                do_sample=True,
                temperature=0.8,
                top_k=20,
                top_p=0.9,
                min_p=0.05,
            ),
            SamplingParams(
                max_tokens=8,
                num_beams=3,
                do_sample=True,
                temperature=0.8,
                top_k=20,
                top_p=0.9,
            ),
        ):
            torch.manual_seed(99)
            ref = [
                o.completion_token_ids
                for o in eager.generate(reqs, params, use_tqdm=False)
            ]
            torch.manual_seed(99)
            got = [
                o.completion_token_ids
                for o in aoti.generate(reqs, params, use_tqdm=False)
            ]
            assert ref == got, (
                f"BART AOTI do_sample mismatch: {params} ref={ref} got={got}"
            )
        _assert_raises(
            ValueError,
            "at least 1",
            aoti.add_request,
            Request([]),
            SamplingParams(max_tokens=4),
        )
        print("[OK] BART FP32 AOTI exact parity (greedy + beams=3 + do_sample)")


def test_s3_cache_helper():
    from examples import aoti_s3_cache as s3mod

    for bad_uri in (
        "http://bucket/pfx",
        "s3://",
        "s3:///only-prefix",
        "s3://bad bucket/pfx",
    ):
        _assert_raises(ValueError, "store_uri", s3mod._parse_s3_uri, bad_uri)

    class FakeClientError(Exception):
        def __init__(self, code: str):
            super().__init__(code)
            self.response = {"Error": {"Code": code}}

    class FakeS3:
        def __init__(self, *, fail_upload: bool = False):
            self.objects: dict[tuple[str, str], bytes] = {}
            self.fail_upload = fail_upload

        def head_object(self, Bucket, Key):
            if (Bucket, Key) not in self.objects:
                raise FakeClientError("404")
            return {"ContentLength": len(self.objects[(Bucket, Key)])}

        def download_file(self, bucket, key, filename, Config=None):
            if (bucket, key) not in self.objects:
                raise FakeClientError("404")
            Path(filename).write_bytes(self.objects[(bucket, key)])

        def upload_file(self, filename, bucket, key, Config=None):
            if self.fail_upload:
                raise RuntimeError("AccessDenied: PutObject")
            self.objects[(bucket, key)] = Path(filename).read_bytes()

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "podA" / "Florence-2-tiny"
        ckpt.parent.mkdir()
        _make_tiny_florence2_checkpoint(ckpt, image_size=32)

        # Content-based fingerprint: mtime bump preserves key; 1-byte weight change invalidates it.
        ckpt_copy = tmp_path / "podB" / "Florence-2-tiny"
        shutil.copytree(ckpt, ckpt_copy)
        future = time.time() + 7200
        for p in ckpt_copy.rglob("*"):
            if p.is_file():
                os.utime(p, (future, future))
        assert s3mod.checkpoint_fingerprint(str(ckpt)) == s3mod.checkpoint_fingerprint(
            str(ckpt_copy)
        )
        assert s3mod._s3_key(str(ckpt), torch.bfloat16) == s3mod._s3_key(
            str(ckpt_copy), torch.bfloat16
        )
        weight_f = next(
            p for p in ckpt_copy.iterdir() if p.suffix in (".safetensors", ".bin")
        )
        raw = bytearray(weight_f.read_bytes())
        raw[-1] ^= 0xFF
        weight_f.write_bytes(bytes(raw))
        assert s3mod.checkpoint_fingerprint(str(ckpt)) != s3mod.checkpoint_fingerprint(
            str(ckpt_copy)
        )

        # HF symlinked snapshots/<commit>/config.json -> blobs/<sha>: commit hash must change fingerprint.
        blob = tmp_path / "blobs" / "same_sha"
        blob.parent.mkdir()
        blob.write_bytes((ckpt / "config.json").read_bytes())
        snaps = []
        for commit in ("commit_aaa", "commit_bbb"):
            snap = tmp_path / "snapshots" / commit / "config.json"
            snap.parent.mkdir(parents=True)
            snap.symlink_to(blob)
            snaps.append(snap)
        with patch(
            "transformers.utils.cached_file",
            side_effect=lambda m, n, **kw: (
                str(snaps[0]) if n == "config.json" else None
            ),
        ):
            fp_a = s3mod.checkpoint_fingerprint("org/model")
        with patch(
            "transformers.utils.cached_file",
            side_effect=lambda m, n, **kw: (
                str(snaps[1]) if n == "config.json" else None
            ),
        ):
            fp_b = s3mod.checkpoint_fingerprint("org/model")
        assert fp_a != fp_b, (
            "HF snapshot commit hash must differentiate checkpoint_fingerprint"
        )

        # Wrong archive_format zip must be caught by _validate_pt2 (returns False, does not raise AssertionError).
        bad_fmt_pt2 = tmp_path / "bad_fmt.pt2"
        with zipfile.ZipFile(bad_fmt_pt2, "w") as z:
            z.writestr("model/version", "3\n")
            z.writestr("model/archive_format", "not_pt2")
        assert not s3mod._validate_pt2(
            bad_fmt_pt2, Config(str(ckpt), max_num_seqs=8, dtype=torch.float32)
        )

        # S3 key varies by threads and includes python/torch version.
        with patch("torch.get_num_threads", return_value=4):
            k_t4 = s3mod._s3_key(str(ckpt), torch.bfloat16)
        with patch("torch.get_num_threads", return_value=8):
            k_t8 = s3mod._s3_key(str(ckpt), torch.bfloat16)
        assert "/t4/" in k_t4 and "/t8/" in k_t8 and k_t4 != k_t8
        assert f"/py{sys.version_info.major}.{sys.version_info.minor}-torch" in k_t8

        # Poisoned remote .pt2 rebuilt & replaced; stale aotinductor_* in dedicated TMPDIR swept.
        fake = FakeS3()
        pt2_key = s3mod._s3_key(str(ckpt), torch.float32, "pfx")
        fake.objects[("my-bucket", pt2_key)] = b"corrupt-pt2-bytes"

        out1 = tmp_path / "pod1" / "model.pt2"
        ded_tmp = tmp_path / "pod1_tmpdir"
        stale_extract = ded_tmp / "aotinductor_oom_leftover"
        stale_extract.mkdir(parents=True)
        (stale_extract / "model.so").write_bytes(b"leaked")
        stale_build = ded_tmp / "vflorence_aoti_build_oom"
        stale_build.mkdir(parents=True)
        (stale_build / "tmp.o").write_bytes(b"leaked")

        orig_env = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        orig_tmpdir = os.environ.get("TMPDIR")
        os.environ["TMPDIR"] = str(ded_tmp)
        try:
            s3mod.prepare(
                model=str(ckpt),
                dtype_name="fp32",
                output=out1,
                store_uri="s3://my-bucket/pfx",
                max_num_seqs=8,
                s3_client=fake,
            )
        finally:
            if orig_tmpdir is None:
                os.environ.pop("TMPDIR", None)
            else:
                os.environ["TMPDIR"] = orig_tmpdir
            tempfile.tempdir = None

        assert out1.is_file()
        assert not stale_extract.exists(), (
            "stale aotinductor_* dir in dedicated TMPDIR must be cleaned"
        )
        assert not stale_build.exists(), (
            "stale vflorence_aoti_build_* dir in dedicated TMPDIR must be cleaned"
        )
        assert os.environ.get("TORCHINDUCTOR_CACHE_DIR") == orig_env
        assert fake.objects[("my-bucket", pt2_key)] == out1.read_bytes()

        # Pod 2 cache HIT: restores from S3 without calling export_aoti.
        out2 = tmp_path / "pod2" / "model.pt2"
        orig_export = s3mod.export_aoti
        try:

            def _must_not_build(*a, **kw):
                raise AssertionError("export_aoti should not run on S3 cache hit")

            s3mod.export_aoti = _must_not_build
            s3mod.prepare(
                model=str(ckpt),
                dtype_name="float32",
                output=out2,
                store_uri="s3://my-bucket/pfx",
                max_num_seqs=8,
                s3_client=fake,
            )
            assert out2.read_bytes() == out1.read_bytes()
        finally:
            s3mod.export_aoti = orig_export

        # Read-only IAM upload failure must NOT crash prepare().
        out3 = tmp_path / "pod3" / "model.pt2"
        s3mod.prepare(
            model=str(ckpt),
            dtype_name="float32",
            output=out3,
            store_uri="s3://my-bucket/pfx",
            max_num_seqs=8,
            s3_client=FakeS3(fail_upload=True),
        )
        assert out3.is_file()
        print(
            "[OK] examples/aoti_s3_cache.py content hash, TMPDIR sweep, URI/prefix, and RO-IAM"
        )


def main():
    test_cpu_and_architecture_guards()
    test_florence2_aoti_fp32_and_bf16()
    test_bart_aoti_fp32()
    test_s3_cache_helper()
    print("ALL AOTI TESTS PASSED")


if __name__ == "__main__":
    main()
