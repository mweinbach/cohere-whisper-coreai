"""Verify exported Core AI Cohere Transcribe 2.0 bundles against PyTorch & ground-truth samples.

Checks both tensor-level PSNR (encoder, decoder prefill/step, CTC, word boundary) and
end-to-end multilingual transcription + word timestamps across included FLEURS test clips.

Usage:
    .venv/bin/python -m cohere_coreai.verify --models all
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import torch
from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from .convert import MODEL_SPECS, REPO_ROOT
from .infer import CoreAICohereTranscribe
from .wrappers import (
    CohereAsrV2AlignmentWrapper,
    CohereAsrV2DecoderWrapper,
    CohereAsrV2EncoderWrapper,
)

# Diverse subset across European, APAC, and MENA scripts in tests/samples.json
DEFAULT_LANGUAGES = ("en", "de", "fr", "es", "ja", "ar")


def _psnr(ref: np.ndarray, test: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    test64 = test.astype(np.float64)
    mse = float(np.mean((ref64 - test64) ** 2))
    if mse == 0.0:
        return float("inf")
    peak = float(np.max(np.abs(ref64)))
    return float(20.0 * np.log10(peak / np.sqrt(mse))) if peak > 0.0 else float("inf")


async def verify_bundle(
    model_key: str,
    bundle_dir: Path,
    languages: tuple[str, ...] = DEFAULT_LANGUAGES,
    min_psnr: float | None = None,
) -> dict:
    spec = MODEL_SPECS[model_key]
    source_dir: Path = spec["local_dir"]
    if not bundle_dir.exists():
        raise FileNotFoundError(f"Exported bundle not found: {bundle_dir}")

    with open(bundle_dir / "metadata.json") as f:
        meta = json.load(f)
    dtype_str = meta["dtype"]
    compression = meta.get("compression", "none")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_str]

    if min_psnr is None:
        min_psnr = 40.0 if compression == "none" else 25.0

    print(f"\n============================================================")
    print(f"Verifying {bundle_dir.name} ({spec['params']}, dtype={dtype_str}, compression={compression})")
    print(f"Bundle: {bundle_dir} (total: {meta.get('total_size_mb', 0):.1f} MB)")
    print(f"============================================================")

    # --- 1. Tensor-level PSNR parity against PyTorch reference ---
    processor = AutoProcessor.from_pretrained(str(source_dir))
    hf_model = AutoModelForSpeechSeq2Seq.from_pretrained(str(source_dir), dtype=dtype).eval()
    enc_w = CohereAsrV2EncoderWrapper(hf_model).eval()
    dec_w = CohereAsrV2DecoderWrapper(hf_model).eval()
    aln_w = CohereAsrV2AlignmentWrapper(hf_model).eval()

    en_wav = source_dir / "tests" / "audio" / "en_us-1671__row_000110.wav"
    inputs = processor.apply_transcription_request(str(en_wav), language="en")
    # Pad by 24 + alignment remainder (24..31 zero frames) to a multiple of 8 so we verify
    # masked attention / masked conv / masked GroupNorm as well as the 8x dynamic constraint.
    orig_t = int(inputs["input_features"].shape[1])
    pad_len = 24 + ((-orig_t) % 8)
    inp = torch.cat([inputs["input_features"].to(dtype), torch.zeros(1, pad_len, 128, dtype=dtype)], dim=1)
    msk = torch.cat([inputs["attention_mask"].to(torch.int32), torch.zeros(1, pad_len, dtype=torch.int32)], dim=1)
    prompt_ids = inputs["decoder_input_ids"].to(torch.int32)

    dec_cfg = hf_model.config.decoder_config
    n_layers = dec_cfg.num_hidden_layers
    n_kv = dec_cfg.num_key_value_heads
    head_dim = dec_cfg.head_dim
    max_len = meta["config"]["max_decoder_length"]
    s_q = int(prompt_ids.shape[1])

    pos_ids = torch.arange(s_q, dtype=torch.int32).unsqueeze(0)
    pos_ids2 = torch.arange(s_q + 1, dtype=torch.int32).unsqueeze(0)

    with torch.inference_mode():
        ref_ck, ref_cv, ref_em, ref_ts, ref_wb = enc_w(inp, msk)
        ref_wt, ref_wbl = aln_w(ref_ts, ref_wb, inp, msk)
        valid_t_enc = int(ref_em.sum().item())
        ref_ck_v = ref_ck[:, :, :, :valid_t_enc, :].contiguous()
        ref_cv_v = ref_cv[:, :, :, :valid_t_enc, :].contiguous()
        dec_w.key_cache.zero_()
        dec_w.value_cache.zero_()
        ref_logits = dec_w(prompt_ids, pos_ids, ref_ck_v, ref_cv_v)
        next_tok = ref_logits[:, -1:, :].argmax(dim=-1).to(torch.int32)
        ref_logits2 = dec_w(next_tok, pos_ids2, ref_ck_v, ref_cv_v)

    del hf_model, enc_w, dec_w, aln_w

    gpu_opts = (
        SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu())
        if SpecializationOptions.is_supported()
        else None
    )
    print(f"[INFO] Core AI OS framework specialization active: {SpecializationOptions.is_supported()}")

    def _exec(name: str):
        asset = AIModelAsset.load(bundle_dir / name)
        return asset.executable(gpu_opts) if gpu_opts is not None else asset.executable()

    async with _exec("encoder.aimodel") as m_enc, \
               _exec("decoder.aimodel") as m_dec, \
               _exec("alignment.aimodel") as m_aln:
        eo = await m_enc.load_function("main")(
            {"input_features": NDArray(inp.numpy()), "attention_mask": NDArray(msk.numpy())}
        )
        c_ck = eo["cross_k"].numpy()
        c_cv = eo["cross_v"].numpy()
        c_em = eo["encoder_attention_mask"].numpy()
        c_ts = eo["timestamp_hidden_states"].numpy()
        c_wb = eo["boundary_hidden_states"].numpy()

        ao = await m_aln.load_function("main")(
            {
                "timestamp_hidden_states": NDArray(c_ts),
                "boundary_hidden_states": NDArray(c_wb),
                "input_features": NDArray(inp.numpy()),
                "attention_mask": NDArray(msk.numpy()),
            }
        )
        c_wt = ao["word_timestamp_logits"].numpy()
        c_wbl = ao["word_boundary_logits"].numpy()

        c_ck_v = np.ascontiguousarray(c_ck[:, :, :, :valid_t_enc, :])
        c_cv_v = np.ascontiguousarray(c_cv[:, :, :, :valid_t_enc, :])
        np_dtype = np.float16 if dtype_str == "float16" else np.float32
        state = {
            "key_cache": NDArray(np.zeros((n_layers, 1, n_kv, max_len, head_dim), dtype=np_dtype)),
            "value_cache": NDArray(np.zeros((n_layers, 1, n_kv, max_len, head_dim), dtype=np_dtype)),
        }
        fn_dec = m_dec.load_function("main")
        do1 = await fn_dec(
            {
                "decoder_input_ids": NDArray(prompt_ids.numpy()),
                "position_ids": NDArray(pos_ids.numpy()),
                "cross_k": NDArray(c_ck_v),
                "cross_v": NDArray(c_cv_v),
            },
            state=state,
        )
        c_logits = do1["logits"].numpy()

        do2 = await fn_dec(
            {
                "decoder_input_ids": NDArray(next_tok.numpy()),
                "position_ids": NDArray(pos_ids2.numpy()),
                "cross_k": NDArray(c_ck_v),
                "cross_v": NDArray(c_cv_v),
            },
            state=state,
        )
        c_logits2 = do2["logits"].numpy()

    psnrs = {
        "cross_k": _psnr(ref_ck.float().numpy(), c_ck),
        "cross_v": _psnr(ref_cv.float().numpy(), c_cv),
        "timestamp_hidden": _psnr(ref_ts.float().numpy(), c_ts),
        "boundary_hidden": _psnr(ref_wb.float().numpy(), c_wb),
        "ctc_logits": _psnr(ref_wt.numpy(), c_wt),
        "word_boundary_logits": _psnr(ref_wbl.numpy(), c_wbl),
        "decoder_prefill_logits": _psnr(ref_logits.float().numpy(), c_logits),
        "decoder_step2_logits": _psnr(ref_logits2.float().numpy(), c_logits2),
    }
    mask_exact = bool(np.array_equal(ref_em.numpy(), c_em))

    print("\n[Tensor Parity: Core AI vs Uncompressed PyTorch FP16]")
    for k, v in psnrs.items():
        status = "OK" if v >= min_psnr else "LOW"
        print(f"  {k:24s}: {v:6.2f} dB  [{status}]")
    print(f"  {'encoder_attention_mask':24s}: {'EXACT' if mask_exact else 'MISMATCH'}")

    assert mask_exact, "encoder_attention_mask mismatch!"
    for k, v in psnrs.items():
        assert v >= min_psnr, f"PSNR below {min_psnr} dB for {k}: {v:.2f} dB"

    # --- 2. End-to-end multilingual transcription & word timestamps ---
    with open(source_dir / "tests" / "samples.json") as f:
        samples_data = json.load(f)

    # Pick first clip for each requested language
    selected = []
    seen = set()
    for s in samples_data["samples"]:
        lang = s["language"]
        if lang in languages and lang not in seen:
            selected.append(s)
            seen.add(lang)

    print("\n[End-to-End Core AI Transcription & Timestamps vs Reference]")
    exact_matches = 0
    total_tests = 0
    total_audio_s = 0.0
    total_infer_s = 0.0
    total_enc_s = 0.0
    total_dec_s = 0.0
    max_ts_diff_ms = 0.0

    async with CoreAICohereTranscribe(bundle_dir) as runner:
        # Warm up each unique audio duration shape so timing reflects steady-state GPU speed
        warmed_durs = set()
        for sample in selected:
            dur_key = round(float(sample["duration_s"]), 2)
            if dur_key not in warmed_durs:
                _ = await runner.transcribe(
                    source_dir / "tests" / sample["audio"],
                    language=sample["language"],
                    transcript_mode="verbatim",
                    return_timestamps=True,
                )
                warmed_durs.add(dur_key)

        for sample in selected:
            audio_path = source_dir / "tests" / sample["audio"]
            lang = sample["language"]
            dur = float(sample["duration_s"])
            for mode in ("verbatim", "clean"):
                expected = sample["outputs"][mode]
                res = await runner.transcribe(
                    audio_path,
                    language=lang,
                    transcript_mode=mode,
                    return_timestamps=(mode == "verbatim"),
                )
                matched = res.text == expected["transcript"]
                exact_matches += int(matched)
                total_tests += 1
                total_audio_s += dur
                infer_s = res.encode_time_s + res.decode_time_s
                total_infer_s += infer_s
                total_enc_s += res.encode_time_s
                total_dec_s += res.decode_time_s

                ts_info = ""
                if mode == "verbatim" and res.chunks is not None:
                    exp_words = expected["words"]
                    n_cmp = min(len(res.chunks), len(exp_words))
                    if n_cmp > 0:
                        diffs = [
                            max(
                                abs(res.chunks[i]["timestamp"][0] - exp_words[i][1]),
                                abs(res.chunks[i]["timestamp"][1] - exp_words[i][2]),
                            )
                            for i in range(n_cmp)
                        ]
                        clip_max_ms = max(diffs) * 1000.0
                        max_ts_diff_ms = max(max_ts_diff_ms, clip_max_ms)
                        ts_info = (
                            f" | words={len(res.chunks)}/{len(exp_words)} "
                            f"max_ts_diff={clip_max_ms:.0f}ms"
                        )

                tag = "MATCH" if matched else "DIFF "
                print(
                    f"  [{tag}] {lang}/{mode:8s} ({dur:5.2f}s -> {infer_s*1000:5.1f}ms, "
                    f"enc={res.encode_time_s*1000:4.1f}ms, dec={res.decode_time_s*1000:5.1f}ms"
                    f"{ts_info})"
                )
                if not matched:
                    print(f"      expected: {expected['transcript']}")
                    print(f"      got:      {res.text}")

    rtfx = total_audio_s / total_infer_s if total_infer_s > 0 else 0.0
    print(
        f"\nSummary ({bundle_dir.name}): {exact_matches}/{total_tests} exact transcript matches, "
        f"max_ts_diff={max_ts_diff_ms:.0f}ms, steady-state speed = {rtfx:.1f}x real-time "
        f"(avg enc={total_enc_s/total_tests*1000:.1f}ms, dec={total_dec_s/total_tests*1000:.1f}ms)"
    )
    return {
        "bundle": bundle_dir.name,
        "model": spec["name"],
        "compression": compression,
        "total_size_mb": meta.get("total_size_mb", 0.0),
        "asset_sizes_mb": meta.get("asset_sizes_mb", {}),
        "psnrs": psnrs,
        "exact_matches": exact_matches,
        "total_tests": total_tests,
        "max_ts_diff_ms": max_ts_diff_ms,
        "avg_enc_ms": total_enc_s / total_tests * 1000.0,
        "avg_dec_ms": total_dec_s / total_tests * 1000.0,
        "rtfx": rtfx,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Core AI Cohere Transcribe 2.0 bundles.")
    parser.add_argument("--models", choices=["all", "2.0", "nano"], default="all")
    parser.add_argument("--compression", type=str, default="none", help="Compression suffix to verify (default: none).")
    parser.add_argument("--bundle", type=Path, default=None, help="Explicit bundle path (requires --models nano or 2.0).")
    parser.add_argument("--exports-dir", type=Path, default=REPO_ROOT / "exports")
    args = parser.parse_args()

    keys = ["nano", "2.0"] if args.models == "all" else [args.models]

    async def _run():
        for key in keys:
            if args.bundle is not None:
                bdir = args.bundle
            else:
                base = MODEL_SPECS[key]["name"]
                bdir = args.exports_dir / (base if args.compression == "none" else f"{base}-{args.compression}")
            await verify_bundle(key, bdir)

    asyncio.run(_run())


if __name__ == "__main__":
    main()
