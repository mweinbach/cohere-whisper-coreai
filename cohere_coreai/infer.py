"""Native Apple Core AI inference engine for Cohere Transcribe 2.0 bundles.

Usage:
    .venv/bin/python -m cohere_coreai.infer \
        --bundle exports/cohere-transcribe-2.0-nano \
        --audio models/cohere-transcribe-2.0-nano/tests/audio/en_us-1671__row_000110.wav \
        --language en \
        --timestamps
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions
from transformers import AutoProcessor
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits


@dataclass
class TranscriptionResult:
    text: str
    token_ids: list[list[int]]
    chunks: list[dict] | None = None
    unaligned_words: list[dict] | None = None
    alignment_error: str | None = None
    encode_time_s: float = 0.0
    decode_time_s: float = 0.0
    align_time_s: float = 0.0


def _numpy_dtype(dtype_str: str) -> np.dtype:
    if dtype_str == "float16":
        return np.float16
    if dtype_str == "float32":
        return np.float32
    if dtype_str == "bfloat16":
        import ml_dtypes

        return ml_dtypes.bfloat16
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def _specialization_options(compute_unit: str) -> SpecializationOptions | None:
    if compute_unit == "default" or not SpecializationOptions.is_supported():
        return None
    if compute_unit == "cpu":
        return SpecializationOptions.cpu_only()
    kind_map = {
        "gpu": ComputeUnitKind.gpu(),
        "neural_engine": ComputeUnitKind.neural_engine(),
    }
    return SpecializationOptions.from_preferred_compute_unit_kind(kind_map[compute_unit])


def _pad_mel_inputs(
    mel_np: np.ndarray, mask_np: np.ndarray, multiple: int = 8, min_frames: int = 16
) -> tuple[np.ndarray, np.ndarray, int]:
    """Right-pad (1, T_mel, C) and (1, T_mel) to a multiple of ``multiple`` (at least ``min_frames``)."""
    orig_t = int(mel_np.shape[1])
    target_t = max(min_frames, ((orig_t + multiple - 1) // multiple) * multiple)
    pad = target_t - orig_t
    if pad == 0:
        return mel_np, mask_np, orig_t
    mel_pad = np.pad(mel_np, ((0, 0), (0, pad), (0, 0)), mode="constant", constant_values=0)
    mask_pad = np.pad(mask_np, ((0, 0), (0, pad)), mode="constant", constant_values=0)
    return mel_pad, mask_pad, orig_t


class CoreAICohereTranscribe:
    """Async context-managed runner for an exported Cohere Transcribe 2.0 Core AI bundle."""

    def __init__(self, bundle_dir: str | Path, compute_unit: str = "gpu") -> None:
        self.bundle_dir = Path(bundle_dir)
        self.compute_unit = compute_unit
        with open(self.bundle_dir / "metadata.json") as f:
            self.metadata = json.load(f)
        self.processor = AutoProcessor.from_pretrained(str(self.bundle_dir / self.metadata["processor_dir"]))
        self.dtype_str: str = self.metadata["dtype"]
        self.np_dtype = _numpy_dtype(self.dtype_str)

        cfg = self.metadata["config"]
        self.eos_token_id: int = cfg["eos_token_id"]
        self.max_decoder_length: int = cfg["max_decoder_length"]
        self.mel_frames_multiple: int = cfg.get("mel_frames_multiple", 8)
        self.min_mel_frames: int = cfg.get("min_mel_frames", 16)
        self.num_dec_layers: int = cfg["decoder"]["num_hidden_layers"]
        self.num_kv_heads: int = cfg["decoder"]["num_key_value_heads"]
        self.head_dim: int = cfg["decoder"]["head_dim"]
        self.is_stateful_decoder: bool = self.metadata.get("decoder_format") == "stateful_kv_sdpa"

        self._enc_ctx = None
        self._dec_ctx = None
        self._aln_ctx = None
        self._fn_enc = None
        self._fn_dec = None
        self._fn_aln = None

    async def __aenter__(self) -> CoreAICohereTranscribe:
        opts = _specialization_options(self.compute_unit)
        assets = self.metadata["assets"]

        def _exec_ctx(rel_path: str):
            asset = AIModelAsset.load(self.bundle_dir / rel_path)
            return asset.executable(opts) if opts is not None else asset.executable()

        self._enc_ctx = _exec_ctx(assets["encoder"])
        self._dec_ctx = _exec_ctx(assets["decoder"])
        self._aln_ctx = _exec_ctx(assets["alignment"])

        enc_model = await self._enc_ctx.__aenter__()
        dec_model = await self._dec_ctx.__aenter__()
        aln_model = await self._aln_ctx.__aenter__()

        self._fn_enc = enc_model.load_function("main")
        self._fn_dec = dec_model.load_function("main")
        self._fn_aln = aln_model.load_function("main")
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        for ctx in (self._aln_ctx, self._dec_ctx, self._enc_ctx):
            if ctx is not None:
                await ctx.__aexit__(exc_type, exc, tb)

    async def transcribe(
        self,
        audio: str | Path | np.ndarray,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        return_timestamps: bool = False,
        max_new_tokens: int | None = None,
    ) -> TranscriptionResult:
        if isinstance(audio, Path):
            audio = str(audio)

        inputs = self.processor.apply_transcription_request(
            audio, language=language, transcript_mode=transcript_mode
        )
        input_features_all = inputs["input_features"]  # (num_chunks, T_mel, 128)
        attention_mask_all = inputs["attention_mask"]  # (num_chunks, T_mel)
        prompt_ids_all = inputs["decoder_input_ids"]  # (num_chunks, S_prompt)
        audio_chunk_index = inputs["audio_chunk_index"]

        num_chunks = input_features_all.shape[0]
        sequences: list[list[int]] = []
        wt_logits_rows: list[torch.Tensor] = []
        wb_logits_rows: list[torch.Tensor] = []

        encode_time_s = 0.0
        decode_time_s = 0.0
        align_time_s = 0.0

        for row in range(num_chunks):
            mel_np = input_features_all[row : row + 1].detach().cpu().numpy().astype(self.np_dtype)
            mask_np = attention_mask_all[row : row + 1].detach().cpu().numpy().astype(np.int32)
            mel_pad, mask_pad, orig_t = _pad_mel_inputs(
                mel_np, mask_np, multiple=self.mel_frames_multiple, min_frames=self.min_mel_frames
            )
            prompt_np = prompt_ids_all[row : row + 1].detach().cpu().numpy().astype(np.int32)

            # 1. Encoder pass (once per audio chunk) — keep outputs as device NDArray handles!
            t0 = time.perf_counter()
            mel_nd = NDArray(mel_pad)
            mask_nd = NDArray(mask_pad)
            enc_out = await self._fn_enc(
                {
                    "input_features": mel_nd,
                    "attention_mask": mask_nd,
                }
            )
            cross_k_nd = enc_out["cross_k"]
            cross_v_nd = enc_out["cross_v"]
            enc_mask_nd = enc_out["encoder_attention_mask"]
            ts_hidden_nd = enc_out["timestamp_hidden_states"]
            wb_hidden_nd = enc_out["boundary_hidden_states"]
            encode_time_s += time.perf_counter() - t0

            # 2. Optional alignment heads (80 ms CTC + 10 ms word boundary)
            if return_timestamps:
                t0 = time.perf_counter()
                aln_out = await self._fn_aln(
                    {
                        "timestamp_hidden_states": ts_hidden_nd,
                        "boundary_hidden_states": wb_hidden_nd,
                        "input_features": mel_nd,
                        "attention_mask": mask_nd,
                    }
                )
                wt_logits_rows.append(torch.from_numpy(aln_out["word_timestamp_logits"].numpy().copy()))
                wb_logits_rows.append(
                    torch.from_numpy(aln_out["word_boundary_logits"].numpy()[:, :orig_t, :].copy())
                )
                align_time_s += time.perf_counter() - t0

            # 3. Autoregressive greedy decoding
            t0 = time.perf_counter()
            prompt_len = int(prompt_np.shape[1])
            max_total = (
                min(self.max_decoder_length, prompt_len + max_new_tokens)
                if max_new_tokens is not None
                else self.max_decoder_length
            )

            init_cache = np.zeros(
                (self.num_dec_layers, 1, self.num_kv_heads, self.max_decoder_length, self.head_dim),
                dtype=self.np_dtype,
            )

            if self.is_stateful_decoder:
                kc_nd = NDArray(init_cache)
                vc_nd = NDArray(init_cache.copy())
                state = {"key_cache": kc_nd, "value_cache": vc_nd}
                full_pos = np.arange(self.max_decoder_length, dtype=np.int32)[None, :]

                dec_out = await self._fn_dec(
                    {
                        "decoder_input_ids": NDArray(prompt_np),
                        "position_ids": NDArray(full_pos[:, :prompt_len].copy()),
                        "cross_k": cross_k_nd,
                        "cross_v": cross_v_nd,
                    },
                    state=state,
                )
                logits = dec_out["logits"].numpy()
                generated = prompt_np[0].tolist()
                next_token = int(np.argmax(logits[0, -1, :]))
                generated.append(next_token)

                tok_buf = np.empty((1, 1), dtype=np.int32)
                while next_token != self.eos_token_id and len(generated) < max_total:
                    tok_buf[0, 0] = next_token
                    dec_out = await self._fn_dec(
                        {
                            "decoder_input_ids": NDArray(tok_buf),
                            "position_ids": NDArray(full_pos[:, : len(generated)].copy()),
                            "cross_k": cross_k_nd,
                            "cross_v": cross_v_nd,
                        },
                        state=state,
                    )
                    logits = dec_out["logits"].numpy()
                    next_token = int(np.argmax(logits[0, 0, :]))
                    generated.append(next_token)
            else:
                past_k_nd = NDArray(init_cache)
                past_v_nd = NDArray(init_cache.copy())

                # Prefill mask: lower triangular over [0..prompt_len-1], -inf elsewhere
                prefill_mask = np.full((1, 1, prompt_len, self.max_decoder_length), -np.inf, dtype=self.np_dtype)
                for i in range(prompt_len):
                    prefill_mask[0, 0, i, : i + 1] = 0.0
                pos_ids = np.arange(prompt_len, dtype=np.int32)[None, :]

                dec_out = await self._fn_dec(
                    {
                        "decoder_input_ids": NDArray(prompt_np),
                        "position_ids": NDArray(pos_ids),
                        "self_attn_mask": NDArray(prefill_mask),
                        "past_k": past_k_nd,
                        "past_v": past_v_nd,
                        "cross_k": cross_k_nd,
                        "cross_v": cross_v_nd,
                        "encoder_attention_mask": enc_mask_nd,
                    }
                )
                logits = dec_out["logits"].numpy()
                past_k_nd = dec_out["present_k"]
                past_v_nd = dec_out["present_v"]

                generated = prompt_np[0].tolist()
                next_token = int(np.argmax(logits[0, -1, :]))
                generated.append(next_token)

                step_mask = np.full((1, 1, 1, self.max_decoder_length), -np.inf, dtype=self.np_dtype)
                step_mask[0, 0, 0, :prompt_len] = 0.0
                tok_buf = np.empty((1, 1), dtype=np.int32)
                pos_buf = np.empty((1, 1), dtype=np.int32)
                cur_pos = prompt_len

                while next_token != self.eos_token_id and len(generated) < max_total:
                    step_mask[0, 0, 0, cur_pos] = 0.0
                    tok_buf[0, 0] = next_token
                    pos_buf[0, 0] = cur_pos
                    dec_out = await self._fn_dec(
                        {
                            "decoder_input_ids": NDArray(tok_buf),
                            "position_ids": NDArray(pos_buf),
                            "self_attn_mask": NDArray(step_mask),
                            "past_k": past_k_nd,
                            "past_v": past_v_nd,
                            "cross_k": cross_k_nd,
                            "cross_v": cross_v_nd,
                            "encoder_attention_mask": enc_mask_nd,
                        }
                    )
                    logits = dec_out["logits"].numpy()
                    past_k_nd = dec_out["present_k"]
                    past_v_nd = dec_out["present_v"]
                    next_token = int(np.argmax(logits[0, 0, :]))
                    generated.append(next_token)
                    cur_pos += 1

            decode_time_s += time.perf_counter() - t0
            sequences.append(generated)

        # Decode text (joins multi-chunk audio automatically via audio_chunk_index)
        text = self.processor.decode(
            sequences, skip_special_tokens=True, audio_chunk_index=audio_chunk_index
        )[0]

        chunks = None
        unaligned_words = None
        alignment_error = None
        if return_timestamps:
            per_chunk_texts = self.processor.decode(sequences, skip_special_tokens=True)
            alignment_logits = CohereAsrV2AlignmentLogits(
                word_timestamp_logits=torch.cat(wt_logits_rows, dim=0),
                word_boundary_logits=torch.cat(wb_logits_rows, dim=0),
            )
            aligned = self.processor.align_word_timestamps(
                per_chunk_texts,
                alignment_logits,
                attention_mask_all,
                language=language,
                audio_chunk_index=audio_chunk_index,
            )[0]
            chunks = aligned["chunks"]
            unaligned_words = aligned["unaligned_words"]
            alignment_error = aligned["alignment_error"]

        return TranscriptionResult(
            text=text,
            token_ids=sequences,
            chunks=chunks,
            unaligned_words=unaligned_words,
            alignment_error=alignment_error,
            encode_time_s=encode_time_s,
            decode_time_s=decode_time_s,
            align_time_s=align_time_s,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio with a Core AI Cohere Transcribe 2.0 bundle.")
    parser.add_argument("--bundle", type=Path, required=True, help="Path to exported Core AI bundle directory.")
    parser.add_argument("--audio", type=str, required=True, help="Path to audio file (wav, mp3, flac, etc.).")
    parser.add_argument("--language", type=str, default=None, help="Language code (e.g. en, fr, ja) or omit for auto.")
    parser.add_argument(
        "--transcript-mode",
        choices=["verbatim", "clean"],
        default="verbatim",
        help="Transcript mode (default: verbatim).",
    )
    parser.add_argument("--timestamps", action="store_true", help="Also compute 10 ms word-level timestamps.")
    parser.add_argument(
        "--compute-unit",
        choices=["gpu", "default", "cpu", "neural_engine"],
        default="gpu",
        help="Preferred Core AI compute unit (default: gpu).",
    )
    args = parser.parse_args()

    async def _run():
        async with CoreAICohereTranscribe(args.bundle, compute_unit=args.compute_unit) as runner:
            res = await runner.transcribe(
                args.audio,
                language=args.language,
                transcript_mode=args.transcript_mode,
                return_timestamps=args.timestamps,
            )
            print(f"Transcript: {res.text}")
            print(
                f"Timing: encode={res.encode_time_s * 1000:.1f} ms, "
                f"decode={res.decode_time_s * 1000:.1f} ms"
                + (f", align={res.align_time_s * 1000:.1f} ms" if args.timestamps else "")
            )
            if res.chunks:
                print(f"Words ({len(res.chunks)}):")
                for w in res.chunks:
                    print(f"  [{w['timestamp'][0]:5.2f}s - {w['timestamp'][1]:5.2f}s] {w['text']}")

    asyncio.run(_run())


if __name__ == "__main__":
    main()
