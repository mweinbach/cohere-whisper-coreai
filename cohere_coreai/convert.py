"""Convert and compress Cohere Transcribe 2.0 models to Apple Core AI (.aimodel) bundles.

Supports fused op authoring (fused QKV, fused SwiGLU, BN-folded depthwise conv, pointwise
Conv1d -> Linear, single-GEMM cross-KV, externalized RMSNorm & RoPE composite ops, native
GQA SDPA) and ``coreai-opt`` LUT palettization / linear weight quantization.

Usage:
    .venv/bin/python -m cohere_coreai.convert --models all --compression lut_mixed --overwrite
    .venv/bin/python -m cohere_coreai.convert --models nano --compression lut4 --overwrite
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
from coreai.runtime import AIModelAssetMetadata
from coreai_torch import TorchConverter, get_decomp_table
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from .wrappers import (
    COREAI_EXTERNALIZE_SPECS,
    DECODER_EXTERNALIZE_SPECS,
    DEFAULT_MAX_DECODER_LENGTH,
    DEFAULT_MAX_ENCODER_FRAMES,
    CohereAsrV2AlignmentWrapper,
    CohereAsrV2DecoderWrapper,
    CohereAsrV2EncoderWrapper,
    custom_lower_slice_update,
    encoder_output_length,
    remove_cache_functionalization,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

MODEL_SPECS = {
    "2.0": {
        "name": "cohere-transcribe-2.0",
        "hf_repo": "CohereLabs/cohere-transcribe-2.0",
        "local_dir": REPO_ROOT / "models" / "cohere-transcribe-2.0",
        "params": "2B",
    },
    "nano": {
        "name": "cohere-transcribe-2.0-nano",
        "hf_repo": "CohereLabs/cohere-transcribe-2.0-nano",
        "local_dir": REPO_ROOT / "models" / "cohere-transcribe-2.0-nano",
        "params": "450M",
    },
}

COMPRESSION_PRESETS = (
    "none",
    "lut8",
    "lut6",
    "lut4_gs16",
    "lut4_gs32",
    "lut_mixed",
    "q8",
    "q4_blk32",
)

PROCESSOR_FILES = (
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def _dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def _build_metadata(
    model_name: str,
    hf_repo: str,
    component: str,
    dtype_str: str,
    compression: str,
    description_suffix: str,
) -> AIModelAssetMetadata:
    metadata = AIModelAssetMetadata()
    metadata.author = "Cohere and Cohere Labs"
    metadata.license = "Apache-2.0"
    metadata.model_description = (
        f"{model_name} ({component} subgraph, compression={compression}). Conformer encoder-decoder "
        f"multilingual ASR model with word-level timestamps and forced alignment. {description_suffix} "
        f"Source: https://huggingface.co/{hf_repo}"
    )
    metadata.creation_date = int(time.time())
    metadata.set_custom("source_repo", hf_repo)
    metadata.set_custom("component", component)
    metadata.set_custom("dtype", dtype_str)
    metadata.set_custom("compression", compression)
    return metadata


def _pal_weight_spec(n_bits: int, *, granularity_type: str = "per_grouped_channel", axis: int = 0, group_size: int = 16) -> dict:
    if granularity_type == "per_tensor":
        granularity = {"type": "per_tensor"}
    else:
        granularity = {"type": granularity_type, "axis": axis, "group_size": group_size}
    return {"op_state_spec": {"weight": {"n_bits": n_bits, "granularity": granularity}}}


def _compress_module(
    module: nn.Module,
    example_args: tuple[torch.Tensor, ...],
    compression: str,
    component: str,
    num_encoder_layers: int = 0,
    encoder_hidden_size: int = 1280,
    num_workers: int = 16,
) -> nn.Module:
    """Apply ``coreai-opt`` LUT palettization or weight quantization for Core AI export."""
    if compression == "none":
        return module

    from coreai_opt.base_model_compressor import ExportBackend
    from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig
    from coreai_opt.palettization.kmeans import KMeansPalettizer
    from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig

    # Alignment subgraph: only compress the large CTC linear head (19.5M / 11.5M fp32 params)
    # while keeping the tiny word-boundary CNN (~1.7M params) untouched in fp32 for 0 ms timing.
    if component == "alignment":
        if compression.startswith("lut"):
            # vocab_size=14965 is not divisible by 16/32 on axis=0, so group along input axis=1
            # (768 or 1280, both divisible by 64). Grouped 6-bit LUT preserves 0 ms CTC alignment
            # far better than 8-bit per_tensor while shrinking the fp32 head ~5x.
            if compression == "lut8":
                pal_dict = {
                    "kmeans_palettization_config": {
                        "global_config": _pal_weight_spec(8, granularity_type="per_tensor"),
                        "module_type_configs": {
                            "torch.nn.modules.conv.Conv1d": None,
                        },
                        "module_name_configs": {
                            r"^projector\..*": None,
                            r"^word_boundary_head\..*": None,
                        },
                    }
                }
            else:
                n_bits = 6 if compression in ("lut6", "lut_mixed") else 4
                gs = 32 if compression == "lut4_gs32" else 16
                pal_dict = {
                    "kmeans_palettization_config": {
                        "global_config": _pal_weight_spec(n_bits, axis=1, group_size=gs),
                        "module_type_configs": {
                            "torch.nn.modules.conv.Conv1d": None,
                        },
                        "module_name_configs": {
                            r"^projector\..*": None,
                            r"^word_boundary_head\..*": None,
                        },
                    }
                }
            cfg = KMeansPalettizerConfig.from_dict(pal_dict)
            pal = KMeansPalettizer(module, cfg)
            prepared = pal.prepare(example_inputs=example_args, num_workers=min(num_workers, 4))
            return pal.finalize(prepared, backend=ExportBackend.CoreAI)

        # Linear quantization for alignment CTC head: 8-bit per-channel keeps timing exact
        qcfg = QuantizerConfig.presets.w8(execution_mode=ExecutionMode.EAGER)
        qcfg.set_module_type(nn.Conv1d, None)
        qcfg.set_module_name(r"^projector\..*", None)
        qcfg.set_module_name(r"^word_boundary_head\..*", None)
        qtz = Quantizer(module, qcfg)
        prepared = qtz.prepare(example_inputs=example_args)
        return qtz.finalize(prepared, backend=ExportBackend.CoreAI)

    # Encoder & Decoder subgraphs
    skip_types_pal = {
        "torch.nn.modules.conv.Conv1d": None,
        "torch.nn.modules.conv.Conv2d": None,
        "torch.nn.modules.sparse.Embedding": None,
    }
    # Leave tied LM head (proj_out) uncompressed so it stays tied with embed_tokens (33.6 MB)
    skip_names: dict[str, object] = {}
    if component == "decoder":
        skip_names[r"^proj_out$"] = None

    if compression.startswith("lut"):
        if compression == "lut8":
            pal_dict = {
                "kmeans_palettization_config": {
                    "global_config": _pal_weight_spec(8, granularity_type="per_tensor"),
                    "module_type_configs": skip_types_pal,
                    "module_name_configs": skip_names,
                }
            }
        elif compression == "lut6":
            pal_dict = {
                "kmeans_palettization_config": {
                    "global_config": _pal_weight_spec(6, axis=0, group_size=8),
                    "module_type_configs": skip_types_pal,
                    "module_name_configs": skip_names,
                }
            }
        elif compression == "lut4_gs16":
            pal_dict = {
                "kmeans_palettization_config": {
                    "global_config": _pal_weight_spec(4, axis=0, group_size=16),
                    "module_type_configs": skip_types_pal,
                    "module_name_configs": skip_names,
                }
            }
        elif compression == "lut4_gs32":
            pal_dict = {
                "kmeans_palettization_config": {
                    "global_config": _pal_weight_spec(4, axis=0, group_size=32),
                    "module_type_configs": skip_types_pal,
                    "module_name_configs": skip_names,
                }
            }
        elif compression == "lut_mixed":
            # Mixed-bit LUT recipe tuned for Apple Silicon Core AI:
            # - Keep >=5k weights per k-means LUT group (avoids under-populated clusters on
            #   narrower Nano layers while unlocking finer per-4/8-channel codebooks on 2B).
            # - Encoder bulk: 4-bit grouped-channel LUT
            # - Encoder boundary (subsampler.linear, first & last Conformer blocks,
            #   multi_modal_projector, cross_kv_proj) + Decoder: 6-bit grouped-channel LUT
            # - Alignment CTC head: 6-bit grouped-channel LUT (axis=1, group_size=16)
            gs_4bit = 4 if encoder_hidden_size >= 1024 else 16
            gs_6bit = 8 if encoder_hidden_size >= 1024 else 16
            if component == "encoder":
                last_idx = max(0, num_encoder_layers - 1)
                mod_name_cfgs = {
                    r"^subsampler\.linear$": _pal_weight_spec(6, axis=0, group_size=gs_6bit),
                    rf"^layers\.(0|{last_idx})\..*": _pal_weight_spec(6, axis=0, group_size=gs_6bit),
                    r"^multi_modal_projector\.linear$": _pal_weight_spec(6, axis=0, group_size=gs_6bit),
                    r"^cross_kv_proj$": _pal_weight_spec(6, axis=0, group_size=gs_6bit),
                }
                pal_dict = {
                    "kmeans_palettization_config": {
                        "global_config": _pal_weight_spec(4, axis=0, group_size=gs_4bit),
                        "module_type_configs": skip_types_pal,
                        "module_name_configs": mod_name_cfgs,
                    }
                }
            else:
                pal_dict = {
                    "kmeans_palettization_config": {
                        "global_config": _pal_weight_spec(6, axis=0, group_size=gs_6bit),
                        "module_type_configs": skip_types_pal,
                        "module_name_configs": skip_names,
                    }
                }
        else:
            raise ValueError(f"Unknown LUT compression preset: {compression}")

        cfg = KMeansPalettizerConfig.from_dict(pal_dict)
        pal = KMeansPalettizer(module, cfg)
        workers = min(num_workers, os.cpu_count() or 8)
        prepared = pal.prepare(example_inputs=example_args, num_workers=workers)
        return pal.finalize(prepared, backend=ExportBackend.CoreAI)

    # Linear weight quantization presets (q8, q4_blk32)
    if compression == "q8":
        qcfg = QuantizerConfig.presets.w8(execution_mode=ExecutionMode.EAGER)
    elif compression == "q4_blk32":
        qcfg = QuantizerConfig.presets.w4_per_block(block_size=32, execution_mode=ExecutionMode.EAGER)
    else:
        raise ValueError(f"Unknown compression preset: {compression}")

    qcfg.set_module_type(nn.Conv1d, None)
    qcfg.set_module_type(nn.Conv2d, None)
    qcfg.set_module_type(nn.Embedding, None)
    if component == "decoder":
        qcfg.set_module_name(r"^proj_out$", None)

    qtz = Quantizer(module, qcfg)
    prepared = qtz.prepare(example_inputs=example_args)
    return qtz.finalize(prepared, backend=ExportBackend.CoreAI)


def _export_and_save(
    module: torch.nn.Module,
    example_args: tuple[torch.Tensor, ...],
    dynamic_shapes: tuple[dict | None, ...],
    input_names: list[str],
    output_names: list[str],
    dest_path: Path,
    metadata: AIModelAssetMetadata,
    include_debug_info: bool,
    externalize_specs: list | None = None,
    state_names: list[str] | None = None,
    defunctionalize_cache: bool = False,
) -> float:
    t0 = time.time()
    module.eval()
    decomp_table = get_decomp_table()
    mode = TorchConverter.Mode.DEBUG if include_debug_info else TorchConverter.Mode.RELEASE

    def _export_fn(mod: nn.Module) -> torch.export.ExportedProgram:
        with torch.no_grad():
            ep = torch.export.export(mod, args=example_args, dynamic_shapes=dynamic_shapes)
            ep = ep.run_decompositions(decomp_table)
            if defunctionalize_cache:
                remove_cache_functionalization(ep)
            return ep

    converter = TorchConverter(mode=mode)
    if defunctionalize_cache:
        converter.register_torch_lowering("cohere_coreai::immutable_slice_update.default")(
            custom_lower_slice_update
        )
    if externalize_specs:
        converter.add_pytorch_module(
            module,
            export_fn=_export_fn,
            externalize_modules=externalize_specs,
            input_names=input_names,
            output_names=output_names,
            state_names=state_names,
        )
    else:
        converter.add_exported_program(
            _export_fn(module),
            input_names=input_names,
            output_names=output_names,
            state_names=state_names,
        )

    program = converter.to_coreai()
    if dest_path.exists():
        shutil.rmtree(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    program.save_asset(dest_path, metadata)
    elapsed = time.time() - t0
    size_mb = _dir_size_mb(dest_path)
    print(f"[INFO] Saved {dest_path.name} ({size_mb:.1f} MB) in {elapsed:.1f}s -> {dest_path}")
    return size_mb


def _copy_processor_assets(source_dir: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fname in PROCESSOR_FILES:
        src = source_dir / fname
        if src.exists():
            shutil.copy2(src, dest_dir / fname)
    align_tok_src = source_dir / "alignment_tokenizer"
    if align_tok_src.is_dir():
        shutil.copytree(align_tok_src, dest_dir / "alignment_tokenizer", dirs_exist_ok=True)


def _write_bundle_metadata(
    bundle_dir: Path,
    spec: dict,
    config,
    dtype_str: str,
    compression: str,
    max_encoder_frames: int,
    max_decoder_length: int,
    sizes_mb: dict[str, float],
) -> None:
    enc_cfg = config.encoder_config
    dec_cfg = config.decoder_config
    aln_cfg = config.alignment_head_config
    dec_head_dim = getattr(dec_cfg, "head_dim", dec_cfg.hidden_size // dec_cfg.num_attention_heads)

    metadata = {
        "metadata_version": "0.3",
        "kind": "speech_recognizer",
        "name": bundle_dir.name,
        "decoder_format": "stateful_kv_sdpa",
        "source": {
            "hf_model_id": spec["hf_repo"],
            "parameters": spec["params"],
            "license": "Apache-2.0",
        },
        "dtype": dtype_str,
        "alignment_dtype": "float32",
        "compression": compression,
        "optimizations": [
            "fused_qkv_proj",
            "fused_swiglu_gate_up_proj",
            "folded_batchnorm1d_into_depthwise_conv1d",
            "pointwise_conv1d_to_linear",
            "single_gemm_cross_kv_proj",
            "externalized_coreai_rms_norm",
            "externalized_coreai_rope",
            "externalized_coreai_sdpa",
            "stateful_inplace_kv_cache",
            "last_token_lm_head",
        ],
        "assets": {
            "encoder": "encoder.aimodel",
            "decoder": "decoder.aimodel",
            "alignment": "alignment.aimodel",
        },
        "asset_sizes_mb": {k: round(v, 2) for k, v in sizes_mb.items()},
        "total_size_mb": round(sum(sizes_mb.values()), 2),
        "processor_dir": "processor",
        "config": {
            "architecture": "cohere_asr_v2",
            "vocab_size": config.vocab_size,
            "bos_token_id": config.bos_token_id,
            "eos_token_id": config.eos_token_id,
            "pad_token_id": config.pad_token_id,
            "decoder_start_token_id": config.decoder_start_token_id,
            "max_decoder_length": max_decoder_length,
            "max_encoder_frames": max_encoder_frames,
            "mel_frames_multiple": enc_cfg.subsampling_factor,
            "min_mel_frames": 2 * enc_cfg.subsampling_factor,
            "encoder": {
                "num_mel_bins": enc_cfg.num_mel_bins,
                "hidden_size": enc_cfg.hidden_size,
                "num_hidden_layers": enc_cfg.num_hidden_layers,
                "num_attention_heads": enc_cfg.num_attention_heads,
                "subsampling_factor": enc_cfg.subsampling_factor,
            },
            "decoder": {
                "hidden_size": dec_cfg.hidden_size,
                "num_hidden_layers": dec_cfg.num_hidden_layers,
                "num_attention_heads": dec_cfg.num_attention_heads,
                "num_key_value_heads": dec_cfg.num_key_value_heads,
                "head_dim": dec_head_dim,
            },
            "alignment_head": {
                "word_timestamp_layer": aln_cfg.word_timestamp_layer,
                "word_boundary_layer": aln_cfg.word_boundary_layer,
                "vocab_size": aln_cfg.vocab_size,
                "hidden_size": aln_cfg.hidden_size,
            },
        },
        "io": {
            "encoder": {
                "inputs": {
                    "input_features": {"shape": [1, "T_mel", enc_cfg.num_mel_bins], "dtype": dtype_str},
                    "attention_mask": {"shape": [1, "T_mel"], "dtype": "int32"},
                },
                "outputs": {
                    "cross_k": {
                        "shape": [dec_cfg.num_hidden_layers, 1, dec_cfg.num_attention_heads, "T_enc", dec_head_dim],
                        "dtype": dtype_str,
                    },
                    "cross_v": {
                        "shape": [dec_cfg.num_hidden_layers, 1, dec_cfg.num_attention_heads, "T_enc", dec_head_dim],
                        "dtype": dtype_str,
                    },
                    "encoder_attention_mask": {"shape": [1, "T_enc"], "dtype": "int32"},
                    "timestamp_hidden_states": {"shape": [1, "T_enc", enc_cfg.hidden_size], "dtype": dtype_str},
                    "boundary_hidden_states": {"shape": [1, "T_enc", enc_cfg.hidden_size], "dtype": dtype_str},
                },
            },
            "decoder": {
                "inputs": {
                    "decoder_input_ids": {"shape": [1, "S_q"], "dtype": "int32"},
                    "position_ids": {"shape": [1, "seq_len"], "dtype": "int32"},
                    "cross_k": {
                        "shape": [dec_cfg.num_hidden_layers, 1, dec_cfg.num_attention_heads, "T_enc", dec_head_dim],
                        "dtype": dtype_str,
                    },
                    "cross_v": {
                        "shape": [dec_cfg.num_hidden_layers, 1, dec_cfg.num_attention_heads, "T_enc", dec_head_dim],
                        "dtype": dtype_str,
                    },
                },
                "states": {
                    "key_cache": {
                        "shape": [
                            dec_cfg.num_hidden_layers,
                            1,
                            dec_cfg.num_key_value_heads,
                            max_decoder_length,
                            dec_head_dim,
                        ],
                        "dtype": dtype_str,
                    },
                    "value_cache": {
                        "shape": [
                            dec_cfg.num_hidden_layers,
                            1,
                            dec_cfg.num_key_value_heads,
                            max_decoder_length,
                            dec_head_dim,
                        ],
                        "dtype": dtype_str,
                    },
                },
                "outputs": {
                    "logits": {"shape": [1, 1, config.vocab_size], "dtype": dtype_str},
                },
            },
            "alignment": {
                "inputs": {
                    "timestamp_hidden_states": {"shape": [1, "T_enc", enc_cfg.hidden_size], "dtype": dtype_str},
                    "boundary_hidden_states": {"shape": [1, "T_enc", enc_cfg.hidden_size], "dtype": dtype_str},
                    "input_features": {"shape": [1, "T_mel", enc_cfg.num_mel_bins], "dtype": dtype_str},
                    "attention_mask": {"shape": [1, "T_mel"], "dtype": "int32"},
                },
                "outputs": {
                    "word_timestamp_logits": {"shape": [1, "T_enc", aln_cfg.vocab_size], "dtype": "float32"},
                    "word_boundary_logits": {"shape": [1, "T_mel", 2], "dtype": "float32"},
                },
            },
        },
    }
    meta_path = bundle_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[INFO] Wrote bundle metadata -> {meta_path}")


def convert_model(
    model_key: str,
    output_dir: Path,
    dtype_str: str = "float16",
    compression: str = "none",
    bundle_name: str | None = None,
    overwrite: bool = False,
    decoder_only: bool = False,
    include_debug_info: bool = False,
    num_workers: int = 16,
    max_encoder_frames: int = DEFAULT_MAX_ENCODER_FRAMES,
    max_decoder_length: int = DEFAULT_MAX_DECODER_LENGTH,
) -> Path:
    spec = MODEL_SPECS[model_key]
    source_dir: Path = spec["local_dir"]
    if not source_dir.exists():
        raise FileNotFoundError(f"Local model directory not found: {source_dir}")

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_str]

    resolved_name = bundle_name or (spec["name"] if compression == "none" else f"{spec['name']}-{compression}")
    bundle_dir = output_dir / resolved_name
    if decoder_only:
        if not (bundle_dir / "encoder.aimodel").exists() or not (bundle_dir / "alignment.aimodel").exists():
            raise FileNotFoundError(
                f"--decoder-only requires existing encoder.aimodel & alignment.aimodel in {bundle_dir}"
            )
    else:
        if bundle_dir.exists():
            if not overwrite:
                raise FileExistsError(f"{bundle_dir} already exists. Pass --overwrite to replace it.")
            shutil.rmtree(bundle_dir)
        bundle_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n============================================================")
    mode_tag = "decoder-only upgrade" if decoder_only else "full conversion"
    print(f"[INFO] Converting {spec['name']} ({spec['params']}, dtype={dtype_str}, compression={compression}, {mode_tag})")
    print(f"[INFO] Source: {source_dir}")
    print(f"[INFO] Bundle: {bundle_dir}")
    print(f"============================================================")

    t_total = time.time()
    hf_model = AutoModelForSpeechSeq2Seq.from_pretrained(str(source_dir), dtype=dtype).eval()
    cfg = hf_model.config
    enc_cfg = cfg.encoder_config
    dec_cfg = cfg.decoder_config
    dec_head_dim = getattr(dec_cfg, "head_dim", dec_cfg.hidden_size // dec_cfg.num_attention_heads)

    subsampling = enc_cfg.subsampling_factor
    trace_t_enc = 25
    trace_t_mel = trace_t_enc * subsampling  # 200
    assert encoder_output_length(trace_t_mel, subsampling) == trace_t_enc
    sizes_mb: dict[str, float] = {}

    # 1. Encoder (+ multimodal projector + single-GEMM cross-KV)
    if decoder_only:
        sizes_mb["encoder"] = _dir_size_mb(bundle_dir / "encoder.aimodel")
        print(f"[INFO] Reusing existing encoder.aimodel ({sizes_mb['encoder']:.1f} MB)")
    else:
        print("[INFO] Building & compressing encoder.aimodel ...")
        enc_wrapper = CohereAsrV2EncoderWrapper(hf_model, max_encoder_frames=max_encoder_frames).eval()
        ex_mel = torch.randn(1, trace_t_mel, enc_cfg.num_mel_bins, dtype=dtype)
        ex_mask = torch.ones(1, trace_t_mel, dtype=torch.int32)
        enc_wrapper = _compress_module(
            enc_wrapper,
            (ex_mel, ex_mask),
            compression=compression,
            component="encoder",
            num_encoder_layers=enc_cfg.num_hidden_layers,
            encoder_hidden_size=enc_cfg.hidden_size,
            num_workers=num_workers,
        )
        enc_frames_dim = torch.export.Dim("enc_frames", min=2, max=max_encoder_frames)
        mel_frames_dim = subsampling * enc_frames_dim
        sizes_mb["encoder"] = _export_and_save(
            module=enc_wrapper,
            example_args=(ex_mel, ex_mask),
            dynamic_shapes=({1: mel_frames_dim}, {1: mel_frames_dim}),
            input_names=["input_features", "attention_mask"],
            output_names=[
                "cross_k",
                "cross_v",
                "encoder_attention_mask",
                "timestamp_hidden_states",
                "boundary_hidden_states",
            ],
            dest_path=bundle_dir / "encoder.aimodel",
            metadata=_build_metadata(
                spec["name"],
                spec["hf_repo"],
                "encoder",
                dtype_str,
                compression,
                "Fused FastConformer encoder + multimodal projector + single-GEMM cross-attention K/V.",
            ),
            include_debug_info=include_debug_info,
            externalize_specs=COREAI_EXTERNALIZE_SPECS,
        )
        del enc_wrapper
        gc.collect()

    # 2. Decoder (stateful in-place KV cache + composite FlashAttention SDPA + last-token tied LM head)
    print("[INFO] Building & compressing stateful decoder.aimodel ...")
    dec_wrapper = CohereAsrV2DecoderWrapper(hf_model, max_cache_len=max_decoder_length).eval()
    ex_dec_ids = torch.zeros(1, 4, dtype=torch.int32)
    ex_pos_ids = torch.arange(10, dtype=torch.int32).unsqueeze(0)
    ex_cross_k = torch.zeros(
        dec_cfg.num_hidden_layers, 1, dec_cfg.num_attention_heads, trace_t_enc, dec_head_dim, dtype=dtype
    )
    ex_cross_v = torch.zeros(
        dec_cfg.num_hidden_layers, 1, dec_cfg.num_attention_heads, trace_t_enc, dec_head_dim, dtype=dtype
    )
    dec_args = (ex_dec_ids, ex_pos_ids, ex_cross_k, ex_cross_v)
    dec_wrapper = _compress_module(
        dec_wrapper,
        dec_args,
        compression=compression,
        component="decoder",
        encoder_hidden_size=enc_cfg.hidden_size,
        num_workers=num_workers,
    )
    with torch.no_grad():
        dec_wrapper.key_cache.zero_()
        dec_wrapper.value_cache.zero_()

    q_len_dim = torch.export.Dim("q_len", min=1, max=32)
    seq_len_dim = torch.export.Dim("seq_len", min=3, max=max_decoder_length)
    enc_dim = torch.export.Dim("enc_frames", min=2, max=max_encoder_frames)
    sizes_mb["decoder"] = _export_and_save(
        module=dec_wrapper,
        example_args=dec_args,
        dynamic_shapes=(
            {1: q_len_dim},
            {1: seq_len_dim},
            {3: enc_dim},
            {3: enc_dim},
        ),
        input_names=[
            "decoder_input_ids",
            "position_ids",
            "cross_k",
            "cross_v",
        ],
        output_names=["logits"],
        state_names=["key_cache", "value_cache"],
        defunctionalize_cache=True,
        dest_path=bundle_dir / "decoder.aimodel",
        metadata=_build_metadata(
            spec["name"],
            spec["hf_repo"],
            "decoder",
            dtype_str,
            compression,
            "Stateful in-place KV-cached GQA Transformer decoder + composite SDPA + last-token tied LM head.",
        ),
        include_debug_info=include_debug_info,
        externalize_specs=DECODER_EXTERNALIZE_SPECS,
    )
    del dec_wrapper
    gc.collect()

    # 3. Alignment Head (80 ms CTC + 10 ms word boundary heads in float32)
    if decoder_only:
        sizes_mb["alignment"] = _dir_size_mb(bundle_dir / "alignment.aimodel")
        print(f"[INFO] Reusing existing alignment.aimodel ({sizes_mb['alignment']:.1f} MB)")
    else:
        print("[INFO] Building & compressing alignment.aimodel ...")
        aln_wrapper = CohereAsrV2AlignmentWrapper(hf_model).eval()
        ex_ts_h = torch.zeros(1, trace_t_enc, enc_cfg.hidden_size, dtype=dtype)
        ex_wb_h = torch.zeros(1, trace_t_enc, enc_cfg.hidden_size, dtype=dtype)
        ex_mel_aln = torch.randn(1, trace_t_mel, enc_cfg.num_mel_bins, dtype=dtype)
        ex_mask_aln = torch.ones(1, trace_t_mel, dtype=torch.int32)
        aln_args = (ex_ts_h, ex_wb_h, ex_mel_aln, ex_mask_aln)
        aln_wrapper = _compress_module(
            aln_wrapper,
            aln_args,
            compression=compression,
            component="alignment",
            num_workers=num_workers,
        )

        aln_enc_dim_ts = torch.export.Dim("ts_enc_frames", min=2, max=max_encoder_frames)
        aln_enc_dim_wb = torch.export.Dim("wb_enc_frames", min=2, max=max_encoder_frames)
        aln_mel_dim = subsampling * aln_enc_dim_wb
        sizes_mb["alignment"] = _export_and_save(
            module=aln_wrapper,
            example_args=aln_args,
            dynamic_shapes=(
                {1: aln_enc_dim_ts},
                {1: aln_enc_dim_wb},
                {1: aln_mel_dim},
                {1: aln_mel_dim},
            ),
            input_names=[
                "timestamp_hidden_states",
                "boundary_hidden_states",
                "input_features",
                "attention_mask",
            ],
            output_names=["word_timestamp_logits", "word_boundary_logits"],
            dest_path=bundle_dir / "alignment.aimodel",
            metadata=_build_metadata(
                spec["name"],
                spec["hf_repo"],
                "alignment",
                "float32",
                compression,
                "Word-timestamp (80 ms CTC) and word-boundary (10 ms) forced-alignment heads.",
            ),
            include_debug_info=include_debug_info,
            externalize_specs=None,
        )
        del aln_wrapper

    if not decoder_only:
        _copy_processor_assets(source_dir, bundle_dir / "processor")
        _ = AutoProcessor.from_pretrained(str(bundle_dir / "processor"))

    _write_bundle_metadata(
        bundle_dir=bundle_dir,
        spec=spec,
        config=cfg,
        dtype_str=dtype_str,
        compression=compression,
        max_encoder_frames=max_encoder_frames,
        max_decoder_length=max_decoder_length,
        sizes_mb=sizes_mb,
    )

    total_mb = sum(sizes_mb.values())
    print(
        f"[INFO] Finished {bundle_dir.name} in {time.time() - t_total:.1f}s "
        f"(total .aimodel size: {total_mb:.1f} MB) -> {bundle_dir}"
    )

    del hf_model
    gc.collect()
    return bundle_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert and compress Cohere Transcribe 2.0 models to Apple Core AI (.aimodel) bundles."
    )
    parser.add_argument(
        "--models",
        choices=["all", "2.0", "nano"],
        default="all",
        help="Which model(s) to convert (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "exports",
        help="Output directory for Core AI bundles (default: ./exports).",
    )
    parser.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
        help="Compute dtype for encoder and decoder (default: float16).",
    )
    parser.add_argument(
        "--compression",
        choices=list(COMPRESSION_PRESETS),
        default="none",
        help="Weight compression preset via coreai-opt (default: none).",
    )
    parser.add_argument(
        "--bundle-name",
        type=str,
        default=None,
        help="Optional explicit bundle directory name (only valid when converting a single model).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=16,
        help="Worker processes for k-means LUT palettization (default: 16).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing bundles in output-dir.",
    )
    parser.add_argument(
        "--decoder-only",
        action="store_true",
        help="Upgrade only decoder.aimodel + metadata.json in an existing bundle.",
    )
    parser.add_argument(
        "--include-debug-info",
        action="store_true",
        help="Embed debug info in .aimodel assets (default: off / RELEASE mode).",
    )
    args = parser.parse_args()

    keys = ["nano", "2.0"] if args.models == "all" else [args.models]
    if args.bundle_name and len(keys) > 1:
        raise ValueError("--bundle-name can only be used with a single model (--models nano or 2.0).")
    for key in keys:
        convert_model(
            model_key=key,
            output_dir=args.output_dir,
            dtype_str=args.dtype,
            compression=args.compression,
            bundle_name=args.bundle_name,
            overwrite=args.overwrite,
            decoder_only=args.decoder_only,
            include_debug_info=args.include_debug_info,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
