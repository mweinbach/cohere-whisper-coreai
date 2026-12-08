"""Fused, export-friendly PyTorch wrappers for Apple Core AI Cohere Transcribe 2.0 models.

Applies Apple Silicon Core AI optimizations across all three weight-disjoint subgraphs:

- **Fused QKV projections** (``qkv_proj``) in every encoder and decoder self-attention block.
- **Fused SwiGLU Gate+Up projections** (``gate_up_proj``) in every encoder FFN1/FFN2 and decoder MLP.
- **BatchNorm1d folded into depthwise Conv1d** in every Conformer convolution module.
- **Pointwise Conv1d (k=1) converted to ``nn.Linear``** so Conformer conv pointwise projections
  run as GEMMs without extra transposes and compress cleanly via LUT palettization/quantization.
- **Fused all-layers Cross-KV projection** (``cross_kv_proj``) in the encoder, computing all
  decoder layers' cross-attention K/V tensors in a single GEMM once per audio clip.
- **Core AI composite ops** (``RMSNormImpl`` -> ``rms_norm``, ``RoPE`` -> ``rope``) and native
  GQA ``F.scaled_dot_product_attention(..., enable_gqa=True)`` (zero ``repeat_kv`` tiling).
- **Linear CTC head** and export-safe masked GroupNorm in the float32 alignment subgraph.
"""

from __future__ import annotations

import math
import operator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, fx
from torch._higher_order_ops.auto_functionalize import (
    AutoFunctionalized,
    AutoFunctionalizedV2,
)
from coreai_torch import ExternalizeSpec
from coreai_torch.composite_ops import RMSNormImpl, RoPE, SDPA

DEFAULT_MAX_ENCODER_FRAMES = 512  # 512 * 80 ms = 40.96 s (> 35 s max_audio_clip_s)
DEFAULT_MAX_DECODER_LENGTH = 512  # matches generation_config.json max_length

COREAI_EXTERNALIZE_SPECS = [
    ExternalizeSpec(
        target_class=RMSNormImpl,
        composite_op_name="rms_norm",
        composite_attrs=["axes", "eps"],
    ),
    ExternalizeSpec(
        target_class=RoPE,
        composite_op_name="rope",
        composite_attrs=["scale", "base", "dims", "interleaved"],
    ),
]

DECODER_EXTERNALIZE_SPECS = [
    *COREAI_EXTERNALIZE_SPECS,
    ExternalizeSpec(
        target_class=SDPA,
        composite_op_name="scaled_dot_product_attention",
        composite_attrs=["scale", "is_causal", "window_size"],
    ),
]


# ---------------------------------------------------------------------------
# Stateful in-place KV cache custom ops & Core AI MLIR lowering
# (Follows Apple coreai-models macOS stateful KVCache pattern)
# ---------------------------------------------------------------------------


@torch.library.custom_op("cohere_coreai::mutable_cache_update_and_fetch", mutates_args=["x"])
def mutable_cache_update_and_fetch(
    x: Tensor,
    update: Tensor,
    begin: Tensor,
    end: Tensor,
    layer_idx: int,
    seq_dim: int,
    seq_len: int,
) -> Tensor:
    """In-place update of a 5D KV cache state tensor + prefix slice fetch for one layer."""
    update = update.unsqueeze(0)
    b = torch.split(begin, 1, dim=0)
    e = torch.split(end, 1, dim=0)
    slices = tuple(slice(bi.item(), ei.item()) for bi, ei in zip(b, e))
    x[slices] = update
    fetched = x.narrow(0, layer_idx, 1).narrow(seq_dim, 0, seq_len)
    return fetched.squeeze(0).clone()


@mutable_cache_update_and_fetch.register_fake
def _fake_mutable_cache_update_and_fetch(
    x: Tensor,
    update: Tensor,
    begin: Tensor,
    end: Tensor,
    layer_idx: int,
    seq_dim: int,
    seq_len: int,
) -> Tensor:
    out_shape = list(x.shape)
    out_shape[seq_dim] = seq_len
    out_shape.pop(0)
    return torch.empty(out_shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("cohere_coreai::immutable_slice_update", mutates_args=[])
def immutable_slice_update(x: Tensor, update: Tensor, begin: Tensor, end: Tensor) -> Tensor:
    """Non-mutating slice update lowered directly to ``coreai.slice_update``."""
    res = x.clone()
    res[begin[0] : end[0], begin[1] : end[1], begin[2] : end[2], begin[3] : end[3], begin[4] : end[4]] = update
    return res


@immutable_slice_update.register_fake
def _fake_immutable_slice_update(x: Tensor, update: Tensor, begin: Tensor, end: Tensor) -> Tensor:
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


def _generate_immutable_slice_update_node() -> fx.Node:
    def _fn(x: Tensor, u: Tensor, b: Tensor, e: Tensor) -> Tensor:
        return immutable_slice_update(x, u, b, e)

    gm = torch.fx.symbolic_trace(_fn)
    for node in gm.graph.nodes:
        if hasattr(node.target, "name") and node.target.name() == immutable_slice_update._qualname:
            return node
    raise RuntimeError("Failed to locate cohere_coreai::immutable_slice_update node")


def remove_cache_functionalization(program: torch.export.ExportedProgram) -> None:
    """Rewrite torch.export auto-functionalized KV-cache ops into ``immutable_slice_update`` + narrow."""
    graph = program.graph_module.graph
    autofuncs = [
        node
        for node in graph.nodes
        if isinstance(node.target, (AutoFunctionalized, AutoFunctionalizedV2))
    ]
    if not autofuncs:
        return

    proto_isu = _generate_immutable_slice_update_node()
    get_items: list[fx.Node] = []
    repl_map: dict[str, fx.Node] = {}

    for af in autofuncs:
        if isinstance(af.target, AutoFunctionalizedV2):
            base = af.kwargs["_all_bases"][af.kwargs["_x_base_index"]]
        else:
            base = af.kwargs["x"]

        by_idx = {u.args[1]: u for u in af.users if u.target is operator.getitem}
        gi_fetch = by_idx.get(0)
        gi_cache = by_idx[1]

        with graph.inserting_before(af):
            upd = af.kwargs["update"]
            unsq = graph.call_function(torch.ops.aten.unsqueeze.default, args=(upd, 0))
            if "val" in upd.meta:
                unsq.meta["val"] = upd.meta["val"].unsqueeze(0)

        with graph.inserting_after(unsq):
            isu = graph.node_copy(proto_isu)
            isu.args = (base, unsq, af.kwargs["begin"], af.kwargs["end"])
            isu.meta["val"] = gi_cache.meta["val"]

        layer_idx = af.kwargs["layer_idx"]
        seq_dim = af.kwargs["seq_dim"]
        seq_len = af.kwargs["seq_len"]

        with graph.inserting_after(isu):
            narrow_layer = graph.call_function(
                torch.ops.aten.slice.Tensor, args=(isu, 0, layer_idx, layer_idx + 1)
            )
            if "val" in isu.meta:
                narrow_layer.meta["val"] = isu.meta["val"].narrow(0, layer_idx, 1)

        with graph.inserting_after(narrow_layer):
            narrow_seq = graph.call_function(
                torch.ops.aten.slice.Tensor, args=(narrow_layer, seq_dim, 0, seq_len)
            )
            if "val" in narrow_layer.meta:
                slv = seq_len.meta["val"] if isinstance(seq_len, fx.Node) else seq_len
                narrow_seq.meta["val"] = narrow_layer.meta["val"].narrow(seq_dim, 0, slv)

        with graph.inserting_after(narrow_seq):
            squeezed = graph.call_function(torch.ops.aten.squeeze.dims, args=(narrow_seq, [0]))
            if gi_fetch is not None and "val" in gi_fetch.meta:
                squeezed.meta["val"] = gi_fetch.meta["val"]

        if gi_fetch is not None:
            gi_fetch.replace_all_uses_with(squeezed)
            get_items.append(gi_fetch)
            repl_map[gi_fetch.name] = squeezed

        gi_cache.replace_all_uses_with(isu)
        get_items.append(gi_cache)
        repl_map[gi_cache.name] = isu

    sig_repl: dict[int, fx.Node] = {}
    for gi in get_items:
        graph.erase_node(gi)
        for i, spec in enumerate(program.graph_signature.output_specs):
            if spec.arg.name == gi.name:
                sig_repl[i] = repl_map[gi.name]

    for af in autofuncs:
        graph.erase_node(af)

    for idx, repl_node in sig_repl.items():
        program.graph_signature.output_specs[idx].arg.name = repl_node.name

    program.graph_module.recompile()


def custom_lower_slice_update(values_map, node, location):
    """Lower ``cohere_coreai::immutable_slice_update.default`` to ``coreai.slice_update``."""
    from coreai._compiler.dialects import coreai as coreai_dialect

    x = values_map[node.args[0].name]
    update = values_map[node.args[1].name]
    begin = values_map[node.args[2].name]
    end = values_map[node.args[3].name]
    return coreai_dialect.slice_update(x, begin, end, [1] * x.type.rank, update)


def encoder_output_length(mel_frames: int, subsampling_factor: int = 8) -> int:
    """Compute encoder frame count after ``log2(subsampling_factor)`` stride-2 kernel-3 pad-1 convs."""
    length = mel_frames
    num_layers = int(math.log2(subsampling_factor))
    for _ in range(num_layers):
        length = (length - 1) // 2 + 1
    return length


def _fuse_linears(linears: list[nn.Linear]) -> nn.Linear:
    """Concatenate multiple ``nn.Linear`` modules sharing input dim along output dim 0."""
    in_features = linears[0].in_features
    out_features = sum(lin.out_features for lin in linears)
    has_bias = any(lin.bias is not None for lin in linears)
    dtype = linears[0].weight.dtype
    device = linears[0].weight.device

    fused = nn.Linear(in_features, out_features, bias=has_bias, dtype=dtype, device=device)
    with torch.no_grad():
        fused.weight.copy_(torch.cat([lin.weight.data for lin in linears], dim=0))
        if has_bias:
            biases = [
                lin.bias.data if lin.bias is not None else torch.zeros(lin.out_features, dtype=dtype, device=device)
                for lin in linears
            ]
            fused.bias.copy_(torch.cat(biases, dim=0))
    return fused


def _conv1d_k1_to_linear(conv: nn.Conv1d) -> nn.Linear:
    """Convert a kernel_size=1, stride=1, groups=1 ``nn.Conv1d`` into an equivalent ``nn.Linear``."""
    assert conv.kernel_size == (1,) and conv.stride == (1,) and conv.groups == 1
    lin = nn.Linear(
        conv.in_channels,
        conv.out_channels,
        bias=conv.bias is not None,
        dtype=conv.weight.dtype,
        device=conv.weight.device,
    )
    with torch.no_grad():
        lin.weight.copy_(conv.weight.data.squeeze(-1))
        if conv.bias is not None:
            lin.bias.copy_(conv.bias.data)
    return lin


def _fold_bn1d_into_conv1d(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    """Fold inference-mode ``BatchNorm1d`` into preceding ``Conv1d`` weights and bias (exact)."""
    dtype = conv.weight.dtype
    device = conv.weight.device
    folded = nn.Conv1d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        dtype=dtype,
        device=device,
    )
    with torch.no_grad():
        w = conv.weight.data.float()
        b = conv.bias.data.float() if conv.bias is not None else torch.zeros(conv.out_channels, dtype=torch.float32)
        mean = bn.running_mean.float()
        var = bn.running_var.float()
        gamma = bn.weight.data.float() if bn.affine else torch.ones(conv.out_channels, dtype=torch.float32)
        beta = bn.bias.data.float() if bn.affine else torch.zeros(conv.out_channels, dtype=torch.float32)

        scale = gamma * torch.rsqrt(var + bn.eps)
        w_folded = w * scale.view(-1, 1, 1)
        b_folded = (b - mean) * scale + beta

        folded.weight.copy_(w_folded.to(dtype))
        folded.bias.copy_(b_folded.to(dtype))
    return folded


class FusedSwiGLU(nn.Module):
    """Fused SwiGLU feed-forward block: single ``gate_up_proj`` GEMM -> SiLU(gate) * up -> ``down_proj``."""

    def __init__(self, gate_proj: nn.Linear, up_proj: nn.Linear, down_proj: nn.Linear) -> None:
        super().__init__()
        # Store [up, gate] order per Apple Core AI GPU guidelines (compute up, then SiLU(gate))
        self.gate_up_proj = _fuse_linears([up_proj, gate_proj])
        self.down_proj = down_proj
        self.intermediate_size = up_proj.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up_gate = self.gate_up_proj(x)
        up = up_gate[..., : self.intermediate_size]
        gate = up_gate[..., self.intermediate_size :]
        return self.down_proj(up * F.silu(gate))


class FusedConformerConvModule(nn.Module):
    """Fused Conformer conv module: Linear pointwise projections + BN-folded depthwise Conv1d."""

    def __init__(self, conv_mod: nn.Module) -> None:
        super().__init__()
        self.pointwise_in = _conv1d_k1_to_linear(conv_mod.pointwise_conv1)
        self.depthwise_conv = _fold_bn1d_into_conv1d(conv_mod.depthwise_conv, conv_mod.norm)
        self.pointwise_out = _conv1d_k1_to_linear(conv_mod.pointwise_conv2)
        self.channels = self.depthwise_conv.out_channels

    def forward(self, hidden_states: torch.Tensor, conv_mask: torch.Tensor) -> torch.Tensor:
        # hidden_states: (B, T, C), conv_mask: (B, T, 1)
        h = self.pointwise_in(hidden_states)
        h_a = h[..., : self.channels]
        h_b = h[..., self.channels :]
        h = (h_a * torch.sigmoid(h_b)) * conv_mask
        # Only the depthwise 1D conv operates on (B, C, T)
        h = self.depthwise_conv(h.transpose(1, 2))
        h = F.silu(h).transpose(1, 2)
        return self.pointwise_out(h)


class FusedEncoderBlock(nn.Module):
    """Fused Macaron Conformer block using Core AI composite RMSNorm + RoPE + fused QKV/SwiGLU/Conv."""

    def __init__(self, block: nn.Module, enc_cfg, rope: RoPE, rms_norm_impl: RMSNormImpl) -> None:
        super().__init__()
        self.num_heads = enc_cfg.num_attention_heads
        self.head_dim = getattr(enc_cfg, "head_dim", enc_cfg.hidden_size // enc_cfg.num_attention_heads)
        self.attn_dim = self.num_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.rms_norm = rms_norm_impl
        self.rope = rope

        self.norm_ff1_weight = nn.Parameter(block.norm_feed_forward1.weight.data.clone())
        self.feed_forward1 = FusedSwiGLU(
            block.feed_forward1.gate_proj,
            block.feed_forward1.up_proj,
            block.feed_forward1.down_proj,
        )

        self.norm_self_att_weight = nn.Parameter(block.norm_self_att.weight.data.clone())
        attn = block.self_attn
        self.qkv_proj = _fuse_linears([attn.q_proj, attn.k_proj, attn.v_proj])
        self.q_norm_weight = nn.Parameter(attn.q_norm.weight.data.clone())
        self.k_norm_weight = nn.Parameter(attn.k_norm.weight.data.clone())
        self.o_proj = attn.o_proj

        self.norm_conv_weight = nn.Parameter(block.norm_conv.weight.data.clone())
        self.conv = FusedConformerConvModule(block.conv)

        self.norm_ff2_weight = nn.Parameter(block.norm_feed_forward2.weight.data.clone())
        self.feed_forward2 = FusedSwiGLU(
            block.feed_forward2.gate_proj,
            block.feed_forward2.up_proj,
            block.feed_forward2.down_proj,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_mask: torch.Tensor,
        conv_mask: torch.Tensor,
        half: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        # 1. Macaron FFN1 (fused SwiGLU)
        residual = hidden_states
        hidden_states = self.feed_forward1(self.rms_norm(hidden_states, self.norm_ff1_weight))
        hidden_states = residual + half * hidden_states

        # 2. Bidirectional Self-Attention (fused QKV + composite RMSNorm + composite RoPE + SDPA)
        residual = hidden_states
        normed = self.rms_norm(hidden_states, self.norm_self_att_weight)
        qkv = self.qkv_proj(normed)
        q = qkv[..., : self.attn_dim].view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = (
            qkv[..., self.attn_dim : 2 * self.attn_dim]
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = qkv[..., 2 * self.attn_dim :].view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.rope(self.rms_norm(q, self.q_norm_weight))
        k = self.rope(self.rms_norm(k, self.k_norm_weight))

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self.scaling
        )
        hidden_states = residual + self.o_proj(attn_out.transpose(1, 2).reshape(bsz, seq_len, self.attn_dim))

        # 3. Fused Conformer Conv Module
        residual = hidden_states
        hidden_states = residual + self.conv(self.rms_norm(hidden_states, self.norm_conv_weight), conv_mask)

        # 4. Macaron FFN2 (fused SwiGLU)
        residual = hidden_states
        hidden_states = self.feed_forward2(self.rms_norm(hidden_states, self.norm_ff2_weight))
        hidden_states = residual + half * hidden_states
        return hidden_states


class CohereAsrV2EncoderWrapper(nn.Module):
    """Fused FastConformer encoder + multimodal projector + single-GEMM decoder cross-attention K/V.

    Inputs:
        input_features: ``(1, T_mel, 128)`` float tensor (``T_mel`` multiple of 8).
        attention_mask: ``(1, T_mel)`` int32 tensor (``1`` valid, ``0`` padding).

    Outputs:
        cross_k: ``(n_dec_layers, 1, n_dec_heads, T_enc, dec_head_dim)``
        cross_v: ``(n_dec_layers, 1, n_dec_heads, T_enc, dec_head_dim)``
        encoder_attention_mask: ``(1, T_enc)`` int32 tensor
        timestamp_hidden_states: ``(1, T_enc, enc_hidden)``
        boundary_hidden_states: ``(1, T_enc, enc_hidden)``
    """

    def __init__(
        self,
        model: nn.Module,
        max_encoder_frames: int = DEFAULT_MAX_ENCODER_FRAMES,
    ) -> None:
        super().__init__()
        enc = model.model.encoder
        dec = model.model.decoder
        cfg = model.config
        enc_cfg = cfg.encoder_config
        dec_cfg = cfg.decoder_config

        self.subsampler = enc.subsampler
        self.subsampler_out_dim = self.subsampler.linear.in_features

        rope_theta = float(enc_cfg.rope_parameters["rope_theta"])
        self.rms_norm = RMSNormImpl(eps=float(enc_cfg.rms_norm_eps))
        self.rope = RoPE(base=rope_theta, interleaved=False)

        self.layers = nn.ModuleList(
            [FusedEncoderBlock(layer, enc_cfg, self.rope, self.rms_norm) for layer in enc.layers]
        )
        self.out_norm_weight = nn.Parameter(enc.out_norm.weight.data.clone())
        self.multi_modal_projector = model.model.multi_modal_projector

        # Fuse all decoder layers' cross-attention K and V projections into a single GEMM:
        # [K_0, ..., K_{L-1}, V_0, ..., V_{L-1}]
        self.num_dec_layers = dec_cfg.num_hidden_layers
        self.dec_num_heads = dec_cfg.num_attention_heads
        self.dec_head_dim = getattr(dec_cfg, "head_dim", dec_cfg.hidden_size // dec_cfg.num_attention_heads)
        self.dec_attn_dim = self.dec_num_heads * self.dec_head_dim

        k_projs = [layer.encoder_attn.k_proj for layer in dec.layers]
        v_projs = [layer.encoder_attn.v_proj for layer in dec.layers]
        self.cross_kv_proj = _fuse_linears(k_projs + v_projs)
        self.dec_rms_norm = RMSNormImpl(eps=float(dec_cfg.rms_norm_eps))
        self.cross_k_norm_weights = nn.ParameterList(
            [nn.Parameter(layer.encoder_attn.k_norm.weight.data.clone()) for layer in dec.layers]
        )

        self.word_timestamp_layer = cfg.alignment_head_config.word_timestamp_layer
        self.word_boundary_layer = cfg.alignment_head_config.word_boundary_layer
        self.max_encoder_frames = max_encoder_frames

    def _run_subsampler(
        self, input_features: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask_bool = attention_mask != 0
        hidden_states = input_features * mask_bool[:, :, None].to(input_features.dtype)
        hidden_states = hidden_states.unsqueeze(1)  # (B, 1, T_mel, n_mels)
        current_lengths = mask_bool.to(torch.int32).sum(dim=-1)

        for layer in self.subsampler.layers:
            hidden_states = layer(hidden_states)
            if isinstance(layer, nn.Conv2d):
                if layer.stride != (1, 1):
                    pad_total = layer.padding[0] + layer.padding[1]
                    k = layer.kernel_size[0]
                    s = layer.stride[0]
                    current_lengths = (current_lengths + pad_total - k) // s + 1
                cur_seq = hidden_states.shape[2]
                channel_mask = (
                    torch.arange(cur_seq, device=attention_mask.device, dtype=torch.int32)
                    < current_lengths[:, None]
                )
                hidden_states = hidden_states * channel_mask[:, None, :, None].to(hidden_states.dtype)

        hidden_states = hidden_states.transpose(1, 2).reshape(
            hidden_states.shape[0], hidden_states.shape[2], self.subsampler_out_dim
        )
        hidden_states = self.subsampler.linear(hidden_states)

        out_seq = hidden_states.shape[1]
        output_mask_bool = (
            torch.arange(out_seq, device=attention_mask.device, dtype=torch.int32)
            < current_lengths[:, None]
        )
        return hidden_states, output_mask_bool

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states, output_mask_bool = self._run_subsampler(input_features, attention_mask)
        bsz, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype

        zero = torch.zeros((), dtype=dtype, device=hidden_states.device)
        neg_inf = torch.full((), float("-inf"), dtype=dtype, device=hidden_states.device)
        attn_mask = torch.where(output_mask_bool[:, None, None, :], zero, neg_inf)
        conv_mask = output_mask_bool[:, :, None].to(dtype)  # (B, T_enc, 1)
        half = torch.full((), 0.5, dtype=dtype, device=hidden_states.device)

        timestamp_hidden_states = hidden_states
        boundary_hidden_states = hidden_states

        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, attn_mask, conv_mask, half)
            if layer_idx == self.word_timestamp_layer:
                timestamp_hidden_states = hidden_states
            if layer_idx == self.word_boundary_layer:
                boundary_hidden_states = hidden_states

        hidden_states = self.rms_norm(hidden_states, self.out_norm_weight)
        projected = self.multi_modal_projector(hidden_states)

        # Single-GEMM cross-attention K/V computation across all decoder layers
        total_k_dim = self.num_dec_layers * self.dec_attn_dim
        all_kv = self.cross_kv_proj(projected)
        all_k = all_kv[..., :total_k_dim].view(bsz, seq_len, self.num_dec_layers, self.dec_num_heads, self.dec_head_dim)
        all_v = all_kv[..., total_k_dim:].view(bsz, seq_len, self.num_dec_layers, self.dec_num_heads, self.dec_head_dim)

        # (L, B, H, T_enc, D)
        all_k = all_k.permute(2, 0, 3, 1, 4)
        cross_v = all_v.permute(2, 0, 3, 1, 4).contiguous()

        cross_ks = [
            self.dec_rms_norm(all_k[idx], self.cross_k_norm_weights[idx])
            for idx in range(self.num_dec_layers)
        ]
        cross_k = torch.stack(cross_ks, dim=0)
        encoder_attention_mask = output_mask_bool.to(torch.int32)
        return (
            cross_k,
            cross_v,
            encoder_attention_mask,
            timestamp_hidden_states,
            boundary_hidden_states,
        )


class FusedDecoderLayer(nn.Module):
    """Fused stateful GQA decoder block: fused QKV, composite RMSNorm/RoPE/SDPA, in-place KV cache, fused SwiGLU."""

    def __init__(self, layer: nn.Module, dec_cfg, rope: RoPE, rms_norm_impl: RMSNormImpl, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = dec_cfg.num_attention_heads
        self.num_kv_heads = dec_cfg.num_key_value_heads
        self.head_dim = getattr(dec_cfg, "head_dim", dec_cfg.hidden_size // dec_cfg.num_attention_heads)
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.rms_norm = rms_norm_impl
        self.rope = rope
        self.self_sdpa = SDPA(scale=self.scaling, is_causal=True)
        self.cross_sdpa = SDPA(scale=self.scaling, is_causal=False)

        # 1. Self-attention (fused QKV)
        self.input_layernorm_weight = nn.Parameter(layer.input_layernorm.weight.data.clone())
        sa = layer.self_attn
        self.self_qkv_proj = _fuse_linears([sa.q_proj, sa.k_proj, sa.v_proj])
        self.self_q_norm_weight = nn.Parameter(sa.q_norm.weight.data.clone())
        self.self_k_norm_weight = nn.Parameter(sa.k_norm.weight.data.clone())
        self.self_o_proj = sa.o_proj

        # 2. Cross-attention (Q and O only — K/V are precomputed by the encoder)
        self.post_attn_layernorm_weight = nn.Parameter(layer.post_attention_layernorm.weight.data.clone())
        ca = layer.encoder_attn
        self.cross_q_proj = ca.q_proj
        self.cross_q_norm_weight = nn.Parameter(ca.q_norm.weight.data.clone())
        self.cross_o_proj = ca.o_proj

        # 3. Fused SwiGLU MLP
        self.final_layernorm_weight = nn.Parameter(layer.final_layernorm.weight.data.clone())
        self.mlp = FusedSwiGLU(layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_positions: torch.Tensor,
        offset: int,
        seq_len: int,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        cross_k_l: torch.Tensor,
        cross_v_l: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        device = hidden_states.device

        # 1. Causal GQA self-attention with in-place stateful KV cache + composite FlashAttention SDPA
        residual = hidden_states
        normed = self.rms_norm(hidden_states, self.input_layernorm_weight)
        qkv = self.self_qkv_proj(normed)
        q = qkv[..., : self.q_dim].view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = (
            qkv[..., self.q_dim : self.q_dim + self.kv_dim]
            .view(bsz, q_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            qkv[..., self.q_dim + self.kv_dim :]
            .view(bsz, q_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        q = self.rope(self.rms_norm(q, self.self_q_norm_weight), position_ids=rope_positions)
        k = self.rope(self.rms_norm(k, self.self_k_norm_weight), position_ids=rope_positions)

        li = torch.tensor((self.layer_idx,), dtype=torch.int32, device=device)
        lie = torch.tensor((self.layer_idx + 1,), dtype=torch.int32, device=device)
        z = torch.tensor((0,), dtype=torch.int32, device=device)
        begin = torch.cat([li, z, z, torch.tensor((offset,), dtype=torch.int32, device=device), z])
        end = torch.cat(
            [
                lie,
                torch.tensor((bsz,), dtype=torch.int32, device=device),
                torch.tensor((self.num_kv_heads,), dtype=torch.int32, device=device),
                torch.tensor((seq_len,), dtype=torch.int32, device=device),
                torch.tensor((self.head_dim,), dtype=torch.int32, device=device),
            ]
        )

        k_prefix = mutable_cache_update_and_fetch(key_cache, k, begin, end, self.layer_idx, 3, seq_len)
        v_prefix = mutable_cache_update_and_fetch(value_cache, v, begin, end, self.layer_idx, 3, seq_len)

        self_out = self.self_sdpa(q, k_prefix, v_prefix)
        hidden_states = residual + self.self_o_proj(self_out.transpose(1, 2).reshape(bsz, q_len, self.q_dim))

        # 2. Cross-attention over valid-length precomputed encoder K/V (composite FlashAttention SDPA)
        residual = hidden_states
        normed = self.rms_norm(hidden_states, self.post_attn_layernorm_weight)
        q_cross = self.cross_q_proj(normed).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        q_cross = self.rms_norm(q_cross, self.cross_q_norm_weight)
        cross_out = self.cross_sdpa(q_cross, cross_k_l, cross_v_l)
        hidden_states = residual + self.cross_o_proj(cross_out.transpose(1, 2).reshape(bsz, q_len, self.q_dim))

        # 3. Fused SwiGLU MLP
        residual = hidden_states
        hidden_states = residual + self.mlp(self.rms_norm(hidden_states, self.final_layernorm_weight))
        return hidden_states


class CohereAsrV2DecoderWrapper(nn.Module):
    """Fused stateful GQA Transformer decoder + last-token tied LM head with in-place KV cache.

    Inputs:
        decoder_input_ids: ``(1, S_q)`` int32 (prompt tokens for prefill, or 1 token for decode).
        position_ids: ``(1, seq_len)`` int32 containing ``[0, 1, ..., seq_len - 1]``.
            ``offset = seq_len - S_q`` determines where new K/V tokens are written in-place.
        cross_k: ``(n_dec_layers, 1, n_dec_heads, T_enc, dec_head_dim)`` valid encoder K frames.
        cross_v: ``(n_dec_layers, 1, n_dec_heads, T_enc, dec_head_dim)`` valid encoder V frames.

    States (mutated in-place on GPU):
        key_cache: ``(n_dec_layers, 1, n_kv_heads, max_cache_len, dec_head_dim)``
        value_cache: ``(n_dec_layers, 1, n_kv_heads, max_cache_len, dec_head_dim)``

    Outputs:
        logits: ``(1, 1, vocab_size)`` next-token logits for the last query token only.
    """

    def __init__(
        self,
        model: nn.Module,
        max_cache_len: int = DEFAULT_MAX_DECODER_LENGTH,
    ) -> None:
        super().__init__()
        dec = model.model.decoder
        cfg = model.config.decoder_config
        dtype = dec.embed_tokens.weight.dtype

        self.embed_tokens = dec.embed_tokens
        rope_theta = float(cfg.rope_parameters["rope_theta"])
        self.rms_norm = RMSNormImpl(eps=float(cfg.rms_norm_eps))
        self.rope = RoPE(base=rope_theta, interleaved=False)

        self.layers = nn.ModuleList(
            [FusedDecoderLayer(layer, cfg, self.rope, self.rms_norm, idx) for idx, layer in enumerate(dec.layers)]
        )
        self.norm_weight = nn.Parameter(dec.norm.weight.data.clone())
        self.proj_out = model.proj_out

        self.num_layers = cfg.num_hidden_layers
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.max_cache_len = max_cache_len

        self.register_buffer(
            "key_cache",
            torch.zeros(self.num_layers, 1, self.num_kv_heads, max_cache_len, self.head_dim, dtype=dtype),
        )
        self.register_buffer(
            "value_cache",
            torch.zeros(self.num_layers, 1, self.num_kv_heads, max_cache_len, self.head_dim, dtype=dtype),
        )

    def forward(
        self,
        decoder_input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(decoder_input_ids)
        q_len = hidden_states.shape[1]
        seq_len = position_ids.shape[-1]
        torch._check(q_len >= 1)
        torch._check(seq_len >= 1)
        offset = seq_len - q_len
        torch._check(offset >= 0)
        rope_positions = position_ids.narrow(-1, offset, q_len)

        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states,
                rope_positions,
                offset,
                seq_len,
                self.key_cache,
                self.value_cache,
                cross_k[layer_idx],
                cross_v[layer_idx],
            )

        last_hidden = hidden_states[:, -1:, :]
        last_hidden = self.rms_norm(last_hidden, self.norm_weight)
        return self.proj_out(last_hidden)


class CohereAsrV2AlignmentWrapper(nn.Module):
    """Word-timestamp (80 ms CTC) and word-boundary (10 ms) alignment heads in float32."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        ah = model.alignment_head
        ah.float()

        ctc_conv = ah.word_timestamp_head[str(ah.config.word_timestamp_layer)]
        self.word_timestamp_head = _conv1d_k1_to_linear(ctc_conv)
        self.projector = ah.projector
        self.word_boundary_head = ah.word_boundary_head

    @staticmethod
    def _masked_group_norm_1group(
        norm: nn.GroupNorm, x: torch.Tensor, mask_f: torch.Tensor
    ) -> torch.Tensor:
        num_channels = x.shape[1]
        denom = (mask_f.sum(dim=-1, keepdim=True) * float(num_channels)).clamp(min=1.0)
        mean = (x * mask_f).sum(dim=(1, 2), keepdim=True) / denom
        diff = (x - mean) * mask_f
        var = (diff * diff).sum(dim=(1, 2), keepdim=True) / denom
        x_norm = (x - mean) * torch.rsqrt(var + norm.eps)
        if norm.affine:
            x_norm = x_norm * norm.weight.view(1, -1, 1) + norm.bias.view(1, -1, 1)
        return x_norm * mask_f

    def forward(
        self,
        timestamp_hidden_states: torch.Tensor,
        boundary_hidden_states: torch.Tensor,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        word_timestamp_logits = self.word_timestamp_head(timestamp_hidden_states.to(torch.float32))

        bh = boundary_hidden_states.to(torch.float32)
        mel = input_features.to(torch.float32)
        num_spec_frames = mel.shape[1]

        proj = self.projector
        h = proj.encoder_projection(bh)[:, :, None, :] + proj.subframe_embeddings
        h = h.flatten(start_dim=1, end_dim=2)
        h = h[:, :num_spec_frames, :].transpose(1, 2)
        h = h + proj.mel_projection(mel.transpose(1, 2))

        mask_f = (attention_mask != 0).to(torch.float32)[:, None, :]
        for block in self.word_boundary_head.blocks:
            residual = h
            h = self._masked_group_norm_1group(block.norm, h, mask_f)
            h = block.conv(h)
            h = block.activation(h)
            h = block.pointwise_conv(h)
            h = residual + h

        word_boundary_logits = self.word_boundary_head.classifier(h).transpose(1, 2)
        word_boundary_logits = word_boundary_logits * (attention_mask != 0).to(torch.float32)[..., None]
        return word_timestamp_logits, word_boundary_logits
