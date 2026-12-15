# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe PyTorch implementation of Qwen3-TTS-12Hz (Talker, CodePredictor, 12Hz Decoder)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .config import CodePredictorConfig, Qwen3TtsConfig, SpeechDecoderConfig


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos + _rotate_half(q) * sin), (k * cos + _rotate_half(k) * sin)


def _build_rope_cache(max_len: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)


class Qwen3Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int, rms_norm_eps: float, qk_norm: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim, rms_norm_eps) if qk_norm else None
        self.k_norm = RMSNorm(head_dim, rms_norm_eps) if qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
        causal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        c = cos[pos_offset : pos_offset + seqlen].unsqueeze(0).unsqueeze(0)
        s = sin[pos_offset : pos_offset + seqlen].unsqueeze(0).unsqueeze(0)
        q, k = _apply_rope(q, k, c, s)

        if kv_cache is not None:
            k_buf, v_buf = kv_cache
            k_buf[:, :, pos_offset : pos_offset + seqlen, :] = k
            v_buf[:, :, pos_offset : pos_offset + seqlen, :] = v
            k = k_buf[:, :, : pos_offset + seqlen, :]
            v = v_buf[:, :, : pos_offset + seqlen, :]

        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=causal_mask,
            is_causal=(causal_mask is None and seqlen > 1 and kv_cache is None)
            or (causal_mask is None and seqlen > 1 and pos_offset == 0),
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, num_kv_heads: int, head_dim: int, rms_norm_eps: float):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, rms_norm_eps)
        self.self_attn = Qwen3Attention(hidden_size, num_heads, num_kv_heads, head_dim, rms_norm_eps, qk_norm=True)
        self.post_attention_layernorm = RMSNorm(hidden_size, rms_norm_eps)
        self.mlp = SwiGLUMLP(hidden_size, intermediate_size)

    def forward(self, x, cos, sin, kv_cache=None, pos_offset=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache=kv_cache, pos_offset=pos_offset)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class CodePredictor(nn.Module):
    """5-layer autoregressive predictor for the 15 residual RVQ codes per frame."""

    def __init__(self, cfg: CodePredictorConfig):
        super().__init__()
        self.cfg = cfg
        num_residual = cfg.num_code_groups - 1
        self.codec_embedding = nn.ModuleList(
            [nn.Embedding(cfg.vocab_size, cfg.hidden_size) for _ in range(num_residual)]
        )
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.ModuleList(
            [nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False) for _ in range(num_residual)]
        )

    @torch.no_grad()
    def predict_residual(
        self,
        talker_hidden: torch.Tensor,
        first_code_embed: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict 15 residual RVQ codes [B, 15] and return their summed embedding [B, 1, H]."""
        bsz = talker_hidden.shape[0]
        device = talker_hidden.device
        dtype = talker_hidden.dtype
        num_res = self.cfg.num_code_groups - 1
        max_len = num_res + 2
        kv = [
            (
                torch.zeros(bsz, self.cfg.num_key_value_heads, max_len, self.cfg.head_dim, device=device, dtype=dtype),
                torch.zeros(bsz, self.cfg.num_key_value_heads, max_len, self.cfg.head_dim, device=device, dtype=dtype),
            )
            for _ in self.layers
        ]
        # Prefill 2 tokens: [talker_hidden, first_code_embed]
        x = torch.cat([talker_hidden, first_code_embed], dim=1)
        for layer, cache in zip(self.layers, kv):
            x = layer(x, cos, sin, kv_cache=cache, pos_offset=0)
        h = self.norm(x[:, -1:, :])
        codes = []
        embed_sum = torch.zeros_like(first_code_embed)
        pos = 2
        for i in range(num_res):
            logits = self.lm_head[i](h[:, 0, :])
            code = logits.argmax(dim=-1)
            codes.append(code)
            emb = self.codec_embedding[i](code).unsqueeze(1)
            embed_sum = embed_sum + emb
            if i + 1 < num_res:
                x = emb
                for layer, cache in zip(self.layers, kv):
                    x = layer(x, cos, sin, kv_cache=cache, pos_offset=pos)
                h = self.norm(x)
                pos += 1
        return torch.stack(codes, dim=-1), embed_sum


class TalkerModel(nn.Module):
    """28-layer Qwen3-TTS Talker backbone + text projection + codec head."""

    def __init__(self, cfg: Qwen3TtsConfig):
        super().__init__()
        self.cfg = cfg
        self.text_embedding = nn.Embedding(cfg.text_vocab_size, cfg.text_hidden_size)
        self.text_projection = nn.Sequential(
            nn.Linear(cfg.text_hidden_size, cfg.text_hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(cfg.text_hidden_size, cfg.hidden_size, bias=True),
        )
        self.codec_embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.codec_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.code_predictor = CodePredictor(cfg.code_predictor)

    def load_weights(self, safetensors_path: str | Path) -> None:
        sd = {}
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if k.startswith("talker.model."):
                    sd[k[len("talker.model.") :]] = t
                elif k == "talker.codec_head.weight":
                    sd["codec_head.weight"] = t
                elif k == "talker.text_projection.linear_fc1.weight":
                    sd["text_projection.0.weight"] = t
                elif k == "talker.text_projection.linear_fc1.bias":
                    sd["text_projection.0.bias"] = t
                elif k == "talker.text_projection.linear_fc2.weight":
                    sd["text_projection.2.weight"] = t
                elif k == "talker.text_projection.linear_fc2.bias":
                    sd["text_projection.2.bias"] = t
                elif k.startswith("talker.code_predictor.model."):
                    sd["code_predictor." + k[len("talker.code_predictor.model.") :]] = t
                elif k.startswith("talker.code_predictor.lm_head."):
                    sd["code_predictor." + k[len("talker.code_predictor.") :]] = t
        missing, unexpected = self.load_state_dict(sd, strict=True)
        assert not missing and not unexpected


class SnakeBeta(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.alpha.exp().view(1, -1, 1)
        b = self.beta.exp().view(1, -1, 1)
        return x + (1.0 / (b + 1e-9)) * torch.sin(a * x).pow(2)


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1, groups: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class CausalConvTranspose1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int):
        super().__init__()
        self.trim = kernel_size - stride
        self.conv = nn.ConvTranspose1d(in_ch, out_ch, kernel_size, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.trim > 0:
            y = y[..., :-self.trim]
        return y


class DecoderResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.act1 = SnakeBeta(dim)
        self.conv1 = CausalConv1d(dim, dim, kernel_size=7, dilation=dilation)
        self.act2 = SnakeBeta(dim)
        self.conv2 = CausalConv1d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act2(self.conv1(self.act1(x))))


class DecoderStage(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, upsample_rate: int):
        super().__init__()
        self.block = nn.Sequential(
            SnakeBeta(in_dim),
            CausalConvTranspose1d(in_dim, out_dim, kernel_size=2 * upsample_rate, stride=upsample_rate),
            DecoderResidualUnit(out_dim, dilation=1),
            DecoderResidualUnit(out_dim, dilation=3),
            DecoderResidualUnit(out_dim, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, kernel_size=7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv2(F.gelu(self.pwconv1(x)))
        x = (self.gamma * x).transpose(1, 2)
        return residual + x


class PreTransformerLayer(nn.Module):
    def __init__(self, cfg: SpeechDecoderConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Qwen3Attention(
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.rms_norm_eps,
            qk_norm=False,
        )
        self.self_attn_layer_scale = nn.Parameter(torch.ones(cfg.hidden_size))
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size)
        self.mlp_layer_scale = nn.Parameter(torch.ones(cfg.hidden_size))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn_layer_scale * self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp_layer_scale * self.mlp(self.post_attention_layernorm(x))
        return x


class SpeechTokenizer12HzDecoder(nn.Module):
    """Qwen3-TTS 12Hz neural audio codec decoder mapping [B, 16, T] codes -> [B, 1, T * 1920] PCM."""

    def __init__(self, cfg: SpeechDecoderConfig):
        super().__init__()
        self.cfg = cfg
        # Pre-normalized codebooks [num_q, 2048, 256]
        self.register_buffer("rvq_first_codebook", torch.zeros(cfg.codebook_size, 256))
        self.rvq_first_out = nn.Conv1d(256, cfg.codebook_dim, kernel_size=1, bias=False)
        self.register_buffer("rvq_rest_codebooks", torch.zeros(cfg.num_quantizers - 1, cfg.codebook_size, 256))
        self.rvq_rest_out = nn.Conv1d(256, cfg.codebook_dim, kernel_size=1, bias=False)

        self.pre_conv = CausalConv1d(cfg.codebook_dim, cfg.latent_dim, kernel_size=3)
        self.pre_in = nn.Linear(cfg.latent_dim, cfg.hidden_size)
        self.pre_layers = nn.ModuleList([PreTransformerLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.pre_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.pre_out = nn.Linear(cfg.hidden_size, cfg.latent_dim)

        self.upsample = nn.ModuleList(
            [
                nn.Sequential(
                    CausalConvTranspose1d(cfg.latent_dim, cfg.latent_dim, kernel_size=r, stride=r),
                    ConvNeXtBlock(cfg.latent_dim),
                )
                for r in cfg.upsampling_ratios
            ]
        )

        dec_layers: list[nn.Module] = [CausalConv1d(cfg.latent_dim, cfg.decoder_dim, kernel_size=7)]
        dim = cfg.decoder_dim
        for rate in cfg.upsample_rates:
            dec_layers.append(DecoderStage(dim, dim // 2, rate))
            dim //= 2
        dec_layers.append(SnakeBeta(dim))
        dec_layers.append(CausalConv1d(dim, 1, kernel_size=7))
        self.decoder = nn.ModuleList(dec_layers)

    def load_weights(self, safetensors_path: str | Path) -> None:
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            # RVQ codebooks: embedding_sum / cluster_usage.clamp(min=1e-7)
            u0 = f.get_tensor("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage").clamp(min=1e-7)
            e0 = f.get_tensor("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum")
            self.rvq_first_codebook.copy_(e0 / u0.unsqueeze(-1))
            self.rvq_first_out.weight.data.copy_(f.get_tensor("decoder.quantizer.rvq_first.output_proj.weight"))

            for i in range(self.cfg.num_quantizers - 1):
                ui = f.get_tensor(f"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage").clamp(min=1e-7)
                ei = f.get_tensor(f"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum")
                self.rvq_rest_codebooks[i].copy_(ei / ui.unsqueeze(-1))
            self.rvq_rest_out.weight.data.copy_(f.get_tensor("decoder.quantizer.rvq_rest.output_proj.weight"))

            sd = {}
            for k in f.keys():
                if not k.startswith("decoder.") or k.startswith("decoder.quantizer."):
                    continue
                sub = k[len("decoder.") :]
                if sub.startswith("pre_transformer.input_proj."):
                    sd["pre_in." + sub[len("pre_transformer.input_proj.") :]] = f.get_tensor(k)
                elif sub.startswith("pre_transformer.output_proj."):
                    sd["pre_out." + sub[len("pre_transformer.output_proj.") :]] = f.get_tensor(k)
                elif sub.startswith("pre_transformer.norm."):
                    sd["pre_norm." + sub[len("pre_transformer.norm.") :]] = f.get_tensor(k)
                elif sub.startswith("pre_transformer.layers."):
                    sub2 = sub[len("pre_transformer.layers.") :]
                    sub2 = sub2.replace("self_attn_layer_scale.scale", "self_attn_layer_scale")
                    sub2 = sub2.replace("mlp_layer_scale.scale", "mlp_layer_scale")
                    sd["pre_layers." + sub2] = f.get_tensor(k)
                else:
                    sd[sub] = f.get_tensor(k)
            missing, unexpected = self.load_state_dict(sd, strict=False)
            missing = [m for m in missing if not m.startswith("rvq_")]
            assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"

    @torch.no_grad()
    def forward(self, codes: torch.Tensor, valid_len: torch.Tensor | None = None) -> torch.Tensor:
        """Decode [B, 16, T] int64 codes -> [B, 1, T * 1920] float32 PCM in [-1, 1]."""
        # codes: [B, 16, T]
        c0 = F.embedding(codes[:, 0, :], self.rvq_first_codebook).transpose(1, 2)  # [B, 256, T]
        q_first = self.rvq_first_out(c0)
        q_rest = torch.zeros_like(c0)
        for i in range(self.cfg.num_quantizers - 1):
            q_rest = q_rest + F.embedding(codes[:, i + 1, :], self.rvq_rest_codebooks[i]).transpose(1, 2)
        x = q_first + self.rvq_rest_out(q_rest)  # [B, 512, T]
        if valid_len is not None:
            t_idx = torch.arange(x.shape[2], device=x.device)
            valid_mask = (t_idx >= (x.shape[2] - valid_len)).to(x.dtype).view(1, 1, -1)
            x = x * valid_mask
        x = self.pre_conv(x).transpose(1, 2)  # [B, T, 1024]
        x = self.pre_in(x)
        cos, sin = _build_rope_cache(x.shape[1], self.cfg.head_dim, self.cfg.rope_theta, x.device, x.dtype)
        for layer in self.pre_layers:
            x = layer(x, cos, sin)
        x = self.pre_out(self.pre_norm(x)).transpose(1, 2)  # [B, 1024, T]
        for up in self.upsample:
            x = up(x)
        for layer in self.decoder:
            x = layer(x)
        return torch.tanh(x)
