"""Download Russian female RVC v2 checkpoints, export net_g to ONNX, and convert .index to compact .vidx.

Usage:
  python tools/export_rvc_to_onnx.py             # downloads & exports the 2 bundled voices
  python tools/export_rvc_to_onnx.py --pth foo.pth --index foo.index --out-dir dist/models/voices/03_custom --name "Custom"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import urllib.parse
import zipfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
VOICES_DIR = DIST / "models" / "voices"
TEMP_DIR = ROOT / "tools" / "_tmp" / "voices"


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"[download] {url} -> {dst.name}", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    res = subprocess.run(
        ["curl.exe", "-fL", "--retry", "3", "--retry-delay", "2", "--connect-timeout", "20", "-o", str(tmp), url],
        check=False,
    )
    if res.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        raise RuntimeError(f"Failed to download {url}")
    tmp.replace(dst)


# =============================================================================
# Standalone RVC v2 SynthesizerTrnMs768NSFsid (ONNX-export-friendly, DirectML safe)
# Matches RVC-Project/Retrieval-based-Voice-Conversion-WebUI state_dict keys exactly.
# =============================================================================

LRELU_SLOPE = 0.1


def init_weights(m, mean=0.0, std=0.01):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


def convert_pad_shape(pad_shape):
    l = pad_shape[::-1]
    pad_shape = [item for sublist in l for item in sublist]
    return pad_shape


def sequence_mask(length: torch.Tensor, max_length: Optional[int] = None) -> torch.Tensor:
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


class LayerNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: int,
        n_heads: int,
        p_dropout: float = 0.0,
        window_size: Optional[int] = None,
        heads_share: bool = True,
        block_length: Optional[int] = None,
        proximal_bias: bool = False,
        proximal_init: bool = False,
    ):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.p_dropout = p_dropout
        self.window_size = window_size
        self.heads_share = heads_share
        self.block_length = block_length
        self.proximal_bias = proximal_bias
        self.proximal_init = proximal_init
        self.attn = None

        self.k_channels = channels // n_heads
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        self.drop = nn.Dropout(p_dropout)

        if window_size is not None:
            n_heads_rel = 1 if heads_share else n_heads
            rel_stddev = self.k_channels ** -0.5
            self.emb_rel_k = nn.Parameter(
                torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels) * rel_stddev
            )
            self.emb_rel_v = nn.Parameter(
                torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels) * rel_stddev
            )

        nn.init.xavier_uniform_(self.conv_q.weight)
        nn.init.xavier_uniform_(self.conv_k.weight)
        nn.init.xavier_uniform_(self.conv_v.weight)
        if proximal_init:
            with torch.no_grad():
                self.conv_k.weight.copy_(self.conv_q.weight)
                self.conv_k.bias.copy_(self.conv_q.bias)

    def forward(self, x, c, attn_mask=None):
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)
        x, self.attn = self.attention(q, k, v, mask=attn_mask)
        x = self.conv_o(x)
        return x

    def attention(self, query, key, value, mask=None):
        b, d, t_s = key.size()
        t_t = query.size(2)
        query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

        scores = torch.matmul(query / math.sqrt(self.k_channels), key.transpose(-2, -1))
        if self.window_size is not None:
            key_relative_embeddings = self._get_relative_embeddings(self.emb_rel_k, t_s)
            rel_logits = torch.matmul(query / math.sqrt(self.k_channels), key_relative_embeddings.unsqueeze(0).transpose(-2, -1))
            scores_local = self._relative_position_to_absolute_position(rel_logits)
            scores = scores + scores_local
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        p_attn = F.softmax(scores, dim=-1)
        p_attn = self.drop(p_attn)
        output = torch.matmul(p_attn, value)
        if self.window_size is not None:
            relative_weights = self._absolute_position_to_relative_position(p_attn)
            value_relative_embeddings = self._get_relative_embeddings(self.emb_rel_v, t_s)
            output = output + torch.matmul(relative_weights, value_relative_embeddings.unsqueeze(0))
        output = output.transpose(2, 3).contiguous().view(b, d, t_t)
        return output, p_attn

    def _get_relative_embeddings(self, relative_embeddings, length):
        pad_length = max(length - (self.window_size + 1), 0)
        slice_start_position = max((self.window_size + 1) - length, 0)
        slice_end_position = slice_start_position + 2 * length - 1
        if pad_length > 0:
            padded_relative_embeddings = F.pad(
                relative_embeddings, convert_pad_shape([[0, 0], [pad_length, pad_length], [0, 0]])
            )
        else:
            padded_relative_embeddings = relative_embeddings
        return padded_relative_embeddings[:, slice_start_position:slice_end_position]

    def _relative_position_to_absolute_position(self, x):
        batch, heads, length, _ = x.size()
        x = F.pad(x, convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, 1]]))
        x_flat = x.view([batch, heads, length * 2 * length])
        x_flat = F.pad(x_flat, convert_pad_shape([[0, 0], [0, 0], [0, length - 1]]))
        x_final = x_flat.view([batch, heads, length + 1, 2 * length - 1])[:, :, :length, length - 1 :]
        return x_final

    def _absolute_position_to_relative_position(self, x):
        batch, heads, length, _ = x.size()
        x = F.pad(x, convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, length - 1]]))
        x_flat = x.view([batch, heads, length * length + length * (length - 1)])
        x_flat = F.pad(x_flat, convert_pad_shape([[0, 0], [0, 0], [length, 0]]))
        x_final = x_flat.view([batch, heads, length, 2 * length])[:, :, :, 1:]
        return x_final


class FFN(nn.Module):
    def __init__(self, in_channels, out_channels, filter_channels, kernel_size, p_dropout=0.0, activation=None, causal=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.activation = activation
        self.causal = causal
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x, x_mask):
        x = self.conv_1(self._same_padding(x * x_mask))
        if self.activation == "gelu":
            x = x * torch.sigmoid(1.702 * x)
        else:
            x = torch.relu(x)
        x = self.drop(x)
        x = self.conv_2(self._same_padding(x * x_mask))
        return x * x_mask

    def _same_padding(self, x):
        if self.kernel_size == 1:
            return x
        pad_l = (self.kernel_size - 1) // 2
        pad_r = self.kernel_size // 2
        return F.pad(x, convert_pad_shape([[0, 0], [0, 0], [pad_l, pad_r]]))


class Encoder(nn.Module):
    def __init__(self, hidden_channels, filter_channels, n_heads, n_layers, kernel_size=1, p_dropout=0.0, window_size=10):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.drop = nn.Dropout(p_dropout)
        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        for _ in range(self.n_layers):
            self.attn_layers.append(
                MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout, window_size=window_size)
            )
            self.norm_layers_1.append(LayerNorm(hidden_channels))
            self.ffn_layers.append(FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout=p_dropout))
            self.norm_layers_2.append(LayerNorm(hidden_channels))

    def forward(self, x, x_mask):
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask
        for i in range(self.n_layers):
            y = self.attn_layers[i](x, x, attn_mask)
            y = self.drop(y)
            x = self.norm_layers_1[i](x + y)
            y = self.ffn_layers[i](x, x_mask)
            y = self.drop(y)
            x = self.norm_layers_2[i](x + y)
        return x * x_mask


class TextEncoder768(nn.Module):
    def __init__(self, out_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, f0=True):
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.emb_phone = nn.Linear(768, hidden_channels)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
        if f0:
            self.emb_pitch = nn.Embedding(256, hidden_channels)
        else:
            self.emb_pitch = None
        self.encoder = Encoder(hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, phone, pitch, lengths):
        if pitch is None or self.emb_pitch is None:
            x = self.emb_phone(phone)
        else:
            x = self.emb_phone(phone) + self.emb_pitch(pitch)
        x = x * math.sqrt(self.hidden_channels)
        x = self.lrelu(x)
        x = torch.transpose(x, 1, -1)
        x_mask = torch.unsqueeze(sequence_mask(lengths, x.size(2)), 1).to(x.dtype)
        x = self.encoder(x * x_mask, x_mask)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return m, logs, x_mask


class Flip(nn.Module):
    def forward(self, x, *args, reverse=False, **kwargs):
        x = torch.flip(x, [1])
        return x


class WN(nn.Module):
    def __init__(self, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=0, p_dropout=0):
        super().__init__()
        assert kernel_size % 2 == 1
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(p_dropout)
        if gin_channels != 0:
            cond_layer = nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1)
            self.cond_layer = weight_norm(cond_layer, name="weight")
        for i in range(n_layers):
            dilation = dilation_rate ** i
            padding = int((kernel_size * dilation - dilation) / 2)
            in_layer = nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dilation, padding=padding)
            self.in_layers.append(weight_norm(in_layer, name="weight"))
            res_skip_channels = 2 * hidden_channels if i < n_layers - 1 else hidden_channels
            res_skip_layer = nn.Conv1d(hidden_channels, res_skip_channels, 1)
            self.res_skip_layers.append(weight_norm(res_skip_layer, name="weight"))

    def forward(self, x, x_mask, g=None):
        output = torch.zeros_like(x)
        n_c = self.hidden_channels
        if g is not None:
            g = self.cond_layer(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g is not None:
                cond_offset = i * 2 * self.hidden_channels
                g_l = g[:, cond_offset : cond_offset + 2 * self.hidden_channels, :]
            else:
                g_l = torch.zeros_like(x_in)
            in_act = x_in + g_l
            acts = torch.tanh(in_act[:, :n_c, :]) * torch.sigmoid(in_act[:, n_c:, :])
            acts = self.drop(acts)
            res_skip_acts = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                x = (x + res_skip_acts[:, : self.hidden_channels, :]) * x_mask
                output = output + res_skip_acts[:, self.hidden_channels :, :]
            else:
                output = output + res_skip_acts
        return output * x_mask

    def remove_weight_norm(self):
        if self.gin_channels != 0:
            remove_weight_norm(self.cond_layer)
        for l in self.in_layers:
            remove_weight_norm(l)
        for l in self.res_skip_layers:
            remove_weight_norm(l)


class ResidualCouplingLayer(nn.Module):
    def __init__(self, channels, hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=0, gin_channels=0, mean_only=False):
        super().__init__()
        self.half_channels = channels // 2
        self.mean_only = mean_only
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=p_dropout, gin_channels=gin_channels)
        self.post = nn.Conv1d(hidden_channels, self.half_channels * (2 - mean_only), 1)

    def forward(self, x, x_mask, g=None, reverse=False):
        x0, x1 = torch.split(x, [self.half_channels] * 2, 1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        stats = self.post(h) * x_mask
        if not self.mean_only:
            m, logs = torch.split(stats, [self.half_channels] * 2, 1)
        else:
            m = stats
            logs = torch.zeros_like(m)
        if not reverse:
            x1 = m + x1 * torch.exp(logs) * x_mask
        else:
            x1 = (x1 - m) * torch.exp(-logs) * x_mask
        return torch.cat([x0, x1], 1)

    def remove_weight_norm(self):
        self.enc.remove_weight_norm()


class ResidualCouplingBlock(nn.Module):
    def __init__(self, channels, hidden_channels, kernel_size, dilation_rate, n_layers, n_flows=4, gin_channels=0):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(
                ResidualCouplingLayer(channels, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels, mean_only=True)
            )
            self.flows.append(Flip())

    def forward(self, x, x_mask, g=None, reverse=False):
        if not reverse:
            for flow in self.flows:
                x = flow(x, x_mask, g=g, reverse=reverse)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, g=g, reverse=reverse)
        return x

    def remove_weight_norm(self):
        for i in range(0, len(self.flows), 2):
            self.flows[i].remove_weight_norm()


class ResBlock1(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0], padding=get_padding(kernel_size, dilation[0]))),
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1], padding=get_padding(kernel_size, dilation[1]))),
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[2], padding=get_padding(kernel_size, dilation[2]))),
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1))),
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1))),
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1))),
        ])

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self):
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


class ResBlock2(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3)):
        super().__init__()
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0], padding=get_padding(kernel_size, dilation[0]))),
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1], padding=get_padding(kernel_size, dilation[1]))),
        ])

    def forward(self, x):
        for c in self.convs:
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c(xt)
            x = xt + x
        return x

    def remove_weight_norm(self):
        for l in self.convs:
            remove_weight_norm(l)


class SineGen(nn.Module):
    """Deterministic ONNX-export-friendly SineGen (no torch.rand / no unsupported DirectML ops)."""
    def __init__(self, samp_rate, harmonic_num=0, sine_amp=0.1, noise_std=0.003, voiced_threshold=0.0):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold

    def forward(self, f0: torch.Tensor, upp: int, uv_noise: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # f0: [B, T_frames] -> exact continuous phase without fmod (DirectML-safe)
        f0 = f0.unsqueeze(-1)  # [B, T, 1]
        a = torch.arange(1, upp + 1, dtype=f0.dtype, device=f0.device).reshape(1, 1, upp)
        rad = (f0 / float(self.sampling_rate)) * a  # [B, T, upp]
        rad_end = rad[:, :-1, -1:]  # [B, T-1, 1]
        rad_acc = torch.cumsum(rad_end, dim=1)
        rad_acc = F.pad(rad_acc, (0, 0, 1, 0), mode="constant", value=0.0)
        rad = (rad + rad_acc).reshape(f0.shape[0], -1, 1)  # [B, T*upp, 1]
        b = torch.arange(1, self.dim + 1, dtype=f0.dtype, device=f0.device).reshape(1, 1, self.dim)
        sine_waves = torch.sin(rad * b * (2.0 * math.pi)) * self.sine_amp
        uv = (f0 > self.voiced_threshold).to(f0.dtype)
        uv = F.interpolate(uv.transpose(1, 2), scale_factor=float(upp), mode="nearest").transpose(1, 2)
        # Official Applio SineGenerator unvoiced excitation: gives crisp consonants ('s/sh/t/k') & breath!
        noise_amp = uv * self.noise_std + (1.0 - uv) * (self.sine_amp / 3.0)
        if uv_noise is not None:
            noise = noise_amp * uv_noise
        else:
            noise = noise_amp * torch.zeros_like(sine_waves)
        sine_waves = sine_waves * uv + noise
        return sine_waves, uv, noise


class SourceModuleHnNSF(nn.Module):
    def __init__(self, sampling_rate, harmonic_num=0, sine_amp=0.1, add_noise_std=0.003, voiced_threshod=0):
        super().__init__()
        self.sine_amp = sine_amp
        self.l_sin_gen = SineGen(sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshod)
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, x: torch.Tensor, upp: int = 1, uv_noise: Optional[torch.Tensor] = None):
        sine_wavs, uv, _ = self.l_sin_gen(x, upp, uv_noise)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        return sine_merge, None, None


class GeneratorNSF(nn.Module):
    def __init__(
        self,
        initial_channel,
        resblock,
        resblock_kernel_sizes,
        resblock_dilation_sizes,
        upsample_rates,
        upsample_initial_channel,
        upsample_kernel_sizes,
        gin_channels,
        sr,
        is_half=False,
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.upp = int(np.prod(upsample_rates))
        self.f0_upsamp = nn.Upsample(scale_factor=self.upp)
        self.m_source = SourceModuleHnNSF(sampling_rate=sr, harmonic_num=0)
        self.noise_convs = nn.ModuleList()
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        resblock_cls = ResBlock1 if resblock == "1" else ResBlock2

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            c_cur = upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        upsample_initial_channel // (2 ** i),
                        c_cur,
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )
            if i + 1 < len(upsample_rates):
                stride_f0 = int(np.prod(upsample_rates[i + 1 :]))
                self.noise_convs.append(
                    nn.Conv1d(1, c_cur, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2)
                )
            else:
                self.noise_convs.append(nn.Conv1d(1, c_cur, kernel_size=1))

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(resblock_cls(ch, k, d))

        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def forward(self, x, f0, g=None, uv_noise=None):
        har_source, _, _ = self.m_source(f0, self.upp, uv_noise)
        har_source = har_source.transpose(1, 2)  # [B, 1, T*upp]
        x = self.conv_pre(x)
        if g is not None:
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            x_source = self.noise_convs[i](har_source)
            x = x + x_source
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x

    def remove_weight_norm(self):
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()


class SynthesizerTrnMs768NSFsid(nn.Module):
    def __init__(
        self,
        spec_channels,
        segment_size,
        inter_channels,
        hidden_channels,
        filter_channels,
        n_heads,
        n_layers,
        kernel_size,
        p_dropout,
        resblock,
        resblock_kernel_sizes,
        resblock_dilation_sizes,
        upsample_rates,
        upsample_initial_channel,
        upsample_kernel_sizes,
        spk_embed_dim,
        gin_channels,
        sr,
        **kwargs,
    ):
        super().__init__()
        self.enc_p = TextEncoder768(
            inter_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, f0=True
        )
        self.dec = GeneratorNSF(
            inter_channels,
            resblock,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            gin_channels=gin_channels,
            sr=sr,
        )
        self.flow = ResidualCouplingBlock(inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels)
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def remove_weight_norm(self):
        self.dec.remove_weight_norm()
        self.flow.remove_weight_norm()

    def forward(self, phone, phone_lengths, pitch, pitchf, ds, rnd, skip_head, uv_noise):
        g = self.emb_g(ds).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * rnd) * x_mask
        head = skip_head[0]
        z_p = z_p[:, :, head:]
        x_mask = x_mask[:, :, head:]
        pitchf = pitchf[:, head:]
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        o = self.dec(z * x_mask, pitchf, g=g, uv_noise=uv_noise)
        return o


# =============================================================================
# Pure Python + NumPy FAISS IndexIVFFlat ("IwFl") parser -> compact .vidx
# =============================================================================

def read_faiss_ivfflat(path: Path) -> Tuple[np.ndarray, list[np.ndarray]]:
    """Parse FAISS IndexIVFFlat binary file (supports faiss-cpu if installed, or pure-Python parser)."""
    try:
        import faiss  # type: ignore
        idx = faiss.read_index(str(path))
        quant = faiss.downcast_index(idx.quantizer)
        d = idx.d
        nlist = idx.nlist
        centroids = np.zeros((nlist, d), dtype=np.float32)
        for i in range(nlist):
            quant.reconstruct(i, centroids[i])
        invlists = faiss.downcast_invlists(idx.invlists)
        clusters = []
        for c in range(nlist):
            sz = invlists.list_size(c)
            if sz > 0:
                codes = faiss.rev_swig_ptr(invlists.get_codes(c), sz * d * 4)
                arr = np.frombuffer(codes.tobytes(), dtype=np.float32).reshape(sz, d).copy()
            else:
                arr = np.zeros((0, d), dtype=np.float32)
            clusters.append(arr)
        return centroids, clusters
    except ImportError:
        pass

    print(f"  parsing FAISS index natively (no faiss-cpu needed): {path.name}", flush=True)
    with open(path, "rb") as f:
        def read_fourcc():
            return f.read(4)

        def read_u32():
            return struct.unpack("<I", f.read(4))[0]

        def read_u64():
            return struct.unpack("<Q", f.read(8))[0]

        def read_i64():
            return struct.unpack("<q", f.read(8))[0]

        def read_f32():
            return struct.unpack("<f", f.read(4))[0]

        def read_u8():
            return struct.unpack("<B", f.read(1))[0]

        def read_vec_f32():
            n = read_u64()
            return np.frombuffer(f.read(n * 4), dtype=np.float32).copy()

        def read_index_header():
            d = struct.unpack("<i", f.read(4))[0]
            ntotal = read_i64()
            dummy1 = read_i64()
            dummy2 = read_i64()
            is_trained = read_u8()
            metric_type = struct.unpack("<i", f.read(4))[0]
            if metric_type > 1:
                _metric_arg = read_f32()
            return d, ntotal, is_trained, metric_type

        def read_flat_quantizer():
            qc = read_fourcc()
            if qc not in (b"IxF2", b"IxFI", b"IxF_"):
                raise ValueError(f"Unsupported quantizer fourcc: {qc!r}")
            qd, qntotal, _, _ = read_index_header()
            codes = read_vec_f32()
            return codes.reshape(qntotal, qd)

        magic = read_fourcc()
        if magic != b"IwFl":
            raise ValueError(f"Unsupported FAISS index type: {magic!r} (expected b'IwFl')")

        d, ntotal, is_trained, metric_type = read_index_header()
        nlist = read_u64()
        nprobe = read_u64()
        centroids = read_flat_quantizer()
        # DirectMap header (FAISS >= 1.6.3)
        dm_type = read_u8()
        dm_array_n = read_u64()
        if dm_array_n > 0:
            f.seek(dm_array_n * 8, 1)
        if dm_type == 2:  # Hashtable
            ht_n = read_u64()
            if ht_n > 0:
                f.seek(ht_n * 16, 1)
        # Parallel / flags or invlists magic
        # Wait: FAISS stores `maintain_direct_map` byte only in very old format; modern stores DirectMap.
        # In IwFl, next is `read_InvertedLists`:
        il_magic = read_fourcc()
        if il_magic != b"ilar":
            raise ValueError(f"Unsupported InvertedLists magic: {il_magic!r} at pos {f.tell()-4}")
        il_nlist = read_u64()
        code_size = read_u64()
        list_type = read_fourcc()
        if list_type == b"full":
            sz_n = read_u64()
            sizes = np.frombuffer(f.read(sz_n * 8), dtype=np.uint64)
        elif list_type == b"sprs":
            sz_n = read_u64()
            sizes = np.zeros(il_nlist, dtype=np.uint64)
            pairs = np.frombuffer(f.read(sz_n * 16), dtype=np.uint64).reshape(-1, 2)
            for idx_id, sz in pairs:
                sizes[idx_id] = sz
        else:
            raise ValueError(f"Unsupported invlist size format: {list_type!r}")

        if code_size != d * 4:
            raise ValueError(f"Unexpected code_size {code_size} vs d*4={d*4}")

        clusters = []
        for c in range(il_nlist):
            sz = int(sizes[c])
            if sz > 0:
                arr = np.frombuffer(f.read(sz * code_size), dtype=np.float32).reshape(sz, d).copy()
                f.seek(sz * 8, 1)  # skip int64 ids
            else:
                arr = np.zeros((0, d), dtype=np.float32)
            clusters.append(arr)
        print(f"  parsed IwFl: d={d}, nlist={il_nlist}, ntotal={sum(len(c) for c in clusters)}", flush=True)
        return centroids, clusters


def save_vidx(out_path: Path, centroids: np.ndarray, clusters: list[np.ndarray], max_vectors: int = 32000) -> None:
    n_clusters, dim = centroids.shape
    total_raw = sum(len(c) for c in clusters)
    keep_ratio = min(1.0, max_vectors / max(1, total_raw))

    kept_clusters = []
    for c in clusters:
        n = len(c)
        if n == 0:
            kept_clusters.append(np.zeros((0, dim), dtype=np.float16))
            continue
        if keep_ratio < 1.0 and n > 2:
            k = max(1, int(round(n * keep_ratio)))
            if k < n:
                idx = np.linspace(0, n - 1, k, dtype=np.int64)
                c = c[idx]
        kept_clusters.append(c.astype(np.float16))

    total_kept = sum(len(c) for c in kept_clusters)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"VIDX")
        f.write(struct.pack("<IIIII", 1, dim, n_clusters, total_kept, 8))
        f.write(centroids.astype(np.float32).tobytes())
        sizes = np.array([len(c) for c in kept_clusters], dtype=np.uint32)
        f.write(sizes.tobytes())
        for c in kept_clusters:
            if len(c) > 0:
                f.write(c.tobytes())
    print(
        f"[vidx] {out_path.relative_to(ROOT)}: {total_raw} -> {total_kept} vectors, "
        f"{n_clusters} clusters, {out_path.stat().st_size / 1e6:.1f} MB",
        flush=True,
    )


def export_voice(
    pth_path: Path,
    index_path: Optional[Path],
    out_dir: Path,
    display_name: str,
    description: str,
    default_pitch: int = 12,
    default_index_rate: float = 0.48,
    default_protect: float = 0.35,
    target_f0_hz: float = 230.0,
    avatar: str = "",
) -> dict:
    import onnx
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Exporting {display_name} from {pth_path.name} ===", flush=True)
    cpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)
    version = cpt.get("version", "v1")
    f0 = cpt.get("f0", 1)
    sr_raw = cpt.get("sr", "40k")
    cfg = cpt["config"]
    print(f"  version={version}, f0={f0}, sr={sr_raw}, config={cfg}", flush=True)
    if version != "v2" or f0 != 1:
        raise ValueError(f"Expected RVC v2 f0=1 model, got version={version}, f0={f0}")

    sr_int = int(sr_raw.replace("k", "000")) if isinstance(sr_raw, str) else int(sr_raw)
    # Build config args matching RVC v2 SynthesizerTrnMs768NSFsid
    n_speakers = cfg[-3]
    cfg_args = cfg[:-1]  # drop trailing sr
    net_g = SynthesizerTrnMs768NSFsid(*cfg_args, sr=sr_int)

    state = cpt["weight"]
    # Filter out enc_q (training-only posterior encoder)
    gen_state = {k: v for k, v in state.items() if not k.startswith("enc_q.")}
    missing, unexpected = net_g.load_state_dict(gen_state, strict=False)
    print(f"  load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    if missing:
        print("   MISSING:", missing[:20])
    if unexpected:
        print("   UNEXPECTED:", unexpected[:20])
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch for {pth_path.name}")

    net_g.eval()
    net_g.remove_weight_norm()

    # Trace inputs for export (use non-zero skip_head during trace so Slice op stays dynamic!)
    t_len = 100
    upp = int(net_g.dec.upp)
    phone = torch.randn(1, t_len, 768, dtype=torch.float32)
    phone_lengths = torch.tensor([t_len], dtype=torch.int64)
    pitch = torch.randint(low=50, high=180, size=(1, t_len), dtype=torch.int64)
    pitchf = torch.full((1, t_len), 240.0, dtype=torch.float32)
    ds = torch.tensor([0], dtype=torch.int64)
    rnd = torch.randn(1, 192, t_len, dtype=torch.float32) * 0.66666
    skip_head = torch.tensor([20], dtype=torch.int64)
    uv_noise = torch.randn(1, (t_len - 20) * upp, 1, dtype=torch.float32)

    onnx_path = out_dir / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            net_g,
            (phone, phone_lengths, pitch, pitchf, ds, rnd, skip_head, uv_noise),
            str(onnx_path),
            input_names=["phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd", "skip_head", "uv_noise"],
            output_names=["audio"],
            dynamic_axes={
                "phone": {1: "time"},
                "pitch": {1: "time"},
                "pitchf": {1: "time"},
                "rnd": {2: "time"},
                "uv_noise": {1: "dec_samples"},
                "audio": {2: "samples"},
            },
            opset_version=14,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"  exported ONNX: {onnx_path.relative_to(ROOT)} ({onnx_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Verify ONNX parity at (T=80, skip=0) AND (T=100, skip=60)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for tl, sh in ((80, 0), (100, 60)):
        dec_t = tl - sh
        ph = torch.randn(1, tl, 768, dtype=torch.float32)
        pl = torch.tensor([tl], dtype=torch.int64)
        pi = torch.randint(low=50, high=180, size=(1, tl), dtype=torch.int64)
        pf = torch.full((1, tl), 235.0, dtype=torch.float32)
        d_s = torch.tensor([0], dtype=torch.int64)
        rn = torch.randn(1, 192, tl, dtype=torch.float32) * 0.66666
        sk = torch.tensor([sh], dtype=torch.int64)
        uvn = torch.randn(1, dec_t * upp, 1, dtype=torch.float32)
        with torch.no_grad():
            pt_out = net_g(ph, pl, pi, pf, d_s, rn, sk, uvn).numpy()
        ort_out = sess.run(
            None,
            {
                "phone": ph.numpy(),
                "phone_lengths": pl.numpy(),
                "pitch": pi.numpy(),
                "pitchf": pf.numpy(),
                "ds": d_s.numpy(),
                "rnd": rn.numpy(),
                "skip_head": sk.numpy(),
                "uv_noise": uvn.numpy(),
            },
        )[0]
        max_abs = float(np.max(np.abs(pt_out - ort_out)))
        corr = float(np.corrcoef(pt_out.flatten(), ort_out.flatten())[0, 1])
        print(f"  parity T={tl} skip={sh}: shape={ort_out.shape}, max_abs={max_abs:.6f}, corr={corr:.6f}", flush=True)
        if not np.isfinite(ort_out).all() or corr < 0.999 or ort_out.shape[2] != dec_t * upp:
            raise RuntimeError(f"Parity check failed for T={tl} skip={sh}: corr={corr}, shape={ort_out.shape}")

    index_file = ""
    if index_path is not None and index_path.exists():
        vidx_path = out_dir / "model.vidx"
        centroids, clusters = read_faiss_ivfflat(index_path)
        save_vidx(vidx_path, centroids, clusters, max_vectors=32000)
        index_file = "model.vidx"

    meta = {
        "name": display_name,
        "description": description,
        "sample_rate": sr_int,
        "default_pitch": default_pitch,
        "default_index_rate": default_index_rate,
        "default_protect": default_protect,
        "target_f0_hz": target_f0_hz,
        "avatar": avatar,
        "model_file": "model.onnx",
        "index_file": index_file,
        "n_speakers": int(n_speakers),
    }
    (out_dir / "voice.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  wrote {(out_dir / 'voice.json').relative_to(ROOT)}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pth", type=Path)
    ap.add_argument("--index", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--name", type=str, default="Custom Voice")
    ap.add_argument("--desc", type=str, default="Пользовательская модель RVC v2")
    ap.add_argument("--pitch", type=int, default=12)
    ap.add_argument("--force", action="store_true", help="Re-export even if model.onnx already exists")
    args = ap.parse_args()

    if args.pth:
        export_voice(args.pth, args.index, args.out_dir, args.name, args.desc, default_pitch=args.pitch)
        return

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    hf_base = "https://huggingface.co/niobures/RVC-Models/resolve/main/"
    def hf_url(rel: str) -> str:
        return hf_base + urllib.parse.quote(rel, safe="/")

    voices = [
        {
            "id": "01_evelina_live",
            "name": "Эвелина — Живая",
            "desc": "Яркий разговорный голос девушки (RU 40 кГц)",
            "pth_url": hf_url("rvc-big-ru-voice-pack/Стримеры и блогеры/Эвелинушка/Evelina.pth"),
            "pth_file": TEMP_DIR / "evelina.pth",
            "idx_url": hf_url("rvc-big-ru-voice-pack/Стримеры и блогеры/Эвелинушка/added_IVF1020_Flat_nprobe_1_Evelina_v2.index"),
            "idx_file": TEMP_DIR / "evelina.index",
            "sr": 40000,
            "pitch": 12,
            "index_rate": 0.48,
            "protect": 0.35,
            "target_f0_hz": 235.0,
            "avatar": "assets/avatar_01_evelina.png",
        },
        {
            "id": "02_dasha_soft",
            "name": "Даша — Мягкая",
            "desc": "Мягкий бархатный студийный голос (RU 48 кГц)",
            "pth_url": hf_url("rvc-big-ru-voice-pack/Стримеры и блогеры 2/dasha_reko/dasha_roks.pth"),
            "pth_file": TEMP_DIR / "dasha.pth",
            "idx_url": hf_url("rvc-big-ru-voice-pack/Стримеры и блогеры 2/dasha_reko/added_IVF1039_Flat_nprobe_1_dasha_roks_v2.index"),
            "idx_file": TEMP_DIR / "dasha.index",
            "sr": 48000,
            "pitch": 12,
            "index_rate": 0.50,
            "protect": 0.35,
            "target_f0_hz": 215.0,
            "avatar": "assets/avatar_02_dasha.png",
        },
        {
            "id": "03_polina_tender",
            "name": "Полина — Нежная",
            "desc": "Юный чистый студийный голос (RU 48 кГц, 475 эп.)",
            "pth_url": hf_url("rvc-big-ru-voice-pack/Зайчик/polina_v3/polina_kris.pth"),
            "pth_file": TEMP_DIR / "polina.pth",
            "idx_url": hf_url("rvc-big-ru-voice-pack/Зайчик/polina_v3/polina_kris.index"),
            "idx_file": TEMP_DIR / "polina.index",
            "sr": 48000,
            "pitch": 12,
            "index_rate": 0.45,
            "protect": 0.38,
            "target_f0_hz": 250.0,
            "avatar": "assets/avatar_03_polina.png",
        },
        {
            "id": "04_olyasha_natural",
            "name": "Оляша — Натуральная",
            "desc": "Максимально живой повседневный голос (RU 40 кГц)",
            "pth_url": hf_url("rvc-big-ru-voice-pack/Стримеры и блогеры/Оляша/olyashaa.pth"),
            "pth_file": TEMP_DIR / "olyasha.pth",
            "idx_url": hf_url("rvc-big-ru-voice-pack/Стримеры и блогеры/Оляша/added_IVF728_Flat_nprobe_1_olyashaa_v2.index"),
            "idx_file": TEMP_DIR / "olyasha.index",
            "sr": 40000,
            "pitch": 12,
            "index_rate": 0.48,
            "protect": 0.35,
            "target_f0_hz": 225.0,
            "avatar": "assets/avatar_04_olyasha.png",
        },
        {
            "id": "05_eva_playful",
            "name": "Ева — Игривая",
            "desc": "Выразительный разговорный тембр (RU 40 кГц, 76k)",
            "pth_url": hf_url("rvc-big-ru-voice-pack/Известные люди/Ева Эльфи/EvaElfie.pth"),
            "pth_file": TEMP_DIR / "eva.pth",
            "idx_url": hf_url("rvc-big-ru-voice-pack/Известные люди/Ева Эльфи/added_IVF1970_Flat_nprobe_1_EvaElfie_v2.index"),
            "idx_file": TEMP_DIR / "eva.index",
            "sr": 40000,
            "pitch": 12,
            "index_rate": 0.45,
            "protect": 0.35,
            "target_f0_hz": 220.0,
            "avatar": "assets/avatar_05_eva.png",
        },
    ]

    for v in voices:
        out_dir = VOICES_DIR / v["id"]
        onnx_f = out_dir / "model.onnx"
        vidx_f = out_dir / "model.vidx"
        meta_f = out_dir / "voice.json"
        if not args.force and onnx_f.exists() and vidx_f.exists() and onnx_f.stat().st_size > 10_000_000:
            meta = {
                "name": v["name"],
                "description": v["desc"],
                "sample_rate": v["sr"],
                "default_pitch": v["pitch"],
                "default_index_rate": v["index_rate"],
                "default_protect": v["protect"],
                "target_f0_hz": v["target_f0_hz"],
                "avatar": v["avatar"],
                "model_file": "model.onnx",
                "index_file": "model.vidx",
                "n_speakers": 1,
            }
            if meta_f.exists():
                old = json.loads(meta_f.read_text(encoding="utf-8"))
                meta["sample_rate"] = old.get("sample_rate", meta["sample_rate"])
                meta["n_speakers"] = old.get("n_speakers", 1)
            meta_f.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[skip] {v['id']} already exported; updated voice.json", flush=True)
            continue

        download_file(v["pth_url"], v["pth_file"])
        download_file(v["idx_url"], v["idx_file"])
        export_voice(
            v["pth_file"],
            v["idx_file"],
            out_dir,
            v["name"],
            v["desc"],
            default_pitch=v["pitch"],
            default_index_rate=v["index_rate"],
            default_protect=v["protect"],
            target_f0_hz=v["target_f0_hz"],
            avatar=v["avatar"],
        )


if __name__ == "__main__":
    main()
