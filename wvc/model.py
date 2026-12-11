"""WhisperVC (CN) inference graph rebuilt from the released safetensors key layout.

Uncertain choices are exposed in `Opts` so they can be checked against the official demo outputs.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Opts:
    adapter_residual: bool = False      # whisper feats: adapter(x) vs x + adapter(x)
    adapter_act: str = "gelu"
    aligner_heads: int = 8
    aligner_pos: str = "none"           # none | abs (sinusoidal added after input_proj)
    aligner_act: str = "silu"
    use_aligner: bool = True            # whisper path: D(E_w(C))
    norm_where: str = "after_align"     # instance norm: after_align | before_align | none
    up_act: str = "relu"
    spk_into_coarse: bool = False       # add 256-d speaker emb to FS2 decoder input
    cfm_cond: str = "content"           # mu for CFM: content (upsampling_proj out) | hidden (FS2 out)
    cfm_steps: int = 10
    cfm_temp: float = 1.0
    use_cfm: bool = True


def act_fn(name):
    return {"relu": nn.ReLU(), "gelu": nn.GELU(), "silu": nn.SiLU(), "mish": nn.Mish()}[name]


def sinusoid(n, d):
    pos = torch.arange(n).float()[:, None]
    i = torch.arange(d // 2).float()[None]
    ang = pos / (10000 ** (2 * i / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe


# ---------------- Whisper large-v3 encoder (openai-whisper layout) ----------------
class WAttn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in (self.query(x), self.key(x), self.value(x)))
        o = F.scaled_dot_product_attention(q, k, v)
        return self.out(o.transpose(1, 2).reshape(B, T, D))


class WBlock(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.attn = WAttn(d, h)
        self.attn_ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.mlp_ln = nn.LayerNorm(d)

    def forward(self, x):
        x = x + self.attn(self.attn_ln(x))
        return x + self.mlp(self.mlp_ln(x))


class WhisperEncoder(nn.Module):
    def __init__(self, n_mels=128, d=1280, h=20, n_layer=32, n_ctx=1500):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, d, 3, padding=1)
        self.conv2 = nn.Conv1d(d, d, 3, stride=2, padding=1)
        self.register_buffer("positional_embedding", torch.zeros(n_ctx, d))
        self.blocks = nn.ModuleList([WBlock(d, h) for _ in range(n_layer)])
        self.ln_post = nn.LayerNorm(d)

    def forward(self, mel):  # (B, 128, 3000)
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x)).permute(0, 2, 1)
        x = x + self.positional_embedding[: x.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.ln_post(x)


_WMEL = None


def whisper_logmel(wav16k: np.ndarray) -> torch.Tensor:
    """openai-whisper log_mel_spectrogram (128 bins), padded to 30 s -> (128, 3000)"""
    global _WMEL
    import librosa
    if _WMEL is None:
        _WMEL = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=128)).float()
    a = torch.from_numpy(wav16k).float()
    a = F.pad(a, (0, 480000))
    st = torch.stft(a, 400, 160, window=torch.hann_window(400), return_complex=True)
    mag = st[..., :-1].abs() ** 2
    m = torch.clamp(_WMEL @ mag, min=1e-10).log10()
    m = torch.maximum(m, m.max() - 8.0)
    m = (m + 4.0) / 4.0
    return m[:, :3000]


# ---------------- Conformer (aligner) ----------------
class FFN(nn.Module):
    def __init__(self, d, act):
        super().__init__()
        self.w1 = nn.Linear(d, 4 * d)
        self.w2 = nn.Linear(4 * d, d)
        self.act = act_fn(act)

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))


class MHSA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = (p(x).view(B, T, self.h, -1).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        o = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(o.transpose(1, 2).reshape(B, T, D))


class ConvModule(nn.Module):
    def __init__(self, d, k=15):
        super().__init__()
        self.pw_conv1 = nn.Conv1d(d, 2 * d, 1)
        self.dw_conv = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.pw_conv2 = nn.Conv1d(d, d, 1)

    def forward(self, x):  # (B,T,D)
        x = x.transpose(1, 2)
        x = F.glu(self.pw_conv1(x), dim=1)
        x = F.silu(self.bn(self.dw_conv(x)))
        return self.pw_conv2(x).transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, d, h, act):
        super().__init__()
        self.ffn1 = FFN(d, act)
        self.ffn2 = FFN(d, act)
        self.mhsa = MHSA(d, h)
        self.conv = ConvModule(d)
        self.ln_ffn1 = nn.LayerNorm(d)
        self.ln_mhsa = nn.LayerNorm(d)
        self.ln_conv = nn.LayerNorm(d)
        self.ln_ffn2 = nn.LayerNorm(d)
        self.ln_final = nn.LayerNorm(d)

    def forward(self, x):
        x = x + 0.5 * self.ffn1(self.ln_ffn1(x))
        x = x + self.mhsa(self.ln_mhsa(x))
        x = x + self.conv(self.ln_conv(x))
        x = x + 0.5 * self.ffn2(self.ln_ffn2(x))
        return self.ln_final(x)


class ConformerStack(nn.Module):
    def __init__(self, d_in, d, d_out, n, h, act, pos, out_name):
        super().__init__()
        self.input_proj = nn.Linear(d_in, d)
        self.blocks = nn.ModuleList([ConformerBlock(d, h, act) for _ in range(n)])
        setattr(self, out_name, nn.Linear(d, d_out))
        self.out_name = out_name
        self.pos = pos

    def forward(self, x):
        x = self.input_proj(x)
        if self.pos == "abs":
            x = x + sinusoid(x.shape[1], x.shape[2]).to(x)
        for b in self.blocks:
            x = b(x)
        return getattr(self, self.out_name)(x)


class Aligner(nn.Module):
    def __init__(self, o: Opts):
        super().__init__()
        self.encoder_av = ConformerStack(1280, 512, 256, 4, o.aligner_heads, o.aligner_act, o.aligner_pos, "mu_proj")
        self.decoder = ConformerStack(256, 512, 1280, 4, o.aligner_heads, o.aligner_act, o.aligner_pos, "output_proj")

    def forward(self, c):
        return self.decoder(self.encoder_av(c))


# ---------------- FastSpeech2 decoder (ming024 layout) ----------------
class FS2MHA(nn.Module):
    def __init__(self, d=256, h=2):
        super().__init__()
        self.h, self.dk = h, d // h
        self.w_qs = nn.Linear(d, d)
        self.w_ks = nn.Linear(d, d)
        self.w_vs = nn.Linear(d, d)
        self.layer_norm = nn.LayerNorm(d)
        self.fc = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = (p(x).view(B, T, self.h, self.dk).transpose(1, 2) for p in (self.w_qs, self.w_ks, self.w_vs))
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        return self.layer_norm(self.fc(o) + x)


class FS2FFN(nn.Module):
    def __init__(self, d=256, di=1024, k=9):
        super().__init__()
        self.w_1 = nn.Conv1d(d, di, k, padding=k // 2)
        self.w_2 = nn.Conv1d(di, d, 1)
        self.layer_norm = nn.LayerNorm(d)

    def forward(self, x):
        o = self.w_2(F.relu(self.w_1(x.transpose(1, 2)))).transpose(1, 2)
        return self.layer_norm(o + x)


class FFTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.slf_attn = FS2MHA()
        self.pos_ffn = FS2FFN()

    def forward(self, x):
        return self.pos_ffn(self.slf_attn(x))


class FS2Decoder(nn.Module):
    def __init__(self, n_layers=6):
        super().__init__()
        self.position_enc = nn.Parameter(torch.zeros(1, 5001, 256), requires_grad=False)
        self.layer_stack = nn.ModuleList([FFTBlock() for _ in range(n_layers)])

    def forward(self, x):
        x = x + self.position_enc[:, : x.shape[1]]
        for l in self.layer_stack:
            x = l(x)
        return x


class MelBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = FS2Decoder()
        self.mel_linear = nn.Linear(256, 80)

    def forward(self, x):
        h = self.decoder(x)
        return self.mel_linear(h), h


# ---------------- Matcha-TTS style CFM estimator ----------------
class SnakeBeta(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.proj = nn.Linear(din, dout)
        self.alpha = nn.Parameter(torch.zeros(dout))  # log-scale (alpha_logscale=True in Matcha)
        self.beta = nn.Parameter(torch.zeros(dout))

    def forward(self, x):
        x = self.proj(x)
        a, b = torch.exp(self.alpha), torch.exp(self.beta)
        return x + (1.0 / (b + 1e-9)) * torch.sin(x * a) ** 2


class FeedForward(nn.Module):
    def __init__(self, d, mult=4):
        super().__init__()
        self.net = nn.ModuleList([SnakeBeta(d, d * mult), nn.Dropout(0.0), nn.Linear(d * mult, d)])

    def forward(self, x):
        for m in self.net:
            x = m(x)
        return x


class Attn(nn.Module):
    def __init__(self, d, heads=2, dh=64):
        super().__init__()
        self.h = heads
        inner = heads * dh
        self.to_q = nn.Linear(d, inner, bias=False)
        self.to_k = nn.Linear(d, inner, bias=False)
        self.to_v = nn.Linear(d, inner, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(inner, d), nn.Dropout(0.0)])

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = (p(x).view(B, T, self.h, -1).transpose(1, 2) for p in (self.to_q, self.to_k, self.to_v))
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, -1)
        return self.to_out[0](o)


class BasicTransformerBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn1 = Attn(d)
        self.norm3 = nn.LayerNorm(d)
        self.ff = FeedForward(d)

    def forward(self, x):
        x = x + self.attn1(self.norm1(x))
        return x + self.ff(self.norm3(x))


class Block1D(nn.Module):
    def __init__(self, din, dout, groups=8):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(din, dout, 3, padding=1), nn.GroupNorm(groups, dout), nn.Mish())

    def forward(self, x, mask):
        return self.block(x * mask) * mask


class ResnetBlock1D(nn.Module):
    def __init__(self, din, dout, tdim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Mish(), nn.Linear(tdim, dout))
        self.block1 = Block1D(din, dout)
        self.block2 = Block1D(dout, dout)
        self.res_conv = nn.Conv1d(din, dout, 1)

    def forward(self, x, mask, t):
        h = self.block1(x, mask) + self.mlp(t).unsqueeze(-1)
        h = self.block2(h, mask)
        return h + self.res_conv(x * mask)


class Downsample1D(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv1d(c, c, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Upsample1D(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.ConvTranspose1d(c, c, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)


class TimestepEmbedding(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.linear_1 = nn.Linear(din, dout)
        self.linear_2 = nn.Linear(dout, dout)

    def forward(self, x):
        return self.linear_2(F.silu(self.linear_1(x)))


def sin_pos_emb(t, dim, scale=1000):
    half = dim // 2
    emb = math.log(10000) / (half - 1)
    emb = torch.exp(torch.arange(half, device=t.device).float() * -emb)
    emb = scale * t.unsqueeze(1) * emb.unsqueeze(0)
    return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Estimator(nn.Module):
    def __init__(self, in_ch=592, out_ch=80, ch=(256, 256), n_mid=2):
        super().__init__()
        self.in_ch = in_ch
        tdim = ch[0] * 4
        self.time_mlp = TimestepEmbedding(in_ch, tdim)
        self.down_blocks = nn.ModuleList()
        c_out = in_ch
        for i in range(len(ch)):
            c_in, c_out = c_out, ch[i]
            last = i == len(ch) - 1
            self.down_blocks.append(nn.ModuleList([
                ResnetBlock1D(c_in, c_out, tdim),
                nn.ModuleList([BasicTransformerBlock(c_out)]),
                Downsample1D(c_out) if not last else nn.Conv1d(c_out, c_out, 3, padding=1)]))
        self.mid_blocks = nn.ModuleList([nn.ModuleList([
            ResnetBlock1D(ch[-1], ch[-1], tdim), nn.ModuleList([BasicTransformerBlock(ch[-1])])]) for _ in range(n_mid)])
        rch = ch[::-1] + (ch[0],)
        self.up_blocks = nn.ModuleList()
        for i in range(len(rch) - 1):
            last = i == len(rch) - 2
            self.up_blocks.append(nn.ModuleList([
                ResnetBlock1D(2 * rch[i], rch[i + 1], tdim),
                nn.ModuleList([BasicTransformerBlock(rch[i + 1])]),
                Upsample1D(rch[i + 1]) if not last else nn.Conv1d(rch[i + 1], rch[i + 1], 3, padding=1)]))
        self.final_block = Block1D(ch[0], ch[0])
        self.final_proj = nn.Conv1d(ch[0], out_ch, 1)

    def forward(self, x, mask, mu, t, spks):
        t = self.time_mlp(sin_pos_emb(t, self.in_ch))
        x = torch.cat([x, mu, spks.unsqueeze(-1).expand(-1, -1, x.shape[-1])], dim=1)
        hiddens, masks = [], [mask]
        for resnet, tfs, down in self.down_blocks:
            m = masks[-1]
            x = resnet(x, m, t)
            x = x.transpose(1, 2)
            for tf in tfs:
                x = tf(x)
            x = x.transpose(1, 2)
            hiddens.append(x)
            x = down(x * m)
            masks.append(m[:, :, ::2])
        masks = masks[:-1]
        m = masks[-1]
        for resnet, tfs in self.mid_blocks:
            x = resnet(x, m, t)
            x = x.transpose(1, 2)
            for tf in tfs:
                x = tf(x)
            x = x.transpose(1, 2)
        for resnet, tfs, up in self.up_blocks:
            m = masks.pop()
            skip = hiddens.pop()
            x = resnet(torch.cat([x[:, :, : skip.shape[-1]], skip], dim=1), m, t)
            x = x.transpose(1, 2)
            for tf in tfs:
                x = tf(x)
            x = x.transpose(1, 2)
            x = up(x * m)
        x = self.final_block(x, mask)
        return self.final_proj(x * mask) * mask


class CFM(nn.Module):
    def __init__(self):
        super().__init__()
        self.estimator = Estimator()

    @torch.no_grad()
    def forward(self, mu, spks, steps=10, temp=1.0, seed=0):
        g = torch.Generator().manual_seed(seed)
        T = mu.shape[-1]
        x = torch.randn(mu.shape[0], 80, T, generator=g) * temp
        mask = torch.ones(mu.shape[0], 1, T)
        ts = torch.linspace(0, 1, steps + 1)
        for i in range(steps):
            t, dt = ts[i], ts[i + 1] - ts[i]
            x = x + dt * self.estimator(x, mask, mu, t.expand(mu.shape[0]), spks)
        return x


# ---------------- HiFi-GAN V1 ----------------
LRELU = 0.1


class ResBlock1(nn.Module):
    def __init__(self, ch, k, d=(1, 3, 5)):
        super().__init__()
        wn = nn.utils.weight_norm
        self.convs1 = nn.ModuleList([wn(nn.Conv1d(ch, ch, k, 1, dilation=di, padding=(k * di - di) // 2)) for di in d])
        self.convs2 = nn.ModuleList([wn(nn.Conv1d(ch, ch, k, 1, padding=(k - 1) // 2)) for _ in d])

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = c2(F.leaky_relu(c1(F.leaky_relu(x, LRELU)), LRELU))
            x = xt + x
        return x


class HiFiGAN(nn.Module):
    def __init__(self, rates=(8, 8, 2, 2), ks=(16, 16, 4, 4), init_ch=512, rb_ks=(3, 7, 11)):
        super().__init__()
        wn = nn.utils.weight_norm
        self.num_kernels = len(rb_ks)
        self.conv_pre = wn(nn.Conv1d(80, init_ch, 7, 1, padding=3))
        self.ups = nn.ModuleList([wn(nn.ConvTranspose1d(init_ch // 2 ** i, init_ch // 2 ** (i + 1), k, u, padding=(k - u) // 2))
                                  for i, (u, k) in enumerate(zip(rates, ks))])
        self.resblocks = nn.ModuleList()
        for i in range(len(rates)):
            ch = init_ch // 2 ** (i + 1)
            for k in rb_ks:
                self.resblocks.append(ResBlock1(ch, k))
        self.conv_post = wn(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def forward(self, x):
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, LRELU))
            xs = sum(self.resblocks[i * self.num_kernels + j](x) for j in range(self.num_kernels))
            x = xs / self.num_kernels
        return torch.tanh(self.conv_post(F.leaky_relu(x)))


# ---------------- full model ----------------
class Stage2(nn.Module):
    def __init__(self, o: Opts):
        super().__init__()
        self.aligner = Aligner(o)
        self.content_instance_norm = nn.InstanceNorm1d(1280, affine=True)
        self.upsampling_proj = nn.Sequential(nn.Conv1d(1280, 1024, 5, padding=2), act_fn(o.up_act), nn.Conv1d(1024, 256, 3, padding=1))
        self.mel_base_generator = MelBase()
        self.decoder = CFM()


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1280, 256), nn.ReLU(), nn.Dropout(0.0), nn.Linear(256, 1))


class WhisperFlamingo(nn.Module):
    def __init__(self, o: Opts):
        super().__init__()
        self.encoder = WhisperEncoder()
        self.adapter_align = nn.Sequential(nn.Linear(1280, 1280), act_fn(o.adapter_act), nn.Linear(1280, 1280))


class WhisperVC(nn.Module):
    SR_OUT = 22050
    HOP = 256

    def __init__(self, o: Opts = None):
        super().__init__()
        self.o = o or Opts()
        self.whisper_flamingo = WhisperFlamingo(self.o)
        self.gate = Gate()
        self.stage2 = Stage2(self.o)
        self.hifigan = HiFiGAN()

    def load(self, path):
        from safetensors.torch import load_file
        sd = load_file(path)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        return missing, unexpected

    @torch.no_grad()
    def encode(self, wav16k: np.ndarray) -> torch.Tensor:
        """-> raw whisper encoder output trimmed to true length (1, T50, 1280)"""
        mel = whisper_logmel(wav16k).unsqueeze(0)
        h = self.whisper_flamingo.encoder(mel)
        n = min(1500, int(math.ceil(len(wav16k) / 320)))
        return h[:, :n]

    @torch.no_grad()
    def gate_prob(self, enc):
        return torch.sigmoid(self.gate.net(enc).mean()).item()

    @torch.no_grad()
    def coarse(self, enc, n_mel, spk):
        o, s2 = self.o, self.stage2
        a = self.whisper_flamingo.adapter_align(enc)
        c = enc + a if o.adapter_residual else a
        if o.norm_where == "before_align":
            c = s2.content_instance_norm(c.transpose(1, 2)).transpose(1, 2)
        if o.use_aligner:
            c = s2.aligner(c)
        c = c.transpose(1, 2)  # (B,1280,T)
        if o.norm_where == "after_align":
            c = s2.content_instance_norm(c)
        c = F.interpolate(c, size=n_mel, mode="linear", align_corners=False)
        cont = s2.upsampling_proj(c)  # (B,256,Tm)
        x = cont.transpose(1, 2)
        if o.spk_into_coarse:
            x = x + spk.view(1, 1, -1)
        mc, h = s2.mel_base_generator(x)
        return mc.transpose(1, 2), cont, h.transpose(1, 2)

    @torch.no_grad()
    def convert(self, wav16k: np.ndarray, spk: torch.Tensor, enc=None, seed=0):
        o = self.o
        if enc is None:
            enc = self.encode(wav16k)
        n_mel = int(math.ceil(len(wav16k) * self.SR_OUT / 16000 / self.HOP))
        mc, cont, h = self.coarse(enc, n_mel, spk)
        mel = mc
        if o.use_cfm:
            mu = cont if o.cfm_cond == "content" else h
            r = self.stage2.decoder(mu, spk.view(1, -1), o.cfm_steps, o.cfm_temp, seed)
            mel = mc + r
        wav = self.hifigan(mel)[0, 0].numpy()
        return wav, mel, mc
