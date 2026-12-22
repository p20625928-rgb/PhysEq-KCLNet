"""
Additional baseline, ablation, and constant-perturbation model definitions
for PhysEq-KCLNet reproducibility (100% state_dict compatible with released weights).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from models_v2 import MultiScaleResNet1D, grad_reverse
from models_v3 import (
    ClarkePolarCircularStream,
    CompactTimeEncoder1D,
    CosineClassifier,
    MorphWienerDenoiser,
    PhysEqKCLNet,
    SEBlock1D,
    apply_c3z2_wave_transform,
    apply_single_c3z2,
    build_c3z2_class_permutations,
    build_time_ipen_kcl_fields,
)


# ------------------------------------------------------------------------------
# 1. PatchTST (Nie et al., ICLR 2023) - Parameter-Matched Multichannel Baseline
# ------------------------------------------------------------------------------
class PatchTSTClassifier(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        seq_len: int = 256,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 3,
        dim_ff: int = 224,
        dropout: float = 0.1,
        num_classes: int = 28,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_patches = (seq_len - patch_len) // stride + 1
        self.num_tokens = self.num_patches + 1

        self.patch_embed = nn.Conv1d(in_ch, d_model, kernel_size=patch_len, stride=stride)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor):
        tok = self.patch_embed(x).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        h = self.emb_drop(torch.cat([cls, tok], dim=1) + self.pos_embed)
        h = self.norm(self.encoder(h))
        feat = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=-1)
        return self.head(feat), feat


# ------------------------------------------------------------------------------
# 2. DMDGN (Fan et al., IEEE TIE 2024) & Controlled Fair Baseline DANN+GN+Sym
# ------------------------------------------------------------------------------
class DMDGNBaseline(nn.Module):
    def __init__(self, num_classes: int = 28, num_domains: int = 3):
        super().__init__()
        self.backbone = MultiScaleResNet1D(num_classes=num_classes, in_ch=3, feat_dim=128, use_mixstyle=True)
        self.domain_disc = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(64, num_domains)
        )

    def forward(self, x: torch.Tensor, grl_alpha: float = 0.0):
        f = self.backbone.extract_feat(x)
        return self.backbone.classifier(f), f, self.domain_disc(grad_reverse(f, grl_alpha))


class GNMultiScaleBackbone(nn.Module):
    def __init__(self, num_classes: int = 28, in_ch: int = 3, feat_dim: int = 128):
        super().__init__()
        cb = 12
        self.b1 = nn.Conv1d(in_ch, cb, 3, stride=2, padding=1, bias=False)
        self.b2 = nn.Conv1d(in_ch, cb, 7, stride=2, padding=3, bias=False)
        self.b3 = nn.Conv1d(in_ch, cb, 15, stride=2, padding=7, bias=False)
        self.b4 = nn.Conv1d(in_ch, cb, 31, stride=2, padding=15, bias=False)
        self.gn0 = nn.GroupNorm(8, 48)

        def gn_block(ic, oc, k, st):
            pad = k // 2
            g = 8 if oc % 8 == 0 else 4
            return nn.ModuleDict({
                "c1": nn.Conv1d(ic, oc, k, stride=st, padding=pad, bias=False),
                "n1": nn.GroupNorm(g, oc),
                "c2": nn.Conv1d(oc, oc, k, stride=1, padding=pad, bias=False),
                "n2": nn.GroupNorm(g, oc),
                "se": SEBlock1D(oc),
                "sc": nn.Sequential(nn.Conv1d(ic, oc, 1, stride=st, bias=False), nn.GroupNorm(g, oc))
                if (st != 1 or ic != oc) else nn.Identity(),
            })

        self.l1 = gn_block(48, 64, 5, 2)
        self.l2 = gn_block(64, 96, 5, 2)
        self.l3 = gn_block(96, 128, 3, 2)
        self.proj = nn.Sequential(nn.Linear(256, feat_dim), nn.LayerNorm(feat_dim), nn.GELU())
        self.classifier = nn.Linear(feat_dim, num_classes)

    def _run_blk(self, b, x):
        h = F.gelu(b["n1"](b["c1"](x)))
        h = b["se"](b["n2"](b["c2"](h)))
        return F.gelu(h + b["sc"](x))

    def extract_feat(self, x):
        h = F.gelu(self.gn0(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)))
        h = self._run_blk(self.l3, self._run_blk(self.l2, self._run_blk(self.l1, h)))
        gap = F.adaptive_avg_pool1d(h, 1).flatten(1)
        gmp = F.adaptive_max_pool1d(h, 1).flatten(1)
        return self.proj(torch.cat([gap, gmp], dim=1))


class DANNGNSymNet(nn.Module):
    def __init__(self, num_classes: int = 28, num_domains: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer("c3z2_perm", build_c3z2_class_permutations())
        self.backbone = GNMultiScaleBackbone(num_classes=num_classes, in_ch=3, feat_dim=128)
        self.domain_disc = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, num_domains)
        )

    def forward(self, x: torch.Tensor, grl_alpha: float = 0.0):
        B = x.size(0)
        if self.training:
            g1 = int(torch.randint(0, 6, (1,)).item())
            g2 = (g1 + int(torch.randint(1, 6, (1,)).item())) % 6
            xp = torch.cat([apply_single_c3z2(x, g1), apply_single_c3z2(x, g2)], dim=0)
            fp = self.backbone.extract_feat(xp)
            lp = self.backbone.classifier(fp)
            l1 = lp[:B].index_select(1, self.c3z2_perm[g1])
            l2 = lp[B:].index_select(1, self.c3z2_perm[g2])
            logits = 0.5 * (l1 + l2)
            p1, p2 = F.log_softmax(l1, dim=1), F.log_softmax(l2, dim=1)
            eq_kl = 0.5 * (F.kl_div(p1, p2.exp(), reduction="batchmean") + F.kl_div(p2, p1.exp(), reduction="batchmean"))
            d_log = self.domain_disc(grad_reverse(fp[:B], grl_alpha))
            return logits, fp[:B], d_log, eq_kl
        xg = apply_c3z2_wave_transform(x)
        fg = self.backbone.extract_feat(xg)
        lg = self.backbone.classifier(fg).view(6, B, self.num_classes)
        aligned = [lg[g].index_select(1, self.c3z2_perm[g]) for g in range(6)]
        logits = torch.stack(aligned, dim=0).mean(dim=0)
        return logits, fg[:B], None, x.new_tensor(0.0)


# ------------------------------------------------------------------------------
# 3. Ablation Variants (Table 5)
# ------------------------------------------------------------------------------
def replace_gn_with_bn(module: nn.Module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.GroupNorm):
            setattr(module, name, nn.BatchNorm1d(child.num_channels))
        else:
            replace_gn_with_bn(child)


class PhysEqAblationVariant(PhysEqKCLNet):
    def __init__(self, mode: str = "wo_ipen", num_classes: int = 28, num_domains: int = 3):
        use_denoise = (mode != "wo_denoise")
        super().__init__(
            num_classes=num_classes,
            num_domains=num_domains,
            seq_len=256,
            use_despike=use_denoise,
            use_wiener=use_denoise,
            use_kcl_cf=True,
            use_polar=True,
            use_equivariant=True,
        )
        self.abl_mode = mode
        if mode == "bn":
            replace_gn_with_bn(self.time_encoder)
            replace_gn_with_bn(self.polar_stream)
        elif mode == "wo_kclgate_only":
            del self.kcl_mlp
            del self.film
            del self.kcl_gate_fc
            del self.sensor_aux_head

    def _forward_core(self, xc: torch.Tensor):
        if self.abl_mode == "wo_ipen":
            ia, ib, ic = xc[:, 0:1, :], xc[:, 1:2, :], xc[:, 2:3, :]
            i0 = (ia + ib + ic) / 1.7320508
            i0_lp = F.avg_pool1d(F.pad(i0, (12, 12), mode="replicate"), kernel_size=25, stride=1)
            i0_ac = i0 - i0_lp
            xs_raw = F.avg_pool1d(F.pad(xc, (3, 3), mode="replicate"), kernel_size=7, stride=1)
            dx = torch.zeros_like(xs_raw)
            dx[:, :, 1:-1] = (xs_raw[:, :, 2:] - xs_raw[:, :, :-2]) * 4.0
            dx[:, :, 0] = (xs_raw[:, :, 1] - xs_raw[:, :, 0]) * 4.0
            dx[:, :, -1] = (xs_raw[:, :, -1] - xs_raw[:, :, -2]) * 4.0
            phys_field = torch.cat([xc, xc, dx, i0, i0_lp, i0_ac], dim=1)
            _, kcl_desc, _, _ = build_time_ipen_kcl_fields(xc, use_kcl_cf=True)
            h_time = self.time_encoder(phys_field)
            h_polar = self.polar_stream(xc, xc, i0_lp)
            h_cat = torch.cat([h_time, h_polar], dim=1)
            z_f = self.fault_head(h_cat)
            z_d = self.domain_head(h_cat)
            k_emb = self.kcl_mlp(kcl_desc)
            gamma, beta = self.film(k_emb).chunk(2, dim=1)
            z_f_mod = z_f * (1.0 + 0.35 * torch.tanh(gamma)) + 0.35 * beta
            base_logits = self.classifier(z_f_mod)
            gate_in = torch.cat([k_emb, z_f_mod], dim=1)
            kcl_logit = self.kcl_gate_fc(gate_in)
            sens_delta = self.sensor_aux_head(gate_in)
            logits = base_logits + torch.cat([
                -0.65 * kcl_logit.expand(-1, 22),
                +0.65 * kcl_logit.expand(-1, 6) + 0.85 * sens_delta,
            ], dim=1)
            return logits, z_f_mod, z_d, kcl_logit.squeeze(-1)

        if self.abl_mode == "wo_kclgate_only":
            phys_field, _, x_ipen, i0_lp = build_time_ipen_kcl_fields(xc, use_kcl_cf=True)
            h_time = self.time_encoder(phys_field)
            h_polar = self.polar_stream(xc, x_ipen, i0_lp)
            h_cat = torch.cat([h_time, h_polar], dim=1)
            z_f = self.fault_head(h_cat)
            z_d = self.domain_head(h_cat)
            return self.classifier(z_f), z_f, z_d, None

        return super()._forward_core(xc)


class ClarkePolarNoI0Stream(nn.Module):
    def __init__(self, n_bins: int = 36, out_dim: int = 72):
        super().__init__()
        self.n_bins = n_bins
        centers = torch.linspace(-math.pi, math.pi, n_bins + 1)[:-1] + (math.pi / n_bins)
        self.register_buffer("centers", centers.view(1, 1, n_bins))
        self.kappa = 18.0
        self.net = nn.Sequential(
            nn.Conv1d(6, 32, kernel_size=5, stride=1, padding=2, padding_mode="circular", bias=False),
            nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2, padding_mode="circular", bias=False),
            nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1, padding_mode="circular", bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=1, padding_mode="circular", bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (n_bins // 4), out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x_ipen: torch.Tensor) -> torch.Tensor:
        xs = F.avg_pool1d(F.pad(x_ipen, (4, 4), mode="replicate"), kernel_size=9, stride=1)
        ia, ib, ic = xs[:, 0, :], xs[:, 1, :], xs[:, 2, :]
        ial = (2.0 / 3.0) * (ia - 0.5 * ib - 0.5 * ic)
        ibe = (1.0 / 1.7320508) * (ib - ic)
        r = torch.sqrt(ial ** 2 + ibe ** 2 + 1e-6)
        theta = torch.atan2(ibe, ial)
        diff = theta.unsqueeze(-1) - self.centers
        r_gate = torch.clamp(r / 0.25, 0.0, 1.0).unsqueeze(-1)
        W = torch.softmax(self.kappa * torch.cos(diff), dim=-1) * r_gate
        w_sum = W.sum(dim=1, keepdim=True) + 1e-5
        L = x_ipen.size(-1)
        occ = (W.sum(dim=1) * (self.n_bins / float(L))).unsqueeze(1)
        r_prof = torch.bmm(r.unsqueeze(1), W) / w_sum
        i_prof = torch.bmm(xs, W) / w_sum
        zero_dwell = (r < 0.15).float().mean(dim=-1, keepdim=True).unsqueeze(-1).expand(-1, 1, self.n_bins)
        return self.head(self.net(torch.cat([occ, r_prof, i_prof, zero_dwell], dim=1)))


class PhysEqNoI0Net(nn.Module):
    def __init__(self, num_classes: int = 28, num_domains: int = 3, seq_len: int = 256,
                 f_dim: int = 96, d_dim: int = 32, strip_input_i0: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.strip_input_i0 = strip_input_i0
        self.register_buffer("c3z2_perm", build_c3z2_class_permutations())
        self.denoiser = MorphWienerDenoiser(seq_len=seq_len, use_despike=True, use_wiener=True)
        self.time_encoder = CompactTimeEncoder1D(in_ch=9, feat_dim=96)
        self.polar_stream = ClarkePolarNoI0Stream(n_bins=36, out_dim=72)
        self.fault_head = nn.Sequential(nn.Linear(168, f_dim), nn.LayerNorm(f_dim), nn.GELU())
        self.domain_head = nn.Sequential(nn.Linear(168, d_dim), nn.LayerNorm(d_dim), nn.GELU())
        self.classifier = CosineClassifier(f_dim, num_classes)
        self.domain_classifier = nn.Linear(d_dim, max(num_domains, 2))
        self.con_proj = nn.Sequential(nn.Linear(f_dim, f_dim), nn.GELU(), nn.Linear(f_dim, 64))

    def _forward_core(self, xc: torch.Tensor):
        ia, ib, ic = xc[:, 0:1, :], xc[:, 1:2, :], xc[:, 2:3, :]
        i_alpha = (2.0 / 3.0) * (ia - 0.5 * ib - 0.5 * ic)
        i_beta = (1.0 / 1.7320508) * (ib - ic)
        loc_mag2 = F.avg_pool1d(F.pad(i_alpha ** 2 + i_beta ** 2, (15, 15), mode="replicate"), kernel_size=31, stride=1)
        x_ipen = xc / torch.sqrt(loc_mag2 + 0.12)
        xs_ipen = F.avg_pool1d(F.pad(x_ipen, (3, 3), mode="replicate"), kernel_size=7, stride=1)
        dx = torch.zeros_like(xs_ipen)
        dx[:, :, 1:-1] = (xs_ipen[:, :, 2:] - xs_ipen[:, :, :-2]) * 4.0
        dx[:, :, 0] = (xs_ipen[:, :, 1] - xs_ipen[:, :, 0]) * 4.0
        dx[:, :, -1] = (xs_ipen[:, :, -1] - xs_ipen[:, :, -2]) * 4.0
        h_time = self.time_encoder(torch.cat([xc, x_ipen, dx], dim=1))
        h_polar = self.polar_stream(x_ipen)
        h_cat = torch.cat([h_time, h_polar], dim=1)
        z_f = self.fault_head(h_cat)
        z_d = self.domain_head(h_cat)
        return self.classifier(z_f), z_f, z_d

    def forward(self, x: torch.Tensor):
        B = x.size(0)
        if self.strip_input_i0:
            x = x - x.mean(dim=1, keepdim=True)
        xc = self.denoiser(x)
        xc_grp = apply_c3z2_wave_transform(xc)
        logits_grp, zf_grp, zd_grp = self._forward_core(xc_grp)
        logits_grp = logits_grp.view(6, B, self.num_classes)
        aligned = [logits_grp[g].index_select(dim=1, index=self.c3z2_perm[g]) for g in range(6)]
        logits = torch.stack(aligned, dim=0).mean(dim=0)
        return logits, zf_grp[:B], zd_grp[:B], self.domain_classifier(zd_grp[:B]), F.normalize(self.con_proj(zf_grp[:B]), dim=1), x.new_tensor(0.0)


# ------------------------------------------------------------------------------
# 4. Configurable 27-Constant PhysEq-KCLNet Mirror (Table 9)
# ------------------------------------------------------------------------------
DEFAULT_CONSTS = {
    "f_hf_est": 36, "E_th": 0.018, "s_eta": 18.0, "f_hf": 15.0, "s_hf": 2.5,
    "f_p": 10.0, "s_p": 2.0, "c_p": 0.45, "c_hf": 5.0, "g_max": 0.96,
    "soft_floor": 2.0, "alpha_floor": 0.8,
    "ma_ipen": 31, "eps_ipen": 0.12, "ma_i0lp": 25, "ma_dx": 7, "dx_gain": 4.0,
    "ma_polar": 9, "r_gate": 0.25, "r_dwell": 0.15, "kappa": 18.0,
    "ma_kcl": 9, "eps_ac": 0.05, "eps_cf": 0.10, "alpha_film": 0.35,
    "beta_kcl": 0.65, "beta_sens": 0.85,
}
STAGE_KEYS = {
    "s1": ["f_hf_est", "E_th", "s_eta", "f_hf", "s_hf", "f_p", "s_p", "c_p", "c_hf", "g_max", "soft_floor", "alpha_floor"],
    "s2": ["ma_ipen", "eps_ipen", "ma_i0lp", "ma_dx", "dx_gain", "ma_polar", "r_gate", "r_dwell", "kappa"],
    "s3": ["ma_kcl", "eps_ac", "eps_cf", "alpha_film", "beta_kcl", "beta_sens"],
}
ODD_INT_KEYS = {"ma_ipen", "ma_i0lp", "ma_dx", "ma_polar", "ma_kcl"}


def scale_consts(stages, factor: float) -> dict:
    cfg = dict(DEFAULT_CONSTS)
    for st in stages:
        for k in STAGE_KEYS[st]:
            v1 = DEFAULT_CONSTS[k] * factor
            if k in ODD_INT_KEYS:
                n = max(3, int(round(v1)))
                if n % 2 == 0:
                    n = n + 1 if v1 >= n else max(3, n - 1)
                cfg[k] = n
            elif k == "f_hf_est":
                cfg[k] = max(1, int(round(v1)))
            elif k == "g_max":
                cfg[k] = min(0.99, round(v1, 4))
            else:
                cfg[k] = round(v1, 6)
    return cfg


class MorphWienerParam(nn.Module):
    def __init__(self, seq_len: int = 256, med_k: int = 5, cfg: dict = None):
        super().__init__()
        self.cfg = dict(DEFAULT_CONSTS if cfg is None else cfg)
        self.med_k = med_k
        n_freq = seq_len // 2 + 1
        f_idx = torch.arange(n_freq, dtype=torch.float32)
        self.register_buffer("hf_weight", torch.sigmoid((f_idx - self.cfg["f_hf"]) / self.cfg["s_hf"]).view(1, 1, n_freq))
        self.register_buffer("pass_protect", (1.0 - torch.sigmoid((f_idx - self.cfg["f_p"]) / self.cfg["s_p"])).view(1, 1, n_freq))
        self.wiener_alpha = nn.Parameter(torch.tensor(2.0))
        self.soft_scale = nn.Parameter(torch.tensor(3.5))

    def refresh_buffers(self):
        n_freq = self.hf_weight.shape[-1]
        f_idx = torch.arange(n_freq, dtype=torch.float32, device=self.hf_weight.device)
        self.hf_weight.copy_(torch.sigmoid((f_idx - self.cfg["f_hf"]) / self.cfg["s_hf"]).view(1, 1, n_freq))
        self.pass_protect.copy_((1.0 - torch.sigmoid((f_idx - self.cfg["f_p"]) / self.cfg["s_p"])).view(1, 1, n_freq))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            pad = self.med_k // 2
            xp = F.pad(x, (pad, pad), mode="replicate")
            xm = xp.unfold(dimension=-1, size=self.med_k, step=1).median(dim=-1).values
        s = F.softplus(self.soft_scale) + self.cfg["soft_floor"]
        xm = s * torch.tanh(xm / s)
        Xf = torch.fft.rfft(xm, dim=-1)
        psd = Xf.real ** 2 + Xf.imag ** 2
        hf_psd = psd[:, :, int(self.cfg["f_hf_est"]):]
        noise_var = (hf_psd.reshape(xm.size(0), -1).median(dim=-1).values / 0.693147).view(-1, 1, 1)
        hf_ratio = hf_psd.sum(dim=(1, 2), keepdim=True) / (psd.sum(dim=(1, 2), keepdim=True) + 1e-8)
        noisy_gate = torch.clamp((hf_ratio - self.cfg["E_th"]) * self.cfg["s_eta"], 0.0, 1.0)
        alpha = F.softplus(self.wiener_alpha) + self.cfg["alpha_floor"]
        thresh = alpha * noise_var * (self.cfg["c_p"] * (1.0 - self.pass_protect) + self.cfg["c_hf"] * self.hf_weight)
        gain = (F.relu(psd - thresh) / (psd + 1e-8)) * (1.0 - noisy_gate * self.hf_weight * self.cfg["g_max"])
        return torch.fft.irfft(Xf * gain, n=xm.size(-1), dim=-1)


class ClarkePolarParam(nn.Module):
    def __init__(self, n_bins: int = 36, out_dim: int = 72, cfg: dict = None):
        super().__init__()
        self.cfg = dict(DEFAULT_CONSTS if cfg is None else cfg)
        self.n_bins = n_bins
        centers = torch.linspace(-math.pi, math.pi, n_bins + 1)[:-1] + (math.pi / n_bins)
        self.register_buffer("centers", centers.view(1, 1, n_bins))
        self.net = nn.Sequential(
            nn.Conv1d(7, 32, kernel_size=5, stride=1, padding=2, padding_mode="circular", bias=False),
            nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2, padding_mode="circular", bias=False),
            nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1, padding_mode="circular", bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=1, padding_mode="circular", bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * (n_bins // 4), out_dim), nn.LayerNorm(out_dim), nn.GELU()
        )

    def forward(self, xc: torch.Tensor, x_ipen: torch.Tensor, i0_lp: torch.Tensor) -> torch.Tensor:
        k_p = int(self.cfg["ma_polar"])
        p_p = k_p // 2
        xs = F.avg_pool1d(F.pad(x_ipen, (p_p, p_p), mode="replicate"), kernel_size=k_p, stride=1)
        ia, ib, ic = xs[:, 0, :], xs[:, 1, :], xs[:, 2, :]
        ial = (2.0 / 3.0) * (ia - 0.5 * ib - 0.5 * ic)
        ibe = (1.0 / 1.7320508) * (ib - ic)
        r = torch.sqrt(ial ** 2 + ibe ** 2 + 1e-6)
        theta = torch.atan2(ibe, ial)
        diff = theta.unsqueeze(-1) - self.centers
        r_gate = torch.clamp(r / self.cfg["r_gate"], 0.0, 1.0).unsqueeze(-1)
        W = torch.softmax(self.cfg["kappa"] * torch.cos(diff), dim=-1) * r_gate
        w_sum = W.sum(dim=1, keepdim=True) + 1e-5
        L = xc.size(-1)
        occ = (W.sum(dim=1) * (self.n_bins / float(L))).unsqueeze(1)
        r_prof = torch.bmm(r.unsqueeze(1), W) / w_sum
        i_prof = torch.bmm(xs, W) / w_sum
        i0_prof = torch.bmm(i0_lp, W) / w_sum
        zero_dwell = (r < self.cfg["r_dwell"]).float().mean(dim=-1, keepdim=True).unsqueeze(-1).expand(-1, 1, self.n_bins)
        return self.head(self.net(torch.cat([occ, r_prof, i_prof, i0_prof, zero_dwell], dim=1)))


class PhysEqKCLNetParam(nn.Module):
    def __init__(self, num_classes: int = 28, num_domains: int = 3, seq_len: int = 256, cfg: dict = None):
        super().__init__()
        self.cfg = dict(DEFAULT_CONSTS if cfg is None else cfg)
        self.num_classes = num_classes
        f_dim, d_dim = 96, 32
        self.register_buffer("c3z2_perm", build_c3z2_class_permutations())
        self.denoiser = MorphWienerParam(seq_len=seq_len, med_k=5, cfg=self.cfg)
        self.time_encoder = CompactTimeEncoder1D(in_ch=12, feat_dim=96)
        self.polar_stream = ClarkePolarParam(n_bins=36, out_dim=72, cfg=self.cfg)
        self.fault_head = nn.Sequential(nn.Linear(168, f_dim), nn.LayerNorm(f_dim), nn.GELU())
        self.domain_head = nn.Sequential(nn.Linear(168, d_dim), nn.LayerNorm(d_dim), nn.GELU())
        self.kcl_mlp = nn.Sequential(
            nn.Linear(13, 48), nn.LayerNorm(48), nn.GELU(),
            nn.Linear(48, 48), nn.LayerNorm(48), nn.GELU(),
        )
        self.film = nn.Linear(48, f_dim * 2)
        self.kcl_gate_fc = nn.Linear(48 + f_dim, 1)
        self.sensor_aux_head = nn.Linear(48 + f_dim, 6)
        self.classifier = CosineClassifier(f_dim, num_classes)
        self.domain_classifier = nn.Linear(d_dim, max(num_domains, 2))
        self.con_proj = nn.Sequential(nn.Linear(f_dim, f_dim), nn.GELU(), nn.Linear(f_dim, 64))

    def apply_cfg(self, cfg: dict):
        self.cfg = dict(cfg)
        self.denoiser.cfg = dict(cfg)
        self.denoiser.refresh_buffers()
        self.polar_stream.cfg = dict(cfg)

    def _forward_core(self, xc: torch.Tensor):
        cfg = self.cfg
        ia, ib, ic = xc[:, 0:1, :], xc[:, 1:2, :], xc[:, 2:3, :]
        i_alpha = (2.0 / 3.0) * (ia - 0.5 * ib - 0.5 * ic)
        i_beta = (1.0 / 1.7320508) * (ib - ic)
        k_ip = int(cfg["ma_ipen"]); p_ip = k_ip // 2
        loc_mag2 = F.avg_pool1d(F.pad(i_alpha ** 2 + i_beta ** 2, (p_ip, p_ip), mode="replicate"), kernel_size=k_ip, stride=1)
        x_ipen = xc / torch.sqrt(loc_mag2 + cfg["eps_ipen"])
        i0 = (ia + ib + ic) / 1.7320508
        k_lp = int(cfg["ma_i0lp"]); p_lp = k_lp // 2
        i0_lp = F.avg_pool1d(F.pad(i0, (p_lp, p_lp), mode="replicate"), kernel_size=k_lp, stride=1)
        i0_ac = i0 - i0_lp
        k_dx = int(cfg["ma_dx"]); p_dx = k_dx // 2
        xs_ipen = F.avg_pool1d(F.pad(x_ipen, (p_dx, p_dx), mode="replicate"), kernel_size=k_dx, stride=1)
        dx = torch.zeros_like(xs_ipen)
        g_dx = cfg["dx_gain"]
        dx[:, :, 1:-1] = (xs_ipen[:, :, 2:] - xs_ipen[:, :, :-2]) * g_dx
        dx[:, :, 0] = (xs_ipen[:, :, 1] - xs_ipen[:, :, 0]) * g_dx
        dx[:, :, -1] = (xs_ipen[:, :, -1] - xs_ipen[:, :, -2]) * g_dx
        phys_field = torch.cat([xc, x_ipen, dx, i0, i0_lp, i0_ac], dim=1)

        k_kcl = int(cfg["ma_kcl"]); p_kcl = k_kcl // 2
        xs = F.avg_pool1d(F.pad(xc, (p_kcl, p_kcl), mode="replicate"), kernel_size=k_kcl, stride=1)
        s0 = (xs[:, 0] + xs[:, 1] + xs[:, 2]) / 1.7320508
        s0_mean = s0.mean(dim=-1, keepdim=True)
        s0_rms = torch.sqrt((s0 ** 2).mean(dim=-1, keepdim=True) + 1e-8)
        s0_ac_rms = torch.sqrt(((s0 - s0_mean) ** 2).mean(dim=-1, keepdim=True) + 1e-8)
        ac_ratio = s0_ac_rms / (s0_rms + cfg["eps_ac"])
        ph_rms = torch.sqrt((xs ** 2).mean(dim=-1) + 1e-8)
        ph_rms_rel = ph_rms / (ph_rms.mean(dim=-1, keepdim=True) + 1e-6)
        bias_resid = torch.abs(xs.mean(dim=-1) - 1.7320508 * s0_mean)
        s_vec = 1.7320508 * s0
        cf_err = []
        for k in range(3):
            r_rms = torch.sqrt(((xs[:, k, :] - s_vec) ** 2).mean(dim=-1) + 1e-8)
            others = [j for j in range(3) if j != k]
            other_rms = 0.5 * (ph_rms[:, others[0]] + ph_rms[:, others[1]])
            cf_err.append(torch.abs(r_rms - other_rms) / (other_rms + cfg["eps_cf"]))
        kcl_desc = torch.cat([s0_rms, torch.abs(s0_mean), s0_ac_rms, ac_ratio, ph_rms_rel, bias_resid, torch.stack(cf_err, dim=1)], dim=1)

        h_cat = torch.cat([self.time_encoder(phys_field), self.polar_stream(xc, x_ipen, i0_lp)], dim=1)
        z_f = self.fault_head(h_cat)
        z_d = self.domain_head(h_cat)
        k_emb = self.kcl_mlp(kcl_desc)
        gamma, beta = self.film(k_emb).chunk(2, dim=1)
        af = cfg["alpha_film"]
        z_f_mod = z_f * (1.0 + af * torch.tanh(gamma)) + af * beta
        base_logits = self.classifier(z_f_mod)
        gate_in = torch.cat([k_emb, z_f_mod], dim=1)
        kcl_logit = self.kcl_gate_fc(gate_in)
        sens_delta = self.sensor_aux_head(gate_in)
        bk, bs = cfg["beta_kcl"], cfg["beta_sens"]
        logits = base_logits + torch.cat([-bk * kcl_logit.expand(-1, 22), +bk * kcl_logit.expand(-1, 6) + bs * sens_delta], dim=1)
        return logits, z_f_mod, z_d, kcl_logit.squeeze(-1)

    def forward(self, x: torch.Tensor):
        B = x.size(0)
        xc = self.denoiser(x)
        xc_grp = apply_c3z2_wave_transform(xc)
        logits_grp, zf_grp, zd_grp, kcl_grp = self._forward_core(xc_grp)
        logits_grp = logits_grp.view(6, B, self.num_classes)
        aligned = [logits_grp[g].index_select(dim=1, index=self.c3z2_perm[g]) for g in range(6)]
        logits = torch.stack(aligned, dim=0).mean(dim=0)
        return logits, zf_grp[:B], zd_grp[:B], self.domain_classifier(zd_grp[:B]), F.normalize(self.con_proj(zf_grp[:B]), dim=1), kcl_grp[:B], x.new_tensor(0.0)


# ------------------------------------------------------------------------------
# 5. Unified Cached Source Dataset (Bit-Identical Domain Randomization)
# ------------------------------------------------------------------------------
class CachedTrainDataset(Dataset):
    def __init__(self, X_norm: np.ndarray, y: np.ndarray, domain: np.ndarray):
        self.X = X_norm.astype(np.float32)
        self.y = y.astype(np.int64)
        self.domain = domain.astype(np.int64)

    def __len__(self):
        return len(self.y)

    def _domain_randomize(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        L = x.shape[1]
        if np.random.rand() < 0.50:
            scale_t = np.random.uniform(0.75, 1.30)
            new_len = max(32, int(round(L * scale_t)))
            t_old = np.linspace(0.0, 1.0, L)
            t_mid = np.linspace(0.0, 1.0, new_len)
            xs = np.zeros((3, new_len), dtype=np.float32)
            for c in range(3):
                xs[c] = np.interp(t_mid, t_old, x[c])
            if new_len >= L:
                s0 = np.random.randint(0, new_len - L + 1)
                x = xs[:, s0:s0 + L]
            else:
                x = np.concatenate([xs, xs[:, :L - new_len]], axis=1)
        ch_gain = np.random.uniform(0.97, 1.03, size=(3, 1)).astype(np.float32)
        x = x * ch_gain * np.float32(np.random.uniform(0.94, 1.06))
        if np.random.rand() < 0.65:
            snr_db = np.random.uniform(10.0, 28.0)
            sigma = np.sqrt((np.mean(x ** 2) + 1e-8) / (10.0 ** (snr_db / 10.0)))
            x = x + np.random.normal(0.0, sigma, size=x.shape).astype(np.float32)
        return x

    def __getitem__(self, idx):
        x = self._domain_randomize(self.X[idx])
        return torch.from_numpy(x), torch.tensor(self.y[idx], dtype=torch.long), torch.tensor(self.domain[idx], dtype=torch.long)
