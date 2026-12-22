"""
下一代物理守恒与谱域抗干扰双流域泛化架构 (KCL-SpecPhysDG / Phys-MSDG v2)
针对 Hard-InvDG (28类 IGBT开路 + 闭环传感器复合故障, 跨硬件参数, 动态变速突加负载, 重尾脉冲EMI)
以及真实物理硬件基准 GPVS-Faults 设计，所有基线与所提方法在严格相同输入与增广下公平对比！

核心架构创新:
1. KCL-Clarke 物理守恒前端层 (零参数解析构造 6 通道: ia, ib, ic, KCL零序残差 i0, Clarke i_alpha, i_beta)
   -> 从物理第一性原理彻底解耦 "功率管开路 (i0=0)" 与 "电流传感器故障 (i0≠0)"！
2. 可学习频域软阈值抗脉冲去噪层 (Learnable Frequency-Domain Soft-Thresholding Layer, FSTL)
   -> 在实数 FFT 域自适应收缩高频宽带脉冲 EMI 噪底，保护基波与低次故障谐波！
3. 特征层域风格随机混合 (MixStyle) + 多尺度 SE-ResNet1D
   -> 无需目标域数据即可在浅层特征空间连续合成跨电机参数/跨转速负载的未见域风格！
4. 36 维抗脉冲鲁棒电力电子机理流 + 双向跨模态交叉门控融合 + 跨工况加权原型对比对齐 & 正交解耦
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class _GRLFn(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return _GRLFn.apply(x, alpha)


# ============================================================
# 创新 1: 物理守恒前端 (KCL 零序残差 + Clarke 矢量 6 通道展开 + 软限幅抗脉冲)
# ============================================================
class KCLClarkePhysicsFrontend(nn.Module):
    """
    零参数物理定律嵌入层:
      输入 x: [B, 3, L] -> [ia, ib, ic]
      输出 h: [B, 6, L] -> [ia_clip, ib_clip, ic_clip, i0_kcl, i_alpha, i_beta]
    同时包含平滑软限幅 (soft-clipping via scaled tanh) 防止极端 6x 脉冲尖峰饱和后续卷积！
    """

    def __init__(self, soft_clip_scale: float = 3.5):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(soft_clip_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = F.softplus(self.scale) + 1.5
        xc = s * torch.tanh(x / s)  # 线性区 [-2,2] 几乎无损，极端脉冲尖峰平滑抑制!
        ia, ib, ic = xc[:, 0:1, :], xc[:, 1:2, :], xc[:, 2:3, :]
        # 基尔霍夫电流定律 KCL 零序残差: 22类 IGBT 开路恒≈0，6类电流传感器故障显著非0!
        i0 = (ia + ib + ic) / 1.7320508
        i_alpha = (2.0 / 3.0) * (ia - 0.5 * ib - 0.5 * ic)
        i_beta = (1.0 / 1.7320508) * (ib - ic)
        return torch.cat([xc, i0, i_alpha, i_beta], dim=1)


# ============================================================
# 创新 2: 可学习频域软阈值抗脉冲滤波层 (FSTL)
# ============================================================
class SpectralSoftThreshold1D(nn.Module):
    """
    在实数 FFT 频域进行自适应幅值软阈值收缩:
      - 低频故障特征 (DC, 基波, 2~5 次谐波) 幅值高 -> 完整保留
      - 非高斯重尾开关脉冲 EMI 在频域分散为宽带低幅值底噪 -> 被自适应阈值 tau(c,f) 精确削平!
    """

    def __init__(self, channels: int, seq_len: int = 256):
        super().__init__()
        n_freq = seq_len // 2 + 1
        # 频带自适应门控阈值网络 (结合可学习频段权重 + 样本噪声能量估计)
        self.freq_bias = nn.Parameter(torch.zeros(1, channels, n_freq))
        # 对高频段赋予更高初始抑制倾向 (线性递增先验)
        ramp = torch.linspace(0.0, 1.0, n_freq).view(1, 1, n_freq)
        self.register_buffer("freq_ramp", ramp)
        self.thresh_net = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )
        self.mix_alpha = nn.Parameter(torch.tensor(0.8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        Xf = torch.fft.rfft(x, dim=-1)  # [B, C, F] complex
        mag = torch.abs(Xf) + 1e-8      # [B, C, F]

        # 估计每条样本每个通道的全局频谱均值与高频段噪底中位数
        mean_all = mag.mean(dim=-1)                        # [B, C]
        hf_noise = mag[:, :, mag.size(-1) // 3:].median(dim=-1)[0]  # [B, C] 鲁棒高频噪底估计!
        gate = self.thresh_net(torch.cat([mean_all, hf_noise], dim=1)).unsqueeze(-1)  # [B, C, 1]

        # 自适应频域阈值 tau(b, c, f): 随高频噪底自适应缩放, 低频 DC/基波区几乎不截断!
        tau = gate * hf_noise.unsqueeze(-1) * (0.15 + 2.2 * self.freq_ramp) + F.softplus(self.freq_bias) * 0.05
        mag_shrunk = F.relu(mag - tau)
        Xf_clean = Xf * (mag_shrunk / mag)
        x_clean = torch.fft.irfft(Xf_clean, n=x.size(-1), dim=-1)
        w = torch.sigmoid(self.mix_alpha)
        return w * x_clean + (1.0 - w) * x


# ============================================================
# 创新 3: 特征层域风格混合 (MixStyle — 仅训练期启用，扩展未见域覆盖)
# ============================================================
class MixStyle1D(nn.Module):
    def __init__(self, p: float = 0.5, alpha: float = 0.2, eps: float = 1e-6):
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or (torch.rand(1).item() > self.p):
            return x
        B = x.size(0)
        mu = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        sig = (var + self.eps).sqrt()
        x_norm = (x - mu) / sig

        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((B, 1, 1)).to(x.device)
        perm = torch.randperm(B, device=x.device)
        mu_mix = lam * mu + (1.0 - lam) * mu[perm]
        sig_mix = lam * sig + (1.0 - lam) * sig[perm]
        return x_norm * sig_mix + mu_mix


# ============================================================
# 基础组件与骨干网络
# ============================================================
class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1)


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 2, use_se: bool = True):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch) if use_se else nn.Identity()
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (stride != 1 or in_ch != out_ch) else nn.Identity()
        )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + self.shortcut(x), inplace=True)


class MultiScaleStem1D(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 48):
        super().__init__()
        cb = out_ch // 4
        self.b1 = nn.Conv1d(in_ch, cb, kernel_size=3, stride=2, padding=1, bias=False)
        self.b2 = nn.Conv1d(in_ch, cb, kernel_size=7, stride=2, padding=3, bias=False)
        self.b3 = nn.Conv1d(in_ch, cb, kernel_size=15, stride=2, padding=7, bias=False)
        self.b4 = nn.Conv1d(in_ch, out_ch - 3 * cb, kernel_size=31, stride=2, padding=15, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)), inplace=True)


class WDCNN1D(nn.Module):
    """故障诊断领域经典抗噪基线 WDCNN (宽首层卷积核 k=64, Zhang et al. Sensors 2017)"""

    def __init__(self, num_classes: int = 28):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=33, stride=4, padding=16, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(64, 96, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(96), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(96, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        f = self.enc(x)
        return self.classifier(f), f


class MultiScaleResNet1D(nn.Module):
    def __init__(self, num_classes: int = 28, in_ch: int = 3, feat_dim: int = 128, use_mixstyle: bool = False):
        super().__init__()
        self.stem = MultiScaleStem1D(in_ch, 48)
        self.ms1 = MixStyle1D(p=0.5, alpha=0.2) if use_mixstyle else nn.Identity()
        self.layer1 = ResBlock1D(48, 64, kernel_size=5, stride=2, use_se=True)
        self.ms2 = MixStyle1D(p=0.5, alpha=0.2) if use_mixstyle else nn.Identity()
        self.layer2 = ResBlock1D(64, 96, kernel_size=5, stride=2, use_se=True)
        self.layer3 = ResBlock1D(96, 128, kernel_size=3, stride=2, use_se=True)
        self.proj = nn.Sequential(nn.Linear(256, feat_dim), nn.BatchNorm1d(feat_dim), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(feat_dim, num_classes)

    def extract_feat(self, x):
        h = self.ms1(self.stem(x))
        h = self.ms2(self.layer1(h))
        h = self.layer3(self.layer2(h))
        gap = F.adaptive_avg_pool1d(h, 1).flatten(1)
        gmp = F.adaptive_max_pool1d(h, 1).flatten(1)
        return self.proj(torch.cat([gap, gmp], dim=1))

    def forward(self, x):
        f = self.extract_feat(x)
        return self.classifier(f), f


class DANNNetV2(nn.Module):
    def __init__(self, num_classes: int = 28, num_domains: int = 3):
        super().__init__()
        self.backbone = MultiScaleResNet1D(num_classes=num_classes, in_ch=3, feat_dim=128)
        self.domain_disc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(64, num_domains))

    def forward(self, x, grl_alpha: float = 0.5):
        f = self.backbone.extract_feat(x)
        return self.backbone.classifier(f), f, self.domain_disc(grad_reverse(f, grl_alpha))


# ============================================================
# 完整升级所提架构: KCL-SpecPhysDG (Phys-MSDG v2)
# ============================================================
class KCLSpecPhysDGNet(nn.Module):
    """
    物理守恒与频域抗脉冲双流域泛化网络 (KCL-SpecPhysDG)
    可控消融开关:
      - use_kcl_frontend : KCL-Clarke 6通道物理前端 + 软限幅
      - use_fstl         : 可学习频域软阈值抗脉冲滤波层
      - use_phys_stream  : 36 维抗脉冲电力电子机理流 + 双向门控跨模态融合
      - use_mixstyle     : 特征层域风格混合 MixStyle
    """

    def __init__(
        self,
        num_classes: int = 28,
        num_domains: int = 3,
        phys_dim: int = 36,
        f_dim: int = 96,
        d_dim: int = 32,
        seq_len: int = 256,
        use_kcl_frontend: bool = True,
        use_fstl: bool = True,
        use_phys_stream: bool = True,
        use_mixstyle: bool = True,
    ):
        super().__init__()
        self.use_kcl_frontend = use_kcl_frontend
        self.use_fstl = use_fstl
        self.use_phys_stream = use_phys_stream

        in_ch = 6 if use_kcl_frontend else 3
        self.frontend = KCLClarkePhysicsFrontend() if use_kcl_frontend else nn.Identity()
        self.fstl = SpectralSoftThreshold1D(in_ch, seq_len=seq_len) if use_fstl else nn.Identity()

        # Stream 1: 多尺度 SE-ResNet1D + MixStyle 波形流
        self.backbone = MultiScaleResNet1D(num_classes=num_classes, in_ch=in_ch, feat_dim=128, use_mixstyle=use_mixstyle)
        self.wave_fault_head = nn.Sequential(nn.Linear(128, f_dim), nn.BatchNorm1d(f_dim), nn.ReLU(inplace=True))
        self.domain_head = nn.Sequential(nn.Linear(128, d_dim), nn.BatchNorm1d(d_dim), nn.ReLU(inplace=True))

        # Stream 2: 36 维抗脉冲物理机理编码器 + 双向跨模态门控融合
        if use_phys_stream:
            self.phys_encoder = nn.Sequential(
                nn.BatchNorm1d(phys_dim),
                nn.Linear(phys_dim, 96),
                nn.BatchNorm1d(96),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(96, f_dim),
                nn.BatchNorm1d(f_dim),
                nn.ReLU(inplace=True),
            )
            # 双向门控: 物理机理特征引导波形权重 + 波形动态引导物理权重
            self.gate_w = nn.Sequential(nn.Linear(f_dim * 2, f_dim), nn.Sigmoid())
            self.gate_p = nn.Sequential(nn.Linear(f_dim * 2, f_dim), nn.Sigmoid())
            self.fuse_proj = nn.Sequential(nn.Linear(f_dim * 2, f_dim), nn.LayerNorm(f_dim), nn.ReLU(inplace=True))

        self.classifier = nn.Linear(f_dim, num_classes)
        self.domain_classifier = nn.Linear(d_dim, max(num_domains, 2))
        self.con_proj = nn.Sequential(nn.Linear(f_dim, f_dim), nn.ReLU(inplace=True), nn.Linear(f_dim, 64))

    def forward(self, x, phys=None):
        h_in = self.fstl(self.frontend(x))
        h_wave = self.backbone.extract_feat(h_in)
        z_wave = self.wave_fault_head(h_wave)
        z_d = self.domain_head(h_wave)

        if self.use_phys_stream and phys is not None:
            z_phys = self.phys_encoder(phys)
            cat_wp = torch.cat([z_wave, z_phys], dim=1)
            gw = self.gate_w(cat_wp)
            gp = self.gate_p(cat_wp)
            z_f = self.fuse_proj(torch.cat([gw * z_wave, gp * z_phys], dim=1)) + 0.5 * z_phys
        else:
            z_f = z_wave

        logits = self.classifier(z_f)
        dom_logits = self.domain_classifier(z_d)
        z_con = F.normalize(self.con_proj(z_f), dim=1)
        return logits, z_f, z_d, dom_logits, z_con


# ============================================================
# 通用域对齐与解耦损失
# ============================================================
def _gaussian_kernel(x, y, sigmas=(0.5, 1.0, 2.0, 5.0)):
    dist = torch.cdist(x, y, p=2) ** 2
    k = 0.0
    for s in sigmas:
        k = k + torch.exp(-dist / (2.0 * s * s))
    return k / len(sigmas)


def multi_domain_mmd_loss(feat, dom):
    uniq = torch.unique(dom)
    if len(uniq) < 2:
        return feat.new_tensor(0.0)
    loss, cnt = feat.new_tensor(0.0), 0
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            fi, fj = feat[dom == uniq[i]], feat[dom == uniq[j]]
            if len(fi) < 2 or len(fj) < 2:
                continue
            mmd = _gaussian_kernel(fi, fi).mean() + _gaussian_kernel(fj, fj).mean() - 2.0 * _gaussian_kernel(fi, fj).mean()
            loss = loss + torch.clamp(mmd, min=0.0)
            cnt += 1
    return loss / max(cnt, 1)


def multi_domain_coral_loss(feat, dom):
    uniq = torch.unique(dom)
    if len(uniq) < 2:
        return feat.new_tensor(0.0)
    loss, cnt = feat.new_tensor(0.0), 0
    d = feat.size(1)
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            fi, fj = feat[dom == uniq[i]], feat[dom == uniq[j]]
            if len(fi) < 3 or len(fj) < 3:
                continue
            xi, xj = fi - fi.mean(0, keepdim=True), fj - fj.mean(0, keepdim=True)
            ci = (xi.t() @ xi) / max(len(fi) - 1, 1)
            cj = (xj.t() @ xj) / max(len(fj) - 1, 1)
            loss = loss + torch.mean((ci - cj) ** 2) / (4.0 * d)
            cnt += 1
    return loss / max(cnt, 1)


def orthogonality_loss(z_f, z_d):
    zf_n = F.normalize(z_f - z_f.mean(0, keepdim=True), dim=0)
    zd_n = F.normalize(z_d - z_d.mean(0, keepdim=True), dim=0)
    return torch.mean((zf_n.t() @ zd_n) ** 2)


def cross_domain_supcon_loss(z_con, labels, domains, temperature: float = 0.15):
    B = z_con.size(0)
    if B < 2:
        return z_con.new_tensor(0.0)
    sim = (z_con @ z_con.t()) / temperature
    sim = sim - sim.max(dim=1, keepdim=True)[0].detach()
    eye = torch.eye(B, device=z_con.device, dtype=torch.bool)
    same_cls = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    diff_dom = (domains.unsqueeze(0) != domains.unsqueeze(1))
    pos_w = same_cls.float() * (1.0 + 0.6 * diff_dom.float())
    exp_sim = torch.exp(sim) * (~eye).float()
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    pos_cnt = pos_w.sum(dim=1)
    valid = pos_cnt > 0
    if not valid.any():
        return z_con.new_tensor(0.0)
    return (-(pos_w[valid] * log_prob[valid]).sum(dim=1) / pos_cnt[valid]).mean()
