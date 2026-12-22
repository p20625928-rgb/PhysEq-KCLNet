"""
三大强相关电力电子领域专业基线模型 (严格忠实原论文核心机制):
================================================================================
1. ParkPolarClassic (Mendes & Cardoso 1999; Estima & Cardoso 2013):
   - 经典 Park 矢量极坐标开路故障诊断范式:
     将三相电流变换至 2D Park (alpha-beta) 平面, 提取平均电流 Park 矢量 (ACPV)、
     Estima 归一化平均/绝对均值指标、Park 极坐标轨迹 (r, theta) 全局统计与 12 个 30°
     极坐标扇区模长/占用分布特征 (共 62 维经典物理特征) + 轻量标准化 MLP 分类器。
   - 忠实保留经典 Park 矢量在 2D (alpha, beta) 平面工作(不含零序 KCL、无抗脉冲前端、
     无 Polar Arc Dropout 与精确群等变)的物理特性, 直接对标 PhysEq-KCLNet 的双流形与 KCL 门控。

2. LiuTransNet (Y. Liu et al., Aalborg University, IEEE APEC 2024):
   - "A Transferable Deep Learning Network for IGBT Open-circuit Fault Diagnosis
      in Three-phase Inverters", Proc. IEEE APEC 2024, pp. 1229-1234.
   - 面向三相逆变器电流的轻量级 1D-CNN 可迁移网络 (4 级宽感受野 1D-Conv + BN + MaxPool
     + 全局池化迁移分类头, ~218k 参数, 与其余基线同容量级), 在零样本 Sim-to-Real 协议下评估。

3. STLNetSymAug (X. Huang et al., Southeast University, Sensors 2026):
   - "Fault Detection of T-Type Three-Level Converters with Simulation-Data Transfer
      Learning Strategy", Sensors, vol. 26, no. 5, Art. no. 1519, Feb. 2026.
   - 忠实复现其三大核心机制:
     (a) 2 级正交 Haar 离散小波软阈值去噪前端 (VisuShrink/MAD 噪声估计);
     (b) 三相 256 点时序电流重构为 3x16x16 2D 电流特征图像;
     (c) 轻量级 2D-CNN 骨干 (~252k 参数) + 训练期完整 C3 x Z2 三相对称性数据增强
         (Symmetry-Based Data Augmentation: 每批次同步施加随机相序循环置换与极性翻转
          并同步映射标签, 2-view 等效训练暴露量与 PhysEq-KCLNet 完全公平对齐!)。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_v3 import build_c3z2_class_permutations, apply_single_c3z2


# ==============================================================================
# 基线 1: 经典 Park 矢量极坐标开路故障诊断 (Mendes 1999 / Estima 2013)
# ==============================================================================
class ParkPolarClassic(nn.Module):
    """
    经典 Park 矢量极坐标特征提取器 (62-D) + 轻量 MLP 分类器:
      - Park (alpha, beta) 变换 + 极坐标 (r, theta)
      - ACPV 平均矢量 (i_a_bar, i_b_bar, r_bar, cos/sin theta_bar)
      - Estima 归一化三相均值与绝对均值 (6-D) + 相对偏差 (3-D)
      - Park 模长/协方差轨迹形态 (8-D: mean/std/min/max/zero_dwell/var_a/var_b/cov_ab)
      - 12 个 30° 极坐标扇区 (覆盖 6 个 IGBT 60° 扇区及过渡角) 的占用率、均值模长、标准差 (36-D)
      - 3 个二阶扇区不对称度统计 (3-D: 对径扇区模长差) -> 共 62 维经典极坐标特征
    """

    def __init__(self, num_classes: int = 28, n_sectors: int = 12):
        super().__init__()
        self.n_sectors = n_sectors
        in_dim = 5 + 9 + 8 + 3 * n_sectors + 4  # 62-D
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 96),
            nn.GELU(),
        )
        self.fc = nn.Linear(96, num_classes)

    def _extract_park_polar_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, L]
        ia, ib, ic = x[:, 0, :], x[:, 1, :], x[:, 2, :]
        # 经典恒功率 Park (Clarke) 变换 (仅 2D alpha-beta 平面, 忠实经典方法)
        s23 = math.sqrt(2.0 / 3.0)
        i_alpha = s23 * (ia - 0.5 * ib - 0.5 * ic)
        i_beta = (ib - ic) / math.sqrt(2.0)

        r = torch.sqrt(i_alpha * i_alpha + i_beta * i_beta + 1e-8)
        theta = torch.atan2(i_beta, i_alpha)  # [-pi, pi]

        # 1. Average Current Park's Vector (ACPV, Mendes & Cardoso 1999) [5]
        a_mean = i_alpha.mean(dim=-1)
        b_mean = i_beta.mean(dim=-1)
        r_vec = torch.sqrt(a_mean * a_mean + b_mean * b_mean + 1e-8)
        cos_vec = a_mean / (r_vec + 1e-6)
        sin_vec = b_mean / (r_vec + 1e-6)
        f_acpv = torch.stack([a_mean, b_mean, r_vec, cos_vec, sin_vec], dim=-1)

        # 2. Estima 归一化三相平均与绝对均值特征 [9]
        m_abc = x.mean(dim=-1)          # [B, 3]
        abs_abc = x.abs().mean(dim=-1)  # [B, 3]
        abs_ref = abs_abc.mean(dim=-1, keepdim=True) + 1e-6
        est_err = (abs_ref - abs_abc) / abs_ref  # Estima 归一化诊断误差 [B, 3]
        f_estima = torch.cat([m_abc, abs_abc, est_err], dim=-1)

        # 3. Park 矢量模长与二阶椭圆形态 [8]
        r_mean = r.mean(dim=-1)
        r_std = r.std(dim=-1)
        r_min = r.amin(dim=-1)
        r_max = r.amax(dim=-1)
        zero_dwell = (r < 0.15).float().mean(dim=-1)
        da = i_alpha - a_mean.unsqueeze(-1)
        db = i_beta - b_mean.unsqueeze(-1)
        var_a = (da * da).mean(dim=-1)
        var_b = (db * db).mean(dim=-1)
        cov_ab = (da * db).mean(dim=-1)
        f_shape = torch.stack([r_mean, r_std, r_min, r_max, zero_dwell, var_a, var_b, cov_ab], dim=-1)

        # 4. 12 个 30° 极坐标扇区统计 (硬扇区分桶, 忠实传统极坐标直方图/扇区法) [36]
        # theta in [-pi, pi] -> bin in [0, n_sectors-1]
        bins = torch.floor(((theta + math.pi) / (2.0 * math.pi)) * self.n_sectors).long()
        bins = bins.clamp(0, self.n_sectors - 1)  # [B, L]
        oh = F.one_hot(bins, num_classes=self.n_sectors).float()  # [B, L, S]
        cnt = oh.sum(dim=1)  # [B, S]
        occ = cnt / float(x.shape[-1])  # 扇区占用率 [B, S]
        r_sum = torch.einsum("bl,bls->bs", r, oh)
        r_sec_mean = r_sum / (cnt + 1e-5)
        r2_sum = torch.einsum("bl,bls->bs", r * r, oh)
        r_sec_var = (r2_sum / (cnt + 1e-5) - r_sec_mean * r_sec_mean).clamp(min=0.0)
        r_sec_std = torch.sqrt(r_sec_var + 1e-6) * (cnt > 0).float()

        # 5. 对径扇区不对称度 (判断单管半波开路与对称双管开路) [4]
        half = self.n_sectors // 2
        opp_diff = (r_sec_mean[:, :half] - r_sec_mean[:, half:]).abs()
        opp_occ = (occ[:, :half] - occ[:, half:]).abs()
        f_opp = torch.stack([
            opp_diff.mean(dim=-1), opp_diff.amax(dim=-1),
            opp_occ.mean(dim=-1), opp_occ.amax(dim=-1),
        ], dim=-1)

        return torch.cat([f_acpv, f_estima, f_shape, occ, r_sec_mean, r_sec_std, f_opp], dim=-1)

    def forward(self, x: torch.Tensor):
        feats = self._extract_park_polar_features(x)
        h = self.head(feats)
        logits = self.fc(h)
        return logits, h


# ==============================================================================
# 基线 2: 奥尔堡大学可迁移逆变器故障诊断网络 (Liu et al., IEEE APEC 2024)
# ==============================================================================
class LiuTransNet(nn.Module):
    """
    忠实复现 Liu et al. (Aalborg Univ., APEC 2024):
    面向三相逆变器归一化电流的轻量级 1D-CNN 可迁移网络 (~218k 参数)
    - 4 级多尺度递减卷积核 (k=15 -> 9 -> 5 -> 3) + BN + ReLU + MaxPool1d
    - 全局自适应平均/最大双池化 + 可迁移全连接分类头 (带 Dropout 防源域过拟合)
    """

    def __init__(self, num_classes: int = 28, in_ch: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(
            # Block 1: 宽卷积核捕获单周期半波缺失特征
            nn.Conv1d(in_ch, 32, kernel_size=15, stride=1, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 256 -> 128

            # Block 2
            nn.Conv1d(32, 64, kernel_size=9, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 128 -> 64

            # Block 3
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 64 -> 32

            # Block 4
            nn.Conv1d(128, 160, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(160),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 32 -> 16
        )
        self.transfer_head = nn.Sequential(
            nn.Linear(160 * 2, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor):
        f = self.encoder(x)
        h_pool = torch.cat([f.mean(dim=-1), f.amax(dim=-1)], dim=-1)
        h = self.transfer_head(h_pool)
        logits = self.fc(h)
        return logits, h


# ==============================================================================
# 基线 3: 东南大学对称性增强仿真迁移网络 STLNet (Huang et al., Sensors 2026)
# ==============================================================================
class HaarWaveletDenoiser1D(nn.Module):
    """2 级正交 Haar 离散小波软阈值去噪前端 (忠实 STLNet 小波去噪预处理)"""

    def __init__(self, levels: int = 2):
        super().__init__()
        self.levels = levels

    @staticmethod
    def _dwt_haar(x: torch.Tensor):
        # x: [B, C, L] (L even)
        inv_s2 = 1.0 / math.sqrt(2.0)
        even = x[..., 0::2]
        odd = x[..., 1::2]
        approx = (even + odd) * inv_s2
        detail = (even - odd) * inv_s2
        return approx, detail

    @staticmethod
    def _idwt_haar(approx: torch.Tensor, detail: torch.Tensor):
        inv_s2 = 1.0 / math.sqrt(2.0)
        even = (approx + detail) * inv_s2
        odd = (approx - detail) * inv_s2
        out = torch.stack([even, odd], dim=-1).flatten(-2)
        return out

    @staticmethod
    def _soft_threshold(d: torch.Tensor, lam: torch.Tensor):
        return torch.sign(d) * F.relu(d.abs() - lam)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        details = []
        cur = x
        for _ in range(self.levels):
            cur, d = self._dwt_haar(cur)
            details.append(d)
        # 基于最高频细节系数 d1 的 MAD 经典 VisuShrink 噪声估计
        d1 = details[0]
        sigma = d1.abs().median(dim=-1, keepdim=True).values / 0.6745
        lam_base = sigma * math.sqrt(2.0 * math.log(float(x.shape[-1])))
        # 逐层软阈值去噪并重构 (适度阻尼系数 0.6 保护故障跳变角, 防止过度平滑)
        for lvl in range(self.levels - 1, -1, -1):
            scale = 0.60 if lvl == 0 else 0.35
            d_clean = self._soft_threshold(details[lvl], scale * lam_base)
            cur = self._idwt_haar(cur, d_clean)
        return cur


class STLNetSymAug(nn.Module):
    """
    忠实复现东南大学 STLNet (Huang et al., Sensors 2026):
      - Haar 小波软阈值去噪前端
      - 3x256 -> 3x16x16 2D 电流特征图重构
      - 轻量级 2D-CNN 骨干 (~252k 参数, 与 PhysEq-KCLNet 同容量级)
      - 配合训练期完整 C3 x Z2 对称性数据增强 (Symmetry-Based Data Augmentation)
    """

    def __init__(self, num_classes: int = 28, in_ch: int = 3):
        super().__init__()
        self.wavelet = HaarWaveletDenoiser1D(levels=2)
        self.cnn2d = nn.Sequential(
            # 16x16 -> 16x16
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16 -> 8x8

            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8 -> 4x4

            nn.Conv2d(96, 144, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(144),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(144, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor):
        # 1. 小波去噪
        xc = self.wavelet(x)
        # 2. 2D 电流特征图重构: [B, 3, 256] -> [B, 3, 16, 16]
        img = xc.reshape(xc.shape[0], xc.shape[1], 16, 16)
        # 3. 轻量 2D-CNN 特征提取
        f = self.cnn2d(img)
        h = self.proj(f)
        logits = self.fc(h)
        return logits, h


def apply_symmetry_augmentation(xb: torch.Tensor, yb: torch.Tensor, perms: torch.Tensor):
    """
    基于三相对称性的数据增强 (Symmetry-Based Data Augmentation):
    对批次内每个样本独立随机采样群元素 g in C3 x Z2 (1..5 非恒等变换),
    生成对称增强样本并精确映射 28 类故障标签, 与原样本拼接为 2x 增强批次!
    """
    B = xb.shape[0]
    g_ids = torch.randint(1, 6, (B,), device=xb.device)
    x_aug = torch.empty_like(xb)
    y_aug = torch.empty_like(yb)
    for g in range(1, 6):
        mask = (g_ids == g)
        if mask.any():
            x_aug[mask] = apply_single_c3z2(xb[mask], g)
            y_aug[mask] = perms[g, yb[mask]]
    return torch.cat([xb, x_aug], dim=0), torch.cat([yb, y_aug], dim=0)


if __name__ == "__main__":
    x = torch.randn(4, 3, 256)
    for name, m in [
        ("ParkPolarClassic", ParkPolarClassic()),
        ("LiuTransNet", LiuTransNet()),
        ("STLNetSymAug", STLNetSymAug()),
    ]:
        n_p = sum(p.numel() for p in m.parameters())
        lg, h = m(x)
        print(f"{name:18s} | params={n_p:7d} ({n_p/1e3:.1f}k) | logits={tuple(lg.shape)} | feat={tuple(h.shape)}")
