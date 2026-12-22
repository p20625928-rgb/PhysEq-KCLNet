"""
Hard-InvDG 28 类高难度复合故障基准 + 真实物理硬件 GPVS-Faults 统一数据模块
特性:
1. 支持加载 28 类闭环复合故障仿真基准 hard_invdg_28class.mat (22 类 IGBT 开路 + 6 类闭环电流传感器故障)
2. 支持真实工业非高斯重尾脉冲 EMI 尖峰注入 (Impulsive EMI + 强 AWGN 混合干扰)
3. 严格公平协议: 所有基线与所提模型共享相同的 Park 矢量 RMS 归一化与物理域随机化增广
4. 提供 36 维抗脉冲鲁棒电力电子机理特征提取 (含 KCL 零序残差、截尾均值、鲁棒分位数、Clarke 6 扇区、频域谐波谱)
"""
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

HARD_FAULT_NAMES = [
    "Normal",
    "T1", "T2", "T3", "T4", "T5", "T6",
    "T1+T2", "T1+T3", "T1+T4", "T1+T5", "T1+T6",
    "T2+T3", "T2+T4", "T2+T5", "T2+T6",
    "T3+T4", "T3+T5", "T3+T6",
    "T4+T5", "T4+T6",
    "T5+T6",
    "SG_A", "SG_B", "SG_C",   # Closed-loop Current Sensor Gain Drop / Stuck-at-Zero
    "SB_A", "SB_B", "SB_C",   # Closed-loop Current Sensor DC Offset Bias Drift
]

PHYS_V2_DIM = 36


def load_hard_mat(mat_path: str, win_ms: int = 20, fs: int = 20000):
    """加载 Hard-InvDG 28 类高难仿真基准并截取前 win_ms 毫秒实时窗口"""
    from pathlib import Path
    p = Path(mat_path)
    if not p.is_file():
        from ensure_data import ensure_data_file
        p = ensure_data_file(p.parent, p.name)
    with h5py.File(str(p), "r") as f:
        X = np.array(f["X"], dtype=np.float32).transpose(2, 1, 0)  # [N, 3, L]
        y = np.array(f["y"]).squeeze().astype(np.int64)
        dom = np.array(f["domain"]).squeeze().astype(np.int64)
    n_pts = min(X.shape[-1], int(round(win_ms * fs / 1000)))
    return X[:, :, :n_pts], y, dom


def load_gpvs_real(npz_path: str):
    """加载官方 GPVS-Faults 10 kHz 真实物理硬件实验台基准 (Mode M=0, Mode L=1)"""
    d = np.load(npz_path)
    return d["X_iabc"].astype(np.float32), d["y"].astype(np.int64), d["domain"].astype(np.int64)


def time_resample(x: np.ndarray, out_len: int = 256) -> np.ndarray:
    N, C, L = x.shape
    if L == out_len:
        return x.astype(np.float32)
    t_old = np.linspace(0.0, 1.0, L)
    t_new = np.linspace(0.0, 1.0, out_len)
    out = np.zeros((N, C, out_len), dtype=np.float32)
    for i in range(N):
        for c in range(C):
            out[i, c] = np.interp(t_new, t_old, x[i, c])
    return out


def park_vector_normalize(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    鲁棒 Park 矢量模长归一化 (采用 90% 截尾均方根抵抗非高斯强脉冲尖峰对分母的污染!):
      i_alpha = (2/3)*(ia - 0.5*ib - 0.5*ic)
      i_beta  = (1/sqrt(3))*(ib - ic)
    """
    ia, ib, ic = x[:, 0, :], x[:, 1, :], x[:, 2, :]
    i_alpha = (2.0 / 3.0) * (ia - 0.5 * ib - 0.5 * ic)
    i_beta = (1.0 / np.sqrt(3.0)) * (ib - ic)
    mag2 = i_alpha ** 2 + i_beta ** 2
    # 用 95% 分位截断避免单个极大开关脉冲拉垮整体归一化尺度
    cap = np.percentile(mag2, 95, axis=-1, keepdims=True)
    mag2_trim = np.minimum(mag2, cap)
    park_rms = np.sqrt(np.mean(mag2_trim, axis=-1, keepdims=True)) + eps
    return (x / park_rms[:, None, :]).astype(np.float32)


def add_impulsive_emi_and_awgn(
    x: np.ndarray,
    snr_db: float = 3.0,
    impulse_prob: float = 0.03,
    impulse_amp: float = 3.5,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    真实电力电子开关强混合干扰模拟:
      1. 宽带高斯白噪声 (指定 SNR dB)
      2. 非高斯重尾脉冲尖峰 EMI (模拟 IGBT 开关 dv/dt 共模耦合尖峰, 稀疏概率 impulse_prob, 幅值 ~ impulse_amp * rms)
      3. 微小传感器通道增益误差 (±2%) 与零漂 (±0.03 * rms)
    """
    if rng is None:
        rng = np.random.default_rng(2026)
    N, C, L = x.shape
    sig_pow = np.mean(x ** 2, axis=(1, 2), keepdims=True) + 1e-10
    sig_rms = np.sqrt(sig_pow)

    # 1. 传感器轻微增益/零漂
    gain = rng.uniform(0.98, 1.02, size=(N, C, 1)).astype(np.float32)
    bias = rng.uniform(-0.025, 0.025, size=(N, C, 1)).astype(np.float32) * sig_rms
    out = x * gain + bias

    # 2. 高斯白噪声底噪
    if np.isfinite(snr_db):
        n_std = np.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)))
        out = out + rng.normal(0.0, 1.0, size=x.shape).astype(np.float32) * n_std

    # 3. 稀疏非高斯脉冲尖峰 EMI (重尾双极性尖峰)
    if impulse_prob > 0:
        mask = (rng.random(size=x.shape) < impulse_prob).astype(np.float32)
        signs = rng.choice([-1.0, 1.0], size=x.shape).astype(np.float32)
        mags = rng.uniform(0.6 * impulse_amp, 1.4 * impulse_amp, size=x.shape).astype(np.float32) * sig_rms
        out = out + mask * signs * mags

    return out.astype(np.float32)


def extract_robust_physics_v2(x: np.ndarray) -> np.ndarray:
    """
    36 维抗脉冲鲁棒电力电子机理特征描述符 (针对 28 类 IGBT开路 + 传感器故障 + 强脉冲 EMI 设计):
      [0:3]   三相 10% 截尾直流均值 (抗脉冲尖峰，捕捉单管开路与传感器偏置)
      [3:6]   三相鲁棒正半周能量 (95% 截断 RMS, 捕捉上管开路)
      [6:9]   三相鲁棒负半周能量 (95% 截断 RMS, 捕捉下管开路)
      [9:12]  三相中位绝对值 (抗脉冲，捕捉断流/传感器卡零)
      [12:18] 三相 10% 与 90% 分位数极值 (6 维，抗 3~5% 脉冲毛刺!)
      [18:21] 三相近零死区占比 |i_k|<0.12 (3 维)
      [21:27] Clarke (i_alpha, i_beta) 6 扇区鲁棒能量分布 (6 维)
      [27:31] KCL 零序电流残差 i0=(ia+ib+ic)/sqrt(3) 4 维核心物理判据:
                - i0 截尾均值 (区分单向传感器偏置 vs 开关管开路!)
                - i0 鲁棒 RMS (所有 22 类 IGBT 开路下 ≈0, 所有 6 类传感器故障下 ≫0!)
                - i0 绝对中位数 MAD (极端抗脉冲尖峰!)
                - i0 超阈值占比 (|i0| > 0.18)
      [31:36] 频域低次谐波归一化能量谱 (5 维: DC, 低频1~2, 基波区3~5, 二次谐波区6~10, 高频噪底比)
    """
    # x: [3, L]
    # 抗脉冲截尾: 对每相按 [4%, 96%] 分位数软限幅后再算积分统计，彻底屏蔽重尾尖峰！
    lo = np.percentile(x, 4, axis=1, keepdims=True)
    hi = np.percentile(x, 96, axis=1, keepdims=True)
    xc = np.clip(x, lo, hi)

    trim_mean = np.mean(xc, axis=1)                                    # 3
    pos_rms = np.sqrt(np.mean(np.maximum(xc, 0.0) ** 2, axis=1))       # 3
    neg_rms = np.sqrt(np.mean(np.minimum(xc, 0.0) ** 2, axis=1))       # 3
    abs_med = np.median(np.abs(x), axis=1)                             # 3
    q90 = np.percentile(x, 90, axis=1)                                 # 3
    q10 = np.percentile(x, 10, axis=1)                                 # 3
    zero_ratio = np.mean(np.abs(xc) < 0.12, axis=1)                    # 3

    # Clarke 6 扇区能量
    ia, ib, ic = xc[0], xc[1], xc[2]
    i_alpha = (2.0 / 3.0) * (ia - 0.5 * ib - 0.5 * ic)
    i_beta = (1.0 / np.sqrt(3.0)) * (ib - ic)
    mag2 = i_alpha ** 2 + i_beta ** 2
    angles = np.mod(np.arctan2(i_beta, i_alpha), 2.0 * np.pi)
    tot_e = float(np.sum(mag2)) + 1e-8
    sector_e = np.zeros(6, dtype=np.float32)
    step = (2.0 * np.pi) / 6.0
    for s in range(6):
        m = (angles >= s * step) & (angles < (s + 1) * step)
        sector_e[s] = float(np.sum(mag2[m])) / tot_e                   # 6

    # KCL 零序电流残差 i0 (直接在未截尾的原始信号上算 i0 再截尾，真实反映 KCL 违背度!)
    i0_raw = (x[0] + x[1] + x[2]) / np.sqrt(3.0)
    i0_lo, i0_hi = np.percentile(i0_raw, 4), np.percentile(i0_raw, 96)
    i0_c = np.clip(i0_raw, i0_lo, i0_hi)
    kcl_feats = np.array([
        float(np.mean(i0_c)),
        float(np.sqrt(np.mean(i0_c ** 2))),
        float(np.median(np.abs(i0_raw))),
        float(np.mean(np.abs(i0_c) > 0.18)),
    ], dtype=np.float32)                                               # 4

    # 频域低次谐波能量分布 (跨相平均功率谱，转速和脉冲噪声鲁棒)
    spec = np.mean(np.abs(np.fft.rfft(xc, axis=1)) ** 2, axis=0)       # [L//2 + 1]
    spec_sum = float(np.sum(spec)) + 1e-8
    fft_feats = np.array([
        float(spec[0]) / spec_sum,                                     # DC 能量占比
        float(np.sum(spec[1:3])) / spec_sum,                           # 基波/低速区
        float(np.sum(spec[3:6])) / spec_sum,                           # 中高速基波/2次谐波区
        float(np.sum(spec[6:12])) / spec_sum,                          # 2~5 次畸变谐波区
        float(np.sum(spec[12:30])) / spec_sum,                         # 高次开关/畸变谱占比
    ], dtype=np.float32)                                               # 5

    feat = np.concatenate([
        trim_mean, pos_rms, neg_rms, abs_med, q90, q10, zero_ratio,
        sector_e, kcl_feats, fft_feats
    ], axis=0).astype(np.float32)
    return feat


class HardInverterDataset(Dataset):
    """
    严格公平的数据集封装:
    所有对比模型 (ResNet1D, WDCNN, MK-MMD, Deep-CORAL, DANN, KCL-SpecPhysDG)
    统一通过同一个数据集类获取完全相同的 Park 归一化波形与完全相同的域随机化增广！
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        domain: np.ndarray,
        use_park_norm: bool = True,
        use_domain_rand: bool = False,
        out_len: int = 256,
        domain_remap: dict = None,
        compute_phys: bool = False,
    ):
        self.use_domain_rand = use_domain_rand
        self.compute_phys = compute_phys
        X_proc = time_resample(X, out_len=out_len)
        if use_park_norm:
            X_proc = park_vector_normalize(X_proc)
        else:
            X_proc = (X_proc / 5.0).astype(np.float32)

        self.X = X_proc
        self.y = y.astype(np.int64)
        self.domain = (
            np.array([domain_remap[int(d)] for d in domain], dtype=np.int64)
            if domain_remap is not None else domain.astype(np.int64)
        )
        if self.compute_phys and (not self.use_domain_rand):
            self.phys = np.stack([extract_robust_physics_v2(self.X[i]) for i in range(len(self.X))], axis=0)
        else:
            self.phys = None

    def __len__(self):
        return len(self.y)

    def _domain_randomize(self, x: np.ndarray) -> np.ndarray:
        """
        统一物理域随机化增广 (所有公平基线共享!):
        包含速度伸缩、轻微通道增益误差、高斯白噪声 (故意不泄露目标域重尾强脉冲参数，检验模型架构本身的抗脉冲能力!)
        """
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
            p_sig = np.mean(x ** 2) + 1e-8
            sigma = np.sqrt(p_sig / (10.0 ** (snr_db / 10.0)))
            x = x + np.random.normal(0.0, sigma, size=x.shape).astype(np.float32)
        return x

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.use_domain_rand:
            x = self._domain_randomize(x)
            phys = extract_robust_physics_v2(x) if self.compute_phys else np.zeros(1, dtype=np.float32)
        else:
            phys = self.phys[idx] if self.compute_phys else np.zeros(1, dtype=np.float32)
        return (
            torch.from_numpy(x),
            torch.from_numpy(phys),
            torch.tensor(self.y[idx], dtype=torch.long),
            torch.tensor(self.domain[idx], dtype=torch.long),
        )
