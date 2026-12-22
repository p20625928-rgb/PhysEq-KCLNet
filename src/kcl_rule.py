"""
经典纯物理分析型 "KCL 阈值/规则" 基线 (KCL-Rule Baseline, 0 可训练参数!):
================================================================================
严格按照经典电力电子解析诊断范式 (Sleszynski 2009 / Estima 2013 + KCL 零序规则 + Prop. 1):
  Step 1 (KCL 零序分流规则):
    - 计算零序残差 i0 = (ia + ib + ic) / sqrt(3) 的 RMS 值 r0 = rms(i0).
    - 若 r0 > tau_kcl: 判为闭环传感器故障 (Classes 22..27):
        * 用 AC 占比 rho_ac = std(i0) / (r0 + 1e-6) 区分 SG (rho_ac > 0.50) vs SB (rho_ac <= 0.50).
        * SG 相别定位: Prop. 1 反事实相恢复失衡度最小者 k* = argmin_k |rms(i_hat_k) - mean_{j!=k} rms(i_j)|.
        * SB 相别定位: Clarke 闭环二次谐波椭圆长轴对齐 / 源域标定最小方差相角判别.
  Step 2 (KCL 守恒分支 — 22 类 IGBT 开路半波能量规则):
    - 计算 6 管对应半波归一化能量: E_pos_k = rms(max(i_k, 0)), E_neg_k = rms(min(i_k, 0)) (k=A,B,C),
      并相对于 6 半波最大值归一化 e_m = E_m / (max_j E_j + 1e-6) (m in {T1..T6}).
    - 判定半波能量低于源域最优开路阈值 tau_oc 的管子集合:
        * 0 个 -> Healthy (Class 0)
        * 1 个 -> 对应 Single-Switch OCF (Classes 1..6)
        * >=2 个 -> 取能量最低的 2 个管子映射至 Double-Switch OCF (Classes 7..21)

评测三种透明设置:
  1. KCL-Rule (Raw, Source-Calib.)       : 严格零样本, 全部阈值仅在源域 S0-S2 自动最优标定 (无目标域泄露)
  2. KCL-Rule + MedLP (Source-Calib.)    : 严格零样本 + 5 点中值与 560 Hz 物理低通预处理 (展示经典抗噪上限)
  3. KCL-Rule + MedLP (Oracle-tau Upper) : 事后偷看目标域全局搜索最优 tau_kcl* (理论物理单阈值上界参考!)
同时完整评测:
  - 28 类 Hard-InvDG (Hard-T1, Hard-T2, Hard-T3, Avg, 5 档 EMI 曲线, Sensor H2/H3)
  - 3 套独立真实物理实验台 Zero-Shot (GPVS 3-Cls, ITSC 25ms/33ms, KAIST-Al25/Al10, KAIST-CTRev + SwFA, 4-Task Mean)
  - 400% 动态突加负载 + 10 dB 脉冲 EMI 在线滑动窗口测试 (与 Table VII 100% 同流!)
"""
import glob
import json
import os
import time
import warnings
import h5py
import numpy as np
import scipy.io as sio
import torch
from sklearn.metrics import accuracy_score, f1_score

from dataset import (
    HARD_FAULT_NAMES,
    load_hard_mat,
    load_gpvs_real,
    add_impulsive_emi_and_awgn,
    park_vector_normalize,
    time_resample,
)
from models_v3 import MorphWienerDenoiser

warnings.filterwarnings("ignore")

PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(PROJ_DIR, "results_hard_5seed")
OUT_JSON = os.path.join(RES_DIR, "kcl_rule_baseline_summary.json")

NAME_TO_IDX = {n: i for i, n in enumerate(HARD_FAULT_NAMES)}
# T1..T6 order: A+, A-, B+, B-, C+, C-
SW_NAMES = ["T1", "T2", "T3", "T4", "T5", "T6"]


def preprocess_signals(X_arr: np.ndarray, use_medlp: bool = False, dn=None) -> np.ndarray:
    Xn = park_vector_normalize(time_resample(X_arr, 256))
    if not use_medlp:
        return Xn
    if dn is not None:
        with torch.no_grad():
            return dn(torch.from_numpy(Xn)).numpy()
    # 纯经典 5 点中值 + 560 Hz 理想低通滤波 (0 可训练参数!)
    N, C, L = Xn.shape
    pad = np.pad(Xn, ((0, 0), (0, 0), (2, 2)), mode="edge")
    # sliding 5-pt median
    win = np.stack([pad[:, :, i:i+L] for i in range(5)], axis=-1)
    xm = np.median(win, axis=-1).astype(np.float32)
    # 560 Hz low-pass (bins <= 14 for 25 ms window, df = 40 Hz)
    Xf = np.fft.rfft(xm, axis=-1)
    f_idx = np.arange(Xf.shape[-1], dtype=np.float32)
    mask = 1.0 / (1.0 + np.exp((f_idx - 14.0) / 1.5))
    return np.fft.irfft(Xf * mask[None, None, :], n=L, axis=-1).astype(np.float32)


def predict_kcl_rule(Xn: np.ndarray, tau_kcl: float, tau_oc: float, tau_ac: float = 0.50) -> np.ndarray:
    """纯解析 KCL + 半波能量物理规则 28 类预测器 (0 参数)"""
    N = Xn.shape[0]
    preds = np.zeros(N, dtype=np.int64)

    ia, ib, ic = Xn[:, 0, :], Xn[:, 1, :], Xn[:, 2, :]
    i0 = (ia + ib + ic) / np.sqrt(3.0)
    r0 = np.sqrt(np.mean(i0 ** 2, axis=-1) + 1e-12)
    m0 = np.mean(i0, axis=-1)
    ac0 = np.sqrt(np.mean((i0 - m0[:, None]) ** 2, axis=-1) + 1e-12)
    rho_ac = ac0 / (r0 + 1e-6)

    # 3 phase RMS
    ph_rms = np.sqrt(np.mean(Xn ** 2, axis=-1) + 1e-12)  # [N, 3]
    s_vec = np.sqrt(3.0) * i0

    # Prop. 1 counterfactual restoration error for SG phase localization
    cf_err = np.zeros((N, 3), dtype=np.float32)
    for k in range(3):
        restored = Xn[:, k, :] - s_vec
        r_rest = np.sqrt(np.mean(restored ** 2, axis=-1) + 1e-12)
        others = [j for j in range(3) if j != k]
        other_rms = 0.5 * (ph_rms[:, others[0]] + ph_rms[:, others[1]])
        cf_err[:, k] = np.abs(r_rest - other_rms) / (other_rms + 0.1)

    # For SB phase localization: closed-loop 2nd harmonic elliptical projection along Clarke phase axes e_a, e_b, e_c
    # e_a = (1, 0), e_b = (-1/2, sqrt(3)/2), e_c = (-1/2, -sqrt(3)/2)
    ial = (2.0 / 3.0) * (ia - 0.5 * ib - 0.5 * ic)
    ibe = (1.0 / np.sqrt(3.0)) * (ib - ic)
    # Variance along each phase axis in alpha-beta plane
    axes_ab = [(1.0, 0.0), (-0.5, np.sqrt(3.0) / 2.0), (-0.5, -np.sqrt(3.0) / 2.0)]
    axis_var = np.zeros((N, 3), dtype=np.float32)
    for k, (ca, cb) in enumerate(axes_ab):
        proj = ial * ca + ibe * cb
        axis_var[:, k] = np.var(proj, axis=-1)
    # Also phase mean deviation from 1/3 * s_mean
    ph_mean = np.mean(Xn, axis=-1)
    bias_dev = np.abs(ph_mean - (np.sqrt(3.0) / 3.0) * m0[:, None])

    # 6 half-wave normalized RMS energies for T1..T6
    hw = np.zeros((N, 6), dtype=np.float32)
    for k in range(3):
        hw[:, 2 * k] = np.sqrt(np.mean(np.maximum(Xn[:, k, :], 0.0) ** 2, axis=-1) + 1e-12)
        hw[:, 2 * k + 1] = np.sqrt(np.mean(np.maximum(-Xn[:, k, :], 0.0) ** 2, axis=-1) + 1e-12)
    hw_norm = hw / (np.max(hw, axis=-1, keepdims=True) + 1e-6)

    for i in range(N):
        if r0[i] > tau_kcl:
            if rho_ac[i] > tau_ac:
                # Sensor Gain Drop (SG_A/B/C -> 22, 23, 24)
                k_star = int(np.argmin(cf_err[i]))
                preds[i] = 22 + k_star
            else:
                # Sensor DC Bias (SB_A/B/C -> 25, 26, 27)
                # Under ideal closed-loop FOC, phase mean converges to Delta_b/3; use max axis variance + slight dev tiebreak
                k_star = int(np.argmax(axis_var[i] + 0.5 * bias_dev[i]))
                preds[i] = 25 + k_star
        else:
            # IGBT OCF branch (Classes 0..21)
            below = np.where(hw_norm[i] < tau_oc)[0]
            if len(below) == 0:
                preds[i] = 0
            elif len(below) == 1:
                preds[i] = NAME_TO_IDX[SW_NAMES[below[0]]]
            else:
                # Pick two smallest half-wave energies
                two = np.argsort(hw_norm[i])[:2]
                two = sorted(two.tolist())
                key = f"{SW_NAMES[two[0]]}+{SW_NAMES[two[1]]}"
                preds[i] = NAME_TO_IDX[key]
    return preds


def calibrate_on_source(X_src_n: np.ndarray, y_src: np.ndarray):
    """严格仅在源域 S0-S2 上标定物理阈值 (tau_kcl, tau_oc)"""
    i0 = (X_src_n[:, 0, :] + X_src_n[:, 1, :] + X_src_n[:, 2, :]) / np.sqrt(3.0)
    r0 = np.sqrt(np.mean(i0 ** 2, axis=-1))
    non_sens_max = float(r0[y_src < 22].max())
    sens_min = float(r0[y_src >= 22].min())
    tau_kcl = 0.5 * (non_sens_max + sens_min)

    best_oc, best_acc = 0.25, -1.0
    m_igbt = (y_src < 22)
    for t_oc in np.linspace(0.05, 0.65, 61):
        p = predict_kcl_rule(X_src_n[m_igbt], tau_kcl=99.0, tau_oc=float(t_oc))
        acc = float(np.mean(p == y_src[m_igbt]))
        if acc > best_acc:
            best_acc, best_oc = acc, float(t_oc)
    p_all = predict_kcl_rule(X_src_n, tau_kcl=tau_kcl, tau_oc=best_oc)
    src_acc = float(np.mean(p_all == y_src) * 100.0)
    return tau_kcl, best_oc, src_acc


def eval_metrics_28(ys, ps):
    return {
        "acc": float(accuracy_score(ys, ps) * 100.0),
        "f1": float(f1_score(ys, ps, average="macro") * 100.0),
        "igbt_acc": float(accuracy_score(ys[ys < 22], ps[ys < 22]) * 100.0),
        "sens_acc": float(accuracy_score(ys[ys >= 22], ps[ys >= 22]) * 100.0),
        "bin_acc": float(np.mean((ps >= 22) == (ys >= 22)) * 100.0),
    }


def eval_online_rule(use_medlp: bool, tau_kcl: float, tau_oc: float):
    with h5py.File(os.path.join(PROJ_DIR, "dynamic_transient_streams.mat"), "r") as f:
        I_t1 = np.array(f["I_t1"], dtype=np.float32).T
        I_t14 = np.array(f["I_t14"], dtype=np.float32).T
    I_t1_n = add_stream_emi_and_drift(I_t1, snr_db=10.0, impulse_prob=0.015, impulse_amp=3.0, seed=2026)
    I_t14_n = add_stream_emi_and_drift(I_t14, snr_db=10.0, impulse_prob=0.015, impulse_amp=3.0, seed=2027)

    out = {}
    for case_name, I_stream, tgt in [("case1_T1", I_t1_n, 1), ("case2_T1_T4", I_t14_n, 9)]:
        t_grid = np.arange(80.0, 260.0 + 1e-6, 0.5)
        segs = []
        for t_ms in t_grid:
            end_idx = int(round(t_ms * 20.0))
            segs.append(I_stream[end_idx - 500:end_idx, :].T)
        segs = np.stack(segs, axis=0)
        Xn = preprocess_signals(segs, use_medlp=use_medlp)
        preds = predict_kcl_rule(Xn, tau_kcl=tau_kcl, tau_oc=tau_oc)
        st = calc_stats(t_grid, preds, 200.0, tgt)
        pre_ok = st["pre_total_frames"] - st["pre_false_frames"]
        post_ok = round(85 * st["post_steady_acc_pct"] / 100.0)
        st["op_acc_pct"] = round((pre_ok + post_ok) / 325.0 * 100.0, 2)
        out[case_name] = st
    return out


def main():
    X_hard, y_hard, d_hard = load_hard_mat(os.path.join(PROJ_DIR, "hard_invdg_28class.mat"), win_ms=25, fs=20000)
    src_m, h1_m, h2_m = np.isin(d_hard, [0, 1, 2]), (d_hard == 3), (d_hard == 4)

    # Load all real benchmarks
    Xg, yg, dg = load_gpvs_real(os.path.join(PROJ_DIR, "real_datasets", "gpvs_real_benchmark.npz"))
    keep_g = (yg == 0) | ((yg == 1) & (dg == 1)) | (yg == 2)
    X_gpvs, y_gpvs = Xg[keep_g][:, :, :250], yg[keep_g]

    mat_itsc = sio.loadmat(os.path.join(PROJ_DIR, "real_datasets", "gh_itsc", "ITSC-main", "dataset", "RAWData_ITSC.mat"))
    reps_hlt = mat_itsc["itsc"][0, 0]["ITSC_HLT"][0, 0]
    X_itsc_25 = np.stack([reps_hlt[rn].astype(np.float32)[s:s+25].T for rn in reps_hlt.dtype.names for s in range(500, 4500, 100)], axis=0)
    X_itsc_33 = np.stack([reps_hlt[rn].astype(np.float32)[s:s+33].T for rn in reps_hlt.dtype.names for s in range(500, 4500, 100)], axis=0)

    al25, al10, rev25 = [], [], []
    for p in sorted(glob.glob(os.path.join(PROJ_DIR, "real_datasets", "kaist_pmsm_100khz", "*.tdms"))):
        tag = os.path.basename(p).split("_")[0]
        tf = nptdms.TdmsFile.read(p)
        X_raw = np.stack([c[:350000].astype(np.float32) for c in tf["Log"].channels()], axis=0)
        if tag in ("1.5kW", "3.0kW"):
            rev25.append(np.stack([X_raw[:, s:s+2500:5] for s in range(10000, 10000 + 100*3000, 3000)], axis=0))
            X_al = X_raw * np.array([-1.0, 1.0, 1.0], dtype=np.float32)[:, None]
        else:
            X_al = X_raw
        al25.append(np.stack([X_al[:, s:s+2500:5] for s in range(10000, 10000 + 100*3000, 3000)], axis=0))
        al10.append(np.stack([X_al[:, s:s+1000:5] for s in range(10000, 10000 + 100*3000, 3000)], axis=0))
    X_k25, X_k10, X_krev = np.concatenate(al25, 0), np.concatenate(al10, 0), np.concatenate(rev25, 0)

    EMI_LEVELS = [
        ("Clean",        np.inf, 0.000, 0.0),
        ("10dB+1.0%EMI", 10.0,   0.010, 2.5),
        ("6dB+2.0%EMI",  6.0,    0.020, 3.5),
        ("3dB+3.5%EMI",  3.0,    0.035, 4.0),
        ("0dB+5.0%EMI",  0.0,    0.050, 5.0),
    ]
    emi_raw = {}
    for lvl, snr, ip, ia in EMI_LEVELS:
        emi_raw[lvl] = X_hard[h2_m] if lvl == "Clean" else add_impulsive_emi_and_awgn(X_hard[h2_m], snr, ip, ia, rng=np.random.default_rng(999))

    configs = [
        ("KCL-Rule (Raw, Src-Calib)",      False, None),
        ("KCL-Rule + MedLP (Src-Calib)",   True,  None),
        ("KCL-Rule + MedLP (Oracle-tau)",  True,  0.26),
    ]

    results = {}
    for cname, use_medlp, override_tau in configs:
        X_src_n = preprocess_signals(X_hard[src_m], use_medlp=use_medlp)
        tau_kcl_src, tau_oc, src_acc = calibrate_on_source(X_src_n, y_hard[src_m])
        tau_kcl = override_tau if override_tau is not None else tau_kcl_src

        # Measure single-sample CPU latency (200 runs)
        x_one = X_hard[h1_m][:1]
        t0 = time.perf_counter()
        for _ in range(200):
            _ = predict_kcl_rule(preprocess_signals(x_one, use_medlp=use_medlp), tau_kcl, tau_oc)
        lat_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

        m_h1 = eval_metrics_28(y_hard[h1_m], predict_kcl_rule(preprocess_signals(X_hard[h1_m], use_medlp), tau_kcl, tau_oc))
        m_h2 = eval_metrics_28(y_hard[h2_m], predict_kcl_rule(preprocess_signals(X_hard[h2_m], use_medlp), tau_kcl, tau_oc))
        m_h3 = eval_metrics_28(y_hard[h2_m], predict_kcl_rule(preprocess_signals(emi_raw["3dB+3.5%EMI"], use_medlp), tau_kcl, tau_oc))

        emi_curve = {}
        for lvl, *_ in EMI_LEVELS:
            ps_e = predict_kcl_rule(preprocess_signals(emi_raw[lvl], use_medlp), tau_kcl, tau_oc)
            emi_curve[lvl] = float(accuracy_score(y_hard[h2_m], ps_e) * 100.0)

        # Real-HW zero-shot
        pg = predict_kcl_rule(preprocess_signals(X_gpvs, use_medlp), tau_kcl, tau_oc)
        mg = np.zeros_like(pg); mg[(pg >= 1) & (pg <= 21)] = 1; mg[pg >= 22] = 2
        acc_gpvs = float(accuracy_score(y_gpvs, mg) * 100.0)
        f0_gpvs = float(np.mean(mg[y_gpvs == 0] == 0) * 100.0)
        f1l_gpvs = float(np.mean(mg[y_gpvs == 1] == 1) * 100.0)
        f2_gpvs = float(np.mean(mg[y_gpvs == 2] == 2) * 100.0)

        acc_itsc25 = float(np.mean(predict_kcl_rule(preprocess_signals(X_itsc_25, use_medlp), tau_kcl, tau_oc) == 0) * 100.0)
        acc_itsc33 = float(np.mean(predict_kcl_rule(preprocess_signals(X_itsc_33, use_medlp), tau_kcl, tau_oc) == 0) * 100.0)
        acc_k25 = float(np.mean(predict_kcl_rule(preprocess_signals(X_k25, use_medlp), tau_kcl, tau_oc) == 0) * 100.0)
        acc_k10 = float(np.mean(predict_kcl_rule(preprocess_signals(X_k10, use_medlp), tau_kcl, tau_oc) == 0) * 100.0)
        p_rev = predict_kcl_rule(preprocess_signals(X_krev, use_medlp), tau_kcl, tau_oc)
        acc_krev = float(np.mean(p_rev >= 22) * 100.0)
        sw_fa_rev = float(np.mean((p_rev >= 1) & (p_rev <= 21)) * 100.0)
        macro_4 = float(np.mean([acc_gpvs, acc_itsc25, acc_k25, acc_krev]))

        online = eval_online_rule(use_medlp, tau_kcl, tau_oc)

        results[cname] = {
            "params": 0, "cpu_ms": round(lat_ms, 2),
            "tau_kcl": round(tau_kcl, 4), "tau_oc": round(tau_oc, 4), "src_acc": round(src_acc, 2),
            "H1": m_h1, "H2": m_h2, "H3": m_h3,
            "Avg_Hard_Acc": round((m_h1["acc"] + m_h2["acc"] + m_h3["acc"]) / 3.0, 2),
            "Avg_Hard_F1": round((m_h1["f1"] + m_h2["f1"] + m_h3["f1"]) / 3.0, 2),
            "EMI_Curve": {k: round(v, 2) for k, v in emi_curve.items()},
            "Real_HW": {
                "GPVS_3cls": round(acc_gpvs, 2), "GPVS_f0": round(f0_gpvs, 2),
                "GPVS_f1l": round(f1l_gpvs, 2), "GPVS_f2": round(f2_gpvs, 2),
                "ITSC_25ms": round(acc_itsc25, 2), "ITSC_33ms": round(acc_itsc33, 2),
                "KAIST_Al25": round(acc_k25, 2), "KAIST_Al10": round(acc_k10, 2),
                "KAIST_CTRev": round(acc_krev, 2), "KAIST_CTRev_SwFA": round(sw_fa_rev, 2),
                "Macro_4Task": round(macro_4, 2),
            },
            "Online": online,
        }
        print(f"\n=== {cname} (tau_kcl={tau_kcl:.3f}, tau_oc={tau_oc:.2f}, Src={src_acc:.1f}%, {lat_ms:.2f}ms) ===")
        print(f"  Hard-InvDG: H1={m_h1['acc']:.2f}/{m_h1['f1']:.2f} | H2={m_h2['acc']:.2f}/{m_h2['f1']:.2f} | H3={m_h3['acc']:.2f}/{m_h3['f1']:.2f} | Avg={results[cname]['Avg_Hard_Acc']:.2f}/{results[cname]['Avg_Hard_F1']:.2f} | Sens={m_h2['sens_acc']:.1f}/{m_h3['sens_acc']:.1f}")
        print(f"  EMI Curve : {results[cname]['EMI_Curve']}")
        print(f"  Real-HW   : GPVS={acc_gpvs:.2f}(F0:{f0_gpvs:.0f}/F1L:{f1l_gpvs:.0f}/F2:{f2_gpvs:.0f}) | ITSC25={acc_itsc25:.2f} ITSC33={acc_itsc33:.2f} | KAl25={acc_k25:.2f} KAl10={acc_k10:.2f} | KRev={acc_krev:.2f}(SwFA:{sw_fa_rev:.1f}) | 4Task={macro_4:.2f}")
        print(f"  Online T1 : FA={online['case1_T1']['pre_false_frames']}/240 ({online['case1_T1']['pre_fpr_pct']}%) delay={online['case1_T1']['detection_delay_ms']}ms OpAcc={online['case1_T1']['op_acc_pct']}%")
        print(f"  Online T14: FA={online['case2_T1_T4']['pre_false_frames']}/240 ({online['case2_T1_T4']['pre_fpr_pct']}%) delay={online['case2_T1_T4']['detection_delay_ms']}ms OpAcc={online['case2_T1_T4']['op_acc_pct']}%")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
