"""
One-Command Live Reproduction of Main Manuscript Results for PhysEq-KCLNet
==========================================================================
Evaluates released pretrained 5-seed checkpoints on data/hard_invdg_benchmark.npz
to live-reproduce:
  1. Proposition 2: Exact C3 x Z2 equivariance error (FP32 machine precision)
  2. Table 6      : 10-Method 5-Seed Hard-InvDG (H1, H2, H3, Avg, 0-dB/5% EMI)
  3. Table 4      : Online 4x Load-Step (2->8 N.m) Causal Sliding-Window Audit (Seed 42)
  4. Table 5      : 10-Variant 5-Seed Ablation Study (Hard-InvDG, 0-dB, Pre-FA)
  5. Table 9      : 27-Constant +/-20% Retrained & Zero-Retraining Perturbations
  6. Archived Logs: Summary verification for Tables 7, 8, Fig. 13, and HIL606 cid=46

Usage:
  python src/reproduce_main_tables.py
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from ensure_data import ensure_data_file
from kcl_rule import calibrate_on_source, predict_kcl_rule, preprocess_signals
from models_extra import (
    DANNGNSymNet,
    DMDGNBaseline,
    PatchTSTClassifier,
    PhysEqAblationVariant,
    PhysEqKCLNetParam,
    PhysEqNoI0Net,
    scale_consts,
)
from models_pe_baselines import LiuTransNet, ParkPolarClassic, STLNetSymAug
from models_v2 import DANNNetV2, MultiScaleResNet1D
from models_v3 import PhysEqKCLNet, apply_single_c3z2, build_c3z2_class_permutations

SEEDS = [42, 102, 202, 302, 402]


def predict_batch(model, X_arr: np.ndarray, is_dann: bool = False, bs: int = 64) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_arr), bs):
            xb = torch.from_numpy(X_arr[i:i + bs].astype(np.float32))
            out = model(xb, 0.0) if is_dann else model(xb)
            lg = out[0] if isinstance(out, tuple) else out
            preds.append(lg.argmax(dim=1).numpy())
    return np.concatenate(preds)


def eval_online_pair(model, t_grid, X_t1, X_t14, is_dann: bool = False):
    pre = t_grid < 200.0
    out = {}
    for key, Xs, tgt in [("T1", X_t1, 1), ("T14", X_t14, 9)]:
        ps = predict_batch(model, Xs, is_dann=is_dann, bs=64)
        pre_fa = int(np.sum(ps[pre] != 0))
        post_idx = np.where(t_grid >= 200.0)[0]
        lock_ms = None
        for k in range(len(post_idx) - 2):
            idxs = post_idx[k:k + 3]
            if np.all(ps[idxs] == tgt):
                lock_ms = float(t_grid[idxs[-1]] - 200.0)
                break
        steady = t_grid >= 218.0
        op_mask = pre | steady
        op_acc = float(np.mean(ps[op_mask] == np.where(pre[op_mask], 0, tgt)) * 100.0)
        out[key] = {"pre_fa": pre_fa, "lock_ms": lock_ms, "op_acc": round(op_acc, 2)}
    return out


def verify_equivariance(ckpt_path: Path, X_sample: np.ndarray) -> float:
    m = PhysEqKCLNet(num_classes=28, num_domains=3)
    m.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    m.eval()
    perm = build_c3z2_class_permutations()
    x = torch.from_numpy(X_sample[:16].astype(np.float32))
    with torch.no_grad():
        base = m(x)[0]
        max_err = 0.0
        for g in range(6):
            xg = apply_single_c3z2(x, g)
            lg = m(xg)[0].index_select(1, perm[g])
            err = float((lg - base).abs().max().item())
            max_err = max(max_err, err)
    return max_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Run Prop. 2 + Table 6 + Table 4 + archived-log verification (~2 min); omit to also run all 9 ablations (Table 5) and 27-constant perturbations (Table 9) (~10 min on CPU).")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(min(6, os.cpu_count() or 4))
    data_path = ensure_data_file(REPO_DIR / "data", "hard_invdg_benchmark.npz")
    data = np.load(data_path)
    X_src, y_src = data["X_src"], data["y_src"]
    X_h1, y_h1 = data["X_h1"], data["y_h1"]
    X_h2, y_h2 = data["X_h2"], data["y_h2"]
    X_h3, X_0db = data["X_h3"], data["X_0db"]
    X_on_t1, X_on_t14, t_grid = data["X_on_t1"], data["X_on_t14"], data["t_grid"]

    report = {}

    print("=" * 98)
    print("  PhysEq-KCLNet Reproducibility Audit (Live Inference on Released 5-Seed Weights)")
    print("=" * 98)

    # 1. Proposition 2 Equivariance Verification
    eq_err = verify_equivariance(REPO_DIR / "weights" / "main" / "physeq_kclnet_seed42.pt", X_h1)
    report["proposition2_equivariance_linf_error"] = eq_err
    print(f"\n[1] Proposition 2 Exact C3 x Z2 Equivariance Check: max ||f(g.x) - Pi_g f(x)||_inf = {eq_err:.2e}")

    # 2. Main Table 6 & Table 4 (10 Representative Methods)
    print("\n[2] Reproducing Main Table 6 (10 Methods x 5 Seeds) & Table 4 (Online 4x Load Step 2->8 N.m, Seed 42)")
    print("-" * 98)
    print(f"{'Method':16s} | {'Params(K)':>9s} | {'Hard-T1':>13s} | {'Hard-T2':>13s} | {'Hard-T3':>13s} | {'Avg(T1-T3)':>13s} | {'0dB/5% EMI':>11s} | {'Pre-FA':>7s}")
    print("-" * 98)

    # 2a. Analytical KCL-Rule+MedLP
    tau_kcl, tau_oc = calibrate_on_source(preprocess_signals(X_src, True), y_src)[:2]
    kr = {}
    for dn, Xa, ya in [("H1", X_h1, y_h1), ("H2", X_h2, y_h2), ("H3", X_h3, y_h2), ("0dB", X_0db, y_h2)]:
        pr = predict_kcl_rule(preprocess_signals(Xa, True), tau_kcl, tau_oc)
        kr[dn] = (accuracy_score(ya, pr) * 100.0, f1_score(ya, pr, average="macro") * 100.0)
    kr_avg = np.mean([kr["H1"][0], kr["H2"][0], kr["H3"][0]])
    pre = t_grid < 200.0
    fa1_kr = int(np.sum(predict_kcl_rule(preprocess_signals(X_on_t1, True), tau_kcl, tau_oc)[pre] != 0))
    fa14_kr = int(np.sum(predict_kcl_rule(preprocess_signals(X_on_t14, True), tau_kcl, tau_oc)[pre] != 0))
    print(f"{'KCL-Rule+MedLP':16s} | {0.0:9.1f} | {kr['H1'][0]:6.2f} / {kr['H1'][1]:4.1f} | {kr['H2'][0]:6.2f} / {kr['H2'][1]:4.1f} | {kr['H3'][0]:6.2f} / {kr['H3'][1]:4.1f} | {kr_avg:6.2f}        | {kr['0dB'][0]:6.2f}      | {fa1_kr:3d}/{fa14_kr:<3d}")
    report["table6_main"] = {"KCL-Rule+MedLP": {"H1": round(kr["H1"][0], 2), "H2": round(kr["H2"][0], 2), "H3": round(kr["H3"][0], 2), "Avg": round(kr_avg, 2), "EMI_0dB": round(kr["0dB"][0], 2), "PreFA_T1_T14": [fa1_kr, fa14_kr]}}

    main_specs = [
        ("Park-Polar",    lambda: ParkPolarClassic(28),            "park_polar_seed{}.pt",            False),
        ("Liu-TransNet",  lambda: LiuTransNet(28),                 "liu_transnet_seed{}.pt",          False),
        ("STLNet-SymAug", lambda: STLNetSymAug(28),                "stlnet_symaug_seed{}.pt",         False),
        ("ResNet1D",      lambda: MultiScaleResNet1D(28, 3),       "resnet1d_seed{}.pt",              False),
        ("DANN",          lambda: DANNNetV2(28, 3),                "dann_seed{}.pt",                  True),
        ("DMDGN",         lambda: DMDGNBaseline(28, 3),            "rebuttal_dmdgn_tie24_seed{}.pt",  True),
        ("PatchTST",      lambda: PatchTSTClassifier(num_classes=28), "patchtst_seed{}.pt",           False),
        ("DANN+GN+Sym",   lambda: DANNGNSymNet(28, 3),             "rebuttal_dann_gn_sym_seed{}.pt",  True),
        ("PhysEq-KCLNet", lambda: PhysEqKCLNet(28, 3),             "physeq_kclnet_seed{}.pt",         False),
    ]
    report["table4_online"] = {}
    for name, fn, pat, is_d in main_specs:
        h1s, h2s, h3s, e0s, avgs = [], [], [], [], []
        f1s = []
        n_params = None
        onl_s42 = None
        for s in SEEDS:
            m = fn()
            m.load_state_dict(torch.load(REPO_DIR / "weights" / "main" / pat.format(s), map_location="cpu"))
            m.eval()
            if n_params is None:
                n_params = sum(p.numel() for p in m.parameters()) / 1e3
            p1 = predict_batch(m, X_h1, is_d)
            p2 = predict_batch(m, X_h2, is_d)
            p3 = predict_batch(m, X_h3, is_d)
            p0 = predict_batch(m, X_0db, is_d)
            a1, a2, a3, a0 = accuracy_score(y_h1, p1)*100, accuracy_score(y_h2, p2)*100, accuracy_score(y_h2, p3)*100, accuracy_score(y_h2, p0)*100
            h1s.append(a1); h2s.append(a2); h3s.append(a3); e0s.append(a0); avgs.append((a1+a2+a3)/3.0)
            f1s.append(np.mean([f1_score(y_h1, p1, average="macro"), f1_score(y_h2, p2, average="macro"), f1_score(y_h2, p3, average="macro")])*100)
            if s == 42:
                onl_s42 = eval_online_pair(m, t_grid, X_on_t1, X_on_t14, is_d)
        fa_str = f"{onl_s42['T1']['pre_fa']:3d}/{onl_s42['T14']['pre_fa']:<3d}"
        print(f"{name:16s} | {n_params:9.1f} | {np.mean(h1s):5.2f}+/-{np.std(h1s,ddof=1):4.2f} | {np.mean(h2s):5.2f}+/-{np.std(h2s,ddof=1):4.2f} | {np.mean(h3s):5.2f}+/-{np.std(h3s,ddof=1):4.2f} | {np.mean(avgs):5.2f}+/-{np.std(avgs,ddof=1):4.2f} | {np.mean(e0s):5.2f}+/-{np.std(e0s,ddof=1):4.2f} | {fa_str}")
        report["table6_main"][name] = {
            "params_K": round(n_params, 1),
            "H1": [round(float(np.mean(h1s)), 2), round(float(np.std(h1s, ddof=1)), 2)],
            "H2": [round(float(np.mean(h2s)), 2), round(float(np.std(h2s, ddof=1)), 2)],
            "H3": [round(float(np.mean(h3s)), 2), round(float(np.std(h3s, ddof=1)), 2)],
            "Avg": [round(float(np.mean(avgs)), 2), round(float(np.std(avgs, ddof=1)), 2)],
            "Avg_F1": round(float(np.mean(f1s)), 2),
            "EMI_0dB": [round(float(np.mean(e0s)), 2), round(float(np.std(e0s, ddof=1)), 2)],
        }
        report["table4_online"][name] = onl_s42

    # 3. Table 5 Ablation Study (All 9 Ablated Variants x 5 Seeds)
    if not args.quick:
        print("\n[3] Reproducing Main Table 5 (9 Ablation Variants x 5 Seeds)")
        print("-" * 98)
        abl_specs = [
            ("w/o Equiv.",       lambda: PhysEqKCLNet(28, 3, use_equivariant=False),     "abl_wo_equiv_seed{}.pt"),
            ("BN Backbone",      lambda: PhysEqAblationVariant("bn", 28, 3),             "rebuttal_abl_bn_seed{}.pt"),
            ("w/o Polar",        lambda: PhysEqKCLNet(28, 3, use_polar=False),           "abl_wo_polar_seed{}.pt"),
            ("w/o Morph-Wiener", lambda: PhysEqAblationVariant("wo_denoise", 28, 3),     "rebuttal_abl_wo_denoise_seed{}.pt"),
            ("w/o IPEN",         lambda: PhysEqAblationVariant("wo_ipen", 28, 3),        "rebuttal_abl_wo_ipen_seed{}.pt"),
            ("w/o KCLGate",      lambda: PhysEqAblationVariant("wo_kclgate_only", 28, 3),"rebuttal_abl_wo_kclgate_only_seed{}.pt"),
            ("w/o Domain",       lambda: PhysEqKCLNet(28, 3),                            "abl_wo_domain_seed{}.pt"),
            ("w/o Expl. i0",     lambda: PhysEqNoI0Net(28, 3, strip_input_i0=False),     "abl_wo_explicit_i0_seed{}.pt"),
            ("Strip i0 (2S)",    lambda: PhysEqNoI0Net(28, 3, strip_input_i0=True),      "abl_strip_i0_2sens_seed{}.pt"),
        ]
        report["table5_ablation"] = {}
        for name, fn, pat in abl_specs:
            h1s, h2s, h3s, e0s, avgs = [], [], [], [], []
            fa_pair = None
            for s in SEEDS:
                m = fn()
                m.load_state_dict(torch.load(REPO_DIR / "weights" / "ablations" / pat.format(s), map_location="cpu"))
                m.eval()
                a1 = accuracy_score(y_h1, predict_batch(m, X_h1))*100
                a2 = accuracy_score(y_h2, predict_batch(m, X_h2))*100
                a3 = accuracy_score(y_h2, predict_batch(m, X_h3))*100
                a0 = accuracy_score(y_h2, predict_batch(m, X_0db))*100
                h1s.append(a1); h2s.append(a2); h3s.append(a3); e0s.append(a0); avgs.append((a1+a2+a3)/3.0)
                if s == 42:
                    o = eval_online_pair(m, t_grid, X_on_t1, X_on_t14)
                    fa_pair = [o["T1"]["pre_fa"], o["T14"]["pre_fa"]]
            print(f"{name:16s} | H1={np.mean(h1s):5.1f} | H2={np.mean(h2s):5.1f} | H3={np.mean(h3s):5.1f} | Avg={np.mean(avgs):5.1f}+/-{np.std(avgs,ddof=1):3.1f} | 0dB={np.mean(e0s):5.1f} | Pre-FA={fa_pair[0]}/{fa_pair[1]}")
            report["table5_ablation"][name] = {"H1": round(float(np.mean(h1s)), 2), "H2": round(float(np.mean(h2s)), 2), "H3": round(float(np.mean(h3s)), 2), "Avg": [round(float(np.mean(avgs)), 2), round(float(np.std(avgs, ddof=1)), 2)], "EMI_0dB": round(float(np.mean(e0s)), 2), "PreFA": fa_pair}

        # 4. Table 9: 27-Constant +/-20% Perturbation Audit (Retrained + Zero-Retraining Inference)
        print("\n[4] Reproducing Main Table 9 (27-Constant +/-20% Perturbation Robustness, 5 Seeds)")
        print("-" * 98)
        pert_cases = [
            ("Retrained All-27 (-20%)", ["s1", "s2", "s3"], 0.8, REPO_DIR / "weights" / "const_pert", "retrain_all_m20__s{}.pt"),
            ("Retrained All-27 (+20%)", ["s1", "s2", "s3"], 1.2, REPO_DIR / "weights" / "const_pert", "retrain_all_p20__s{}.pt"),
            ("Infer. Stage 1 (-20%)",   ["s1"],             0.8, REPO_DIR / "weights" / "main",       "physeq_kclnet_seed{}.pt"),
            ("Infer. Stage 1 (+20%)",   ["s1"],             1.2, REPO_DIR / "weights" / "main",       "physeq_kclnet_seed{}.pt"),
            ("Infer. All-27 (-20%)",    ["s1", "s2", "s3"], 0.8, REPO_DIR / "weights" / "main",       "physeq_kclnet_seed{}.pt"),
            ("Infer. All-27 (+20%)",    ["s1", "s2", "s3"], 1.2, REPO_DIR / "weights" / "main",       "physeq_kclnet_seed{}.pt"),
        ]
        report["table9_const_pert"] = {}
        for label, stages, fac, wdir, pat in pert_cases:
            cfg = scale_consts(stages, fac)
            avgs, e0s = [], []
            fa_pair = None
            for s in SEEDS:
                m = PhysEqKCLNetParam(28, 3, cfg=cfg)
                m.load_state_dict(torch.load(wdir / pat.format(s), map_location="cpu"), strict=True)
                m.apply_cfg(cfg)
                m.eval()
                a1 = accuracy_score(y_h1, predict_batch(m, X_h1))*100
                a2 = accuracy_score(y_h2, predict_batch(m, X_h2))*100
                a3 = accuracy_score(y_h2, predict_batch(m, X_h3))*100
                a0 = accuracy_score(y_h2, predict_batch(m, X_0db))*100
                avgs.append((a1+a2+a3)/3.0); e0s.append(a0)
                if s == 42:
                    o = eval_online_pair(m, t_grid, X_on_t1, X_on_t14)
                    fa_pair = [o["T1"]["pre_fa"], o["T14"]["pre_fa"]]
            print(f"{label:25s} | Hard-InvDG={np.mean(avgs):5.2f}+/-{np.std(avgs,ddof=1):4.2f} | 0dB={np.mean(e0s):5.2f}+/-{np.std(e0s,ddof=1):4.2f} | Pre-FA={fa_pair[0]}/{fa_pair[1]}")
            report["table9_const_pert"][label] = {"Avg": [round(float(np.mean(avgs)), 2), round(float(np.std(avgs, ddof=1)), 2)], "EMI_0dB": [round(float(np.mean(e0s)), 2), round(float(np.std(e0s, ddof=1)), 2)], "PreFA": fa_pair}

    # 5. Archived Logs Integrity Check (Tables 7, 8, Fig. 13, Sevilla cid=46)
    print("\n[5] Verifying Archived External & Sensitivity Logs (Tables 7, 8, Fig. 13, HIL606 cid=46)")
    ext_log = json.loads((REPO_DIR / "logs" / "external_4platforms_6task_5seed_summary.json").read_text(encoding="utf-8"))
    spv_log = json.loads((REPO_DIR / "logs" / "external_superpv_20khz_5seed_summary.json").read_text(encoding="utf-8"))
    cid46_log = json.loads((REPO_DIR / "logs" / "external_hil606_cid46_audit.json").read_text(encoding="utf-8"))
    m6 = ext_log["PhysEq-KCLNet"]["Macro_6Task"]
    spv_sal = spv_log["windows"]["W20ms"]["Test_SAL"]["methods"]["PhysEq-KCLNet"]
    print(f"  - Table 7 External 6-Task Mean (PhysEq-KCLNet): {m6['mean']:.2f} +/- {m6['std']:.2f}% (5 seeds)")
    print(f"  - Table 8 SUPER PV W=20ms SAL Purity/Wrong (PhysEq-KCLNet): {spv_sal['purity_mean']:.1f}% / {spv_sal['wrong_frm_mean']:.1f} (lat={spv_sal['lat_mean_ms']:.1f} ms)")
    print(f"  - Sevilla HIL606 cid=46 Audit (N={cid46_log['num_valid_frames']}): zero-clamp median={cid46_log['waveform_physics_comparison']['single_igbt_cid46_n1948']['zero_clamp_ratio_abs_lt_0p08_median']} (vs healthy [0.0547, 0.0391, 0.0508])")
    report["archived_external_check"] = {"table7_macro_6task": m6, "table8_superpv_w20_sal": spv_sal, "hil606_cid46_valid_frames": cid46_log["num_valid_frames"]}

    out_report = REPO_DIR / "logs" / "reproduced_verification_report.json"
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"\n[DONE] Live verification completed in {time.time() - t0:.1f}s -> saved {out_report.name}")


if __name__ == "__main__":
    main()
