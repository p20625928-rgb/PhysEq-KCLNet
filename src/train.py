"""
From-Scratch 5-Seed Training Script under Unified Source-Only DG Protocol
=========================================================================
Trains PhysEq-KCLNet or any neural baseline strictly on Simulink steady sources
S0-S2 (1,680 windows, 28 classes) with fixed random seeds [42, 102, 202, 302, 402],
55 epochs AdamW + CosineAnnealingLR, zero target-domain samples or tuning.

Usage:
  python src/train.py --model physeq_kclnet --seeds 42 102 202 302 402
  python src/train.py --model patchtst --seeds 42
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from ensure_data import ensure_data_file
from models_extra import CachedTrainDataset, DANNGNSymNet, DMDGNBaseline, PatchTSTClassifier
from models_pe_baselines import LiuTransNet, ParkPolarClassic, STLNetSymAug
from models_v2 import DANNNetV2, MultiScaleResNet1D, cross_domain_supcon_loss, orthogonality_loss
from models_v3 import PhysEqKCLNet

DEFAULT_SEEDS = [42, 102, 202, 302, 402]


def build_model(name: str):
    if name == "physeq_kclnet":
        return PhysEqKCLNet(28, 3), 2.0e-3, 64
    if name == "dann_gn_sym":
        return DANNGNSymNet(28, 3), 1.8e-3, 64
    if name == "patchtst":
        return PatchTSTClassifier(num_classes=28), 1.8e-3, 96
    if name == "dmdgn":
        return DMDGNBaseline(28, 3), 1.8e-3, 96
    if name == "dann":
        return DANNNetV2(28, 3), 1.8e-3, 96
    if name == "resnet1d":
        return MultiScaleResNet1D(28, 3), 1.8e-3, 96
    if name == "stlnet_symaug":
        return STLNetSymAug(28), 1.8e-3, 96
    if name == "liu_transnet":
        return LiuTransNet(28), 1.8e-3, 96
    if name == "park_polar":
        return ParkPolarClassic(28), 2.0e-3, 96
    raise ValueError(f"Unknown model: {name}")


def predict_np(model, X_arr, is_dann=False, bs=256):
    model.eval()
    ps = []
    with torch.no_grad():
        for i in range(0, len(X_arr), bs):
            xb = torch.from_numpy(X_arr[i:i + bs].astype(np.float32))
            out = model(xb, 0.0) if is_dann else model(xb)
            lg = out[0] if isinstance(out, tuple) else out
            ps.append(lg.argmax(dim=1).numpy())
    return np.concatenate(ps)


def train_one_seed(model_name: str, seed: int, epochs: int, data, out_dir: Path):
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()

    model, lr, bs = build_model(model_name)
    is_dann = model_name in ("dann", "dmdgn", "dann_gn_sym")
    ds = CachedTrainDataset(data["X_src"], data["y_src"], data["d_src"])
    ld = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = []
    for ep in range(epochs):
        model.train()
        p_prog = ep / max(1, epochs - 1)
        grl_alpha = float(2.0 / (1.0 + np.exp(-10.0 * p_prog)) - 1.0)
        tot_loss, n_b = 0.0, 0
        for xb, yb, db in ld:
            opt.zero_grad()
            if model_name == "physeq_kclnet":
                logits, zf, zd, d_log, zc, kl, eq_kl = model(xb)
                loss = (
                    ce(logits, yb)
                    + 0.30 * cross_domain_supcon_loss(zc, yb, db)
                    + 0.20 * orthogonality_loss(zf, zd)
                    + 0.10 * F.cross_entropy(d_log, db)
                    + 0.40 * F.binary_cross_entropy_with_logits(kl, (yb >= 22).float())
                    + 0.25 * eq_kl
                )
            elif model_name == "dann_gn_sym":
                logits, _, d_log, eq_kl = model(xb, grl_alpha)
                loss = ce(logits, yb) + 0.15 * F.cross_entropy(d_log, db) + 0.25 * eq_kl
            elif model_name in ("dann", "dmdgn"):
                logits, _, d_log = model(xb, grl_alpha)
                loss = ce(logits, yb) + 0.15 * F.cross_entropy(d_log, db)
            else:
                out = model(xb)
                logits = out[0] if isinstance(out, tuple) else out
                loss = ce(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        history.append(round(tot_loss / max(1, n_b), 4))

    ckpt_path = out_dir / f"{model_name}_retrain_seed{seed}.pt"
    torch.save(model.state_dict(), ckpt_path)

    res = {}
    for dn, xk, yk in [("Hard-T1", "X_h1", "y_h1"), ("Hard-T2", "X_h2", "y_h2"), ("Hard-T3", "X_h3", "y_h2"), ("0dB_5pct_EMI", "X_0db", "y_h2")]:
        pr = predict_np(model, data[xk], is_dann=is_dann)
        res[dn] = {
            "acc": round(float(accuracy_score(data[yk], pr) * 100.0), 2),
            "macro_f1": round(float(f1_score(data[yk], pr, average="macro") * 100.0), 2),
        }
    avg = np.mean([res["Hard-T1"]["acc"], res["Hard-T2"]["acc"], res["Hard-T3"]["acc"]])
    rec = {
        "model": model_name,
        "seed": seed,
        "epochs": epochs,
        "elapsed_sec": round(time.time() - t0, 1),
        "avg_T1_T3": round(float(avg), 2),
        "metrics": res,
        "train_loss_curve": history,
    }
    print(f"  [Seed {seed}] H1={res['Hard-T1']['acc']:.2f}% | H2={res['Hard-T2']['acc']:.2f}% | H3={res['Hard-T3']['acc']:.2f}% | Avg={avg:.2f}% | 0dB={res['0dB_5pct_EMI']['acc']:.2f}% ({rec['elapsed_sec']}s)")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="physeq_kclnet",
                    choices=["physeq_kclnet", "dann_gn_sym", "patchtst", "dmdgn", "dann", "resnet1d", "stlnet_symaug", "liu_transnet", "park_polar"])
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--out-dir", type=str, default=str(REPO_DIR / "logs" / "retrained_runs"))
    args = ap.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = ensure_data_file(REPO_DIR / "data", "hard_invdg_benchmark.npz")
    data = np.load(data_path)

    print(f"=== Training {args.model} | seeds={args.seeds} | epochs={args.epochs} ===")
    runs = [train_one_seed(args.model, s, args.epochs, data, out_dir) for s in args.seeds]
    avgs = [r["avg_T1_T3"] for r in runs]
    summary = {"model": args.model, "seeds": args.seeds, "avg_mean": round(float(np.mean(avgs)), 2), "avg_std": round(float(np.std(avgs, ddof=1)) if len(avgs) > 1 else 0.0, 2), "runs": runs}
    log_file = out_dir / f"{args.model}_retrain_summary.json"
    log_file.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print(f"=== Mean Hard-InvDG Avg: {summary['avg_mean']:.2f} +/- {summary['avg_std']:.2f}% -> saved {log_file} ===")


if __name__ == "__main__":
    main()
