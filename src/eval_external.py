"""
Deterministic Target-Free Evaluation Across Five Public External Hardware/HIL Platforms
=======================================================================================
Reproduces Table 7, Table 8, and the Sevilla HIL606 cid=46 active-grid audit when the
five public third-party datasets are placed under --external-dir:
  - gpvs_real_benchmark.npz                  (GPVS-Faults, DOI: 10.17632/n76t439f65.1)
  - gh_itsc/.../RAWData_ITSC.mat             (ITSC IM,     DOI: 10.1016/j.measurement.2023.113680)
  - kaist_pmsm_100khz/*.tdms                 (KAIST PMSM,  DOI: 10.1016/j.dib.2023.108952)
  - zenodo_20484338/id_mea_2_parsed.npz      (Sevilla HIL, DOI: 10.5281/zenodo.20484338)
  - superpv_7362941/Test_SAH.mat, Test_SAL.mat (SUPER PV,  DOI: 10.5281/zenodo.7362941)

Usage:
  python src/eval_external.py --external-dir /path/to/downloaded_external_datasets
"""
import argparse
import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from dataset import park_vector_normalize, time_resample
from models_v3 import PhysEqKCLNet

SEEDS = [42, 102, 202, 302, 402]


def norm_256(X: np.ndarray) -> np.ndarray:
    return park_vector_normalize(time_resample(X.astype(np.float32), out_len=256)).astype(np.float32)


def pred_physeq(models, X_norm: np.ndarray, bs: int = 128):
    outs = []
    for m in models:
        ps = []
        with torch.no_grad():
            for i in range(0, len(X_norm), bs):
                xb = torch.from_numpy(X_norm[i:i + bs])
                ps.append(m(xb)[0].argmax(dim=1).numpy())
        outs.append(np.concatenate(ps))
    return outs


def eval_superpv_stream(models, mat_path: Path, target_cls: int, win_ms: float = 20.0):
    arr = sio.loadmat(str(mat_path))["opvar"].astype(np.float64)
    t = arr[0] - arr[0, 0]
    armed = arr[1]
    n_end = int(np.where(armed < 0.5)[0][0]) if np.any(armed < 0.5) else arr.shape[1]
    t, en_red, flt_on = t[:n_end], arr[5, :n_end], arr[48, :n_end]
    I = np.stack([arr[13, :n_end], arr[14, :n_end], arr[15, :n_end]], axis=1).astype(np.float32)
    fs = 1.0 / float(np.median(np.diff(t)))
    t_flt = float(t[np.where(flt_on > 0.5)[0][0]])
    t_red = float(t[np.where(en_red > 0.5)[0][0]])

    win_pts = int(round(win_ms * fs / 1000.0))
    t_grid = np.arange(win_ms / 1000.0, float(t[-1]) - 0.001 + 1e-9, 0.0005)
    segs = []
    for tg in t_grid:
        ei = max(win_pts, min(len(t), int(np.searchsorted(t, tg))))
        segs.append(I[ei - win_pts:ei, :].T)
    X_norm = norm_256(np.stack(segs, axis=0))

    vis_m = (t_grid >= t_flt) & (t_grid <= t_red + win_ms / 1000.0)
    pre_m = t_grid < t_flt
    rec_m = t_grid > t_red + win_ms / 1000.0 + 0.005

    preds_list = pred_physeq(models, X_norm)
    purs, wrs, lats, pre_hlt, rec_hlt = [], [], [], [], []
    for p in preds_list:
        pre_hlt.append(float((p[pre_m] == 0).mean() * 100.0))
        rec_hlt.append(float((p[rec_m] == 0).mean() * 100.0))
        sub = p[vis_m]
        sub_t = (t_grid[vis_m] - t_flt) * 1000.0
        nonh = sub[sub != 0]
        purs.append(float((nonh == target_cls).mean() * 100.0) if len(nonh) else 0.0)
        wrs.append(float(np.sum((sub != 0) & (sub != target_cls))))
        hit = np.where(sub == target_cls)[0]
        if len(hit):
            lats.append(float(sub_t[hit[0]]))
    return {
        "pre_hlt_mean": round(float(np.mean(pre_hlt)), 2),
        "rec_hlt_mean": round(float(np.mean(rec_hlt)), 2),
        "purity_mean": round(float(np.mean(purs)), 2),
        "wrong_frames_mean": round(float(np.mean(wrs)), 2),
        "latency_ms_mean": round(float(np.mean(lats)), 2) if lats else None,
        "pure_window_ms": round((t_red - t_flt) * 1000.0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--external-dir", type=str, required=True, help="Directory containing downloaded public external datasets")
    args = ap.parse_args()
    ext = Path(args.external_dir)

    models = []
    for s in SEEDS:
        m = PhysEqKCLNet(28, 3)
        m.load_state_dict(torch.load(REPO_DIR / "weights" / "main" / f"physeq_kclnet_seed{s}.pt", map_location="cpu"))
        m.eval()
        models.append(m)

    summary = {}
    gpvs_p = ext / "gpvs_real_benchmark.npz"
    if gpvs_p.exists():
        d = np.load(gpvs_p)
        keep = (d["y"] == 0) | ((d["y"] == 1) & (d["domain"] == 1)) | (d["y"] == 2)
        Xn, yg = norm_256(d["X_iabc"][keep][:, :, :250]), d["y"][keep]
        accs = []
        for p in pred_physeq(models, Xn):
            mp = np.zeros_like(p); mp[(p >= 1) & (p <= 21)] = 1; mp[p >= 22] = 2
            accs.append(accuracy_score(yg, mp) * 100.0)
        summary["GPVS_3Cls"] = [round(float(np.mean(accs)), 2), round(float(np.std(accs, ddof=1)), 2)]

    itsc_p = ext / "gh_itsc" / "ITSC-main" / "dataset" / "RAWData_ITSC.mat"
    if itsc_p.exists():
        reps = sio.loadmat(str(itsc_p))["itsc"][0, 0]["ITSC_HLT"][0, 0]
        X_itsc = np.stack([reps[rn].astype(np.float32)[s:s + 25].T for rn in reps.dtype.names for s in range(500, 4500, 100)], axis=0)
        accs = [float((p == 0).mean() * 100.0) for p in pred_physeq(models, norm_256(X_itsc))]
        summary["ITSC_25ms"] = [round(float(np.mean(accs)), 2), round(float(np.std(accs, ddof=1)), 2)]

    kaist_files = sorted(glob.glob(str(ext / "kaist_pmsm_100khz" / "*.tdms")))
    if kaist_files:
        import nptdms
        al25, rev25 = [], []
        for fp in kaist_files:
            tag = Path(fp).name.split("_")[0]
            chans = nptdms.TdmsFile.read(fp)["Log"].channels()
            Xr = np.stack([c[:350000].astype(np.float32) for c in chans], axis=0)
            if tag in ("1.5kW", "3.0kW"):
                rev25.append(np.stack([Xr[:, s:s + 2500:5] for s in range(10000, 310000, 3000)], axis=0))
                Xa = Xr * np.array([-1.0, 1.0, 1.0], dtype=np.float32)[:, None]
            else:
                Xa = Xr
            al25.append(np.stack([Xa[:, s:s + 2500:5] for s in range(10000, 310000, 3000)], axis=0))
        a_hlt = [float((p == 0).mean() * 100.0) for p in pred_physeq(models, norm_256(np.concatenate(al25, axis=0)))]
        a_rev = [float((p >= 22).mean() * 100.0) for p in pred_physeq(models, norm_256(np.concatenate(rev25, axis=0)))]
        summary["KAIST_Hlt"] = [round(float(np.mean(a_hlt)), 2), round(float(np.std(a_hlt, ddof=1)), 2)]
        summary["KAIST_CTRev"] = [round(float(np.mean(a_rev)), 2), round(float(np.std(a_rev, ddof=1)), 2)]

    hil_p = ext / "zenodo_20484338" / "id_mea_2_parsed.npz"
    if hil_p.exists():
        dz = np.load(hil_p, allow_pickle=True)
        Xa, ya = dz["X"], dz["y"]
        ma = np.max(np.abs(Xa), axis=(1, 2))
        vm = (ma > 1.0) & (ma < 50000.0)
        i_hlt = np.where((ya == 0) & vm)[0]; i_hlt = i_hlt[np.linspace(0, len(i_hlt) - 1, 2000, dtype=int)]
        i_grd = np.where(np.isin(ya, [12, 20, 21, 31, 39, 40, 41]) & vm)[0]; i_grd = i_grd[np.linspace(0, len(i_grd) - 1, 1500, dtype=int)]
        a_hg = [float(((p == 0) | (p >= 22)).mean() * 100.0) for p in pred_physeq(models, norm_256(Xa[np.concatenate([i_hlt, i_grd])]))]
        rms = np.sqrt(np.mean(Xa ** 2, axis=-1))
        rat = rms.min(axis=-1) / (rms.max(axis=-1) + 1e-6)
        i13, i14, i15 = [np.where((ya == c) & vm & (rat < 0.25))[0] for c in (13, 14, 15)]
        y_op = np.concatenate([np.full(len(i13), 7), np.full(len(i14), 16), np.full(len(i15), 21)])
        a_op = [float((p == y_op).mean() * 100.0) for p in pred_physeq(models, norm_256(Xa[np.concatenate([i13, i14, i15])]))]
        a_daq = [float((p >= 22).mean() * 100.0) for p in pred_physeq(models, norm_256(Xa[(ya == 0) & (ma >= 50000.0)]))]
        X46n = norm_256(Xa[(ya == 46) & vm])
        a_46_sw = [float(((p >= 1) & (p <= 21)).mean() * 100.0) for p in pred_physeq(models, X46n)]
        summary["HIL606_HltGrid"] = [round(float(np.mean(a_hg)), 2), round(float(np.std(a_hg, ddof=1)), 2)]
        summary["HIL606_OpenPh_3Leg"] = [round(float(np.mean(a_op)), 2), round(float(np.std(a_op, ddof=1)), 2)]
        summary["HIL606_DAQ_Overflow"] = [round(float(np.mean(a_daq)), 2), round(float(np.std(a_daq, ddof=1)), 2)]
        summary["HIL606_cid46_SwitchPred"] = [round(float(np.mean(a_46_sw)), 2), round(float(np.std(a_46_sw, ddof=1)), 2)]

    spv_dir = ext / "superpv_7362941"
    if (spv_dir / "Test_SAH.mat").exists() and (spv_dir / "Test_SAL.mat").exists():
        summary["SUPER_PV_W20_SAH"] = eval_superpv_stream(models, spv_dir / "Test_SAH.mat", target_cls=1, win_ms=20.0)
        summary["SUPER_PV_W20_SAL"] = eval_superpv_stream(models, spv_dir / "Test_SAL.mat", target_cls=2, win_ms=20.0)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
