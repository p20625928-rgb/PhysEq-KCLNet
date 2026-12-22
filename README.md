# PhysEq-KCLNet: Reproducibility Package

Official code, pretrained five-seed weights, fixed random seeds, complete sample manifest and splits, per-experiment logs, and one-command main-table reproduction scripts accompanying the manuscript:

> **Domain-Generalizable Diagnosis of Inverter Switch and Current-Sensor Faults Using Kirchhoff-Consistency Gating and Exact Phase Equivariance**
>
> Yuanyuan Jiang and Weile Sun, School of Electrical and Information Engineering, Anhui University of Science and Technology, Huainan 232001, China.

---

## 1. Repository Structure

```text
PhysEq-KCLNet/
├── README.md
├── LICENSE
├── requirements.txt
├── environment_verified.txt
├── data/
│   └── parts/                           # SHA-256-verified 3-MB chunks of hard_invdg_benchmark.npz (Hard-InvDG S0-S2, T1-T3, 0-dB/5% EMI, Online 4x Load-Step) and hard_invdg_28class.mat (20-kHz Simulink 28-class raw waveforms); auto-reassembled on first run by src/ensure_data.py
├── manifests/
│   ├── hard_invdg_sample_manifest.csv   # Sample-level manifest for all 3,640 benchmark instances + 722 online frames (with SHA-256 waveform hashes; 0 train-test overlap)
│   ├── splits_and_seeds.json            # Exact split counts, class balance, fixed 5 seeds [42, 102, 202, 302, 402], and unified training hyperparameters
│   └── external_platforms_manifest.json # Official DOIs, deterministic slicing protocols, and label mappings for all 5 public external platforms
├── weights/
│   ├── main/                            # 45 pretrained 5-seed checkpoints for all 9 neural methods in Table 6
│   ├── ablations/                       # 45 pretrained 5-seed checkpoints for all 9 ablation variants in Table 5
│   └── const_pert/                      # 10 pretrained 5-seed checkpoints for +/-20% retrained 27-constant perturbations in Table 9
├── logs/                                # 25 complete per-experiment & per-seed JSON/CSV logs covering Tables 4-9, Figs. 10 & 13, Supp. Tables S2-S9, seed-level stats, and Sevilla HIL606 cid=46 audit
└── src/
    ├── ensure_data.py                   # Transparent SHA-256-verified reassembly of chunked data/parts/ archives on first run
    ├── dataset.py                       # Raw loader, resampling, 95%-trimmed Park norm, domain randomization, impulsive EMI injection
    ├── models_v3.py                     # PhysEq-KCLNet (Stage 1 Morph-Wiener, Stage 2A/2B dual-manifold encoder, Stage 3A KCL FiLM gate, exact C3xZ2 Reynolds averaging)
    ├── models_v2.py                     # MultiScaleResNet1D, DANN, WDCNN, SupCon, orthogonality losses
    ├── models_pe_baselines.py           # Park-Polar, Liu-TransNet, STLNet-SymAug
    ├── models_extra.py                  # PatchTST, DMDGN, DANN+GN+Sym, all 9 ablation modules, and 27-constant perturbation wrapper
    ├── kcl_rule.py                      # Analytical KCL-Rule+MedLP baseline
    ├── reproduce_main_tables.py         # ONE-COMMAND LIVE REPRODUCTION of Proposition 2, Table 4, Table 5, Table 6, Table 9 + archived log audit
    ├── train.py                         # From-scratch 5-seed training under unified source-only protocol
    └── eval_external.py                 # Deterministic evaluation across all 5 public external hardware/HIL platforms (incl. Sevilla cid=46 audit)
```

---

## 2. Environment Setup

Tested on Python 3.11+ with CPU-only FP32 execution (no GPU required; see `environment_verified.txt`):

```bash
git clone https://github.com/p20625928-rgb/PhysEq-KCLNet.git
cd PhysEq-KCLNet
pip install -r requirements.txt
```

---

## 3. One-Command Live Reproduction of Main Benchmark & Tables

Run a single command from the repository root to live-verify **Proposition 2 equivariance**, **Main Table 6** (all 10 methods x 5 seeds + 0-dB/5% EMI), **Main Table 4** (online 4x load-step 2->8 N.m false alarms, lock time, and operational accuracy), **Main Table 5** (all 10 ablation variants x 5 seeds), **Main Table 9** (27-constant +/-20% retrained and zero-retraining inference perturbations), and the archived external/sensitivity logs:

```bash
# Fast mode (~2 min on CPU): Proposition 2 + Table 6 (all 10 methods x 5 seeds) + Table 4 + archived logs
python src/reproduce_main_tables.py --quick

# Full mode (~10 min on CPU): also live-evaluates all 9 ablations (Table 5) and 27-constant perturbations (Table 9)
python src/reproduce_main_tables.py
```

Both modes write a machine-readable verification report to `logs/reproduced_verification_report.json`.

---

## 4. From-Scratch Five-Seed Training

All models train strictly on steady-state simulated source domains `S0-S2` (`1,680` windows, `20` per class per source domain) for `55` epochs using fixed random seeds `[42, 102, 202, 302, 402]`, AdamW (`wd=2e-4`), CosineLR, and identical source domain randomization (zero target samples or early stopping):

```bash
# Train PhysEq-KCLNet across all 5 seeds
python src/train.py --model physeq_kclnet --seeds 42 102 202 302 402

# Train any baseline under the exact same protocol
python src/train.py --model patchtst --seeds 42 102 202 302 402
python src/train.py --model dann_gn_sym --seeds 42 102 202 302 402
```

---

## 5. Sample Manifest & Trajectory-Leakage-Free Splits

`manifests/hard_invdg_sample_manifest.csv` enumerates every benchmark instance (`3,640` Hard-InvDG instances from `2,940` independent Simulink trajectories plus `722` online sliding-window frames) with `trajectory_uid`, `split`, `class_id`, `fault_group`, `noise_profile`, and 16-hex `SHA-256` waveform fingerprints. `manifests/splits_and_seeds.json` confirms **`train_test_waveform_hash_overlap = 0`**.

---

## 6. External Hardware & HIL Platform Evaluation

To respect third-party redistribution licenses, raw external datasets are not bundled here. Complete five-seed evaluation logs are archived in `logs/external_*.json`. To re-run live inference on the five public platforms, download them from their official DOIs listed in `manifests/external_platforms_manifest.json`:

1. **GPVS-Faults (10 kHz)**: `https://doi.org/10.17632/n76t439f65.1`
2. **ITSC Induction Motor (1 kHz)**: `https://doi.org/10.1016/j.measurement.2023.113680`
3. **KAIST PMSMs (100 kHz)**: `https://doi.org/10.1016/j.dib.2023.108952`
4. **Sevilla 2-MW Typhoon HIL606 (1 kHz)**: `https://doi.org/10.5281/zenodo.20484338`
5. **EU H2020 SUPER PV Prototype (20 kHz)**: `https://doi.org/10.5281/zenodo.7362941`

Then execute:

```bash
python src/eval_external.py --external-dir /path/to/external_datasets
```

---

## 7. Per-Experiment Archived Logs (`logs/`)

| Manuscript Artifact | Archived Log File(s) |
|---|---|
| Table 4 & Table S6 (5-Seed Online 4x Load Step, 2->8 N.m) | `logs/online_loadstep_5seed_and_seedstats.json`, `logs/online_loadstep_400pct_stats.json`, `logs/patchtst_5seed_summary.json` |
| Table 5 & Table S2 (10-Variant Ablation + Seed-Level Stats) | `logs/online_loadstep_5seed_and_seedstats.json`, `logs/ablation_complete_5seed.json`, `logs/ablation_i0_5seed_raw.json`, `logs/ablation_wo_domain_5seed_summary.json` |
| Table 6 & Tables S4--S5 (10 Methods, Legacy Baselines, 5-Level EMI) | `logs/main_benchmark_raw_runs.json`, `logs/pe_baselines_5seed_raw.json`, `logs/rebuttal_models_5seed_raw.json`, `logs/patchtst_5seed_summary.json`, `logs/kcl_rule_baseline_summary.json` |
| Fig. 11(c) (Scalar Threshold Sweep) | `logs/kcl_scalar_threshold_sweep.json` |
| Table 7 (4 Steady External Platforms + DAQ + `cid=46`) | `logs/external_4platforms_6task_5seed_summary.json`, `logs/external_hil606_daq_overflow.json`, `logs/external_hil606_cid46_audit.json` |
| Table 8 & Table S8 (EU H2020 SUPER PV Online) | `logs/external_superpv_20khz_5seed_summary.json`, `logs/patchtst_5seed_summary.json` |
| Fig. 13 & Table S7 (125-Run Sensitivity) | `logs/hyperparam_sensitivity_125runs_raw.json`, `logs/hyperparam_sensitivity_125runs_table.csv` |
| Table 9 & Table S9 (27-Constant +/-20% Perturbation) | `logs/constant_perturbation_27consts_5seed_summary.json` |
