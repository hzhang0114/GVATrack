# GVATrack: A Dual-Branch Re-Identification Architecture for Anti-UAV Tracking

Official PyTorch implementation of **GVATrack** (*Global Re-Identification, Verification, and Anchor-Gated Updating Tracker*), a shared-backbone dual-branch tracking framework for anti-UAV monitoring under tiny target scales, abrupt maneuvers, complex clutter, and prolonged out-of-view absence.

> **Repository Scope:** This repository contains clean, review-ready source code, locked inference configuration, source-group-disjoint split manifests, and unit tests. Datasets, trained checkpoints, and raw evaluation logs are intentionally excluded.

---

## Architecture & Paper-to-Code Mapping

GVATrack builds upon a frozen 8-layer **MixFormerV2-B** backbone (`58.86 M` parameters) shared between a lightweight local tracking branch (`288×288`) and an on-demand global re-identification branch (`512×640`), explicitly decoupling **target re-localization** from **online template updating**:

| Paper Section | Component | Trainable Params | Source File |
| :--- | :--- | :---: | :--- |
| **Sec. 3.1** | Shared Frozen Backbone Adapter (`2D Pos-Interp` 18×18→32×40, blocks `2, 5, 7`, 1D edge stats & 13-dim causal scalars) | 0 (Frozen `58.86 M`) | [`gvatrack/backbone/mv2_adapter.py`](gvatrack/backbone/mv2_adapter.py) |
| **Sec. 3.1** | **TC-GRN**: Target-Conditioned Global Re-Identification Network (DPG Eq. 1, Spatial Prior Eq. 2, LCR + 3-stage SPD + Residual Gate Eq. 3, FiLM P2–P5 pyramid, PANet, decoupled DFL head) | `8.17 M` | [`gvatrack/models/tc_grn.py`](gvatrack/models/tc_grn.py) |
| **Sec. 3.2** | **CCV**: Candidate Consistency Verification (clean `(z0, z0)` verification, 4-head MHA Eq. 4, unprojected cosine stats + 13-dim scalars, temp/bias calibration Eq. 5, decoupled presence hysteresis Eq. 6) | `0.56 M` | [`gvatrack/models/ccv.py`](gvatrack/models/ccv.py) |
| **Sec. 3.3** | **AGT**: Anchor-Gated Template Update (symmetric `(z0, z0)` / `(z0, zk)` anchor similarity, resync priority reset, temporal stability & anchor cosine gating Eq. 7) | `0` | [`gvatrack/models/agt.py`](gvatrack/models/agt.py) |
| **Sec. 3.1–3.3** | Closed-Loop Dual-Branch Tracker Engine & Ablation Modes | — | [`gvatrack/tracker/gvatrack_tracker.py`](gvatrack/tracker/gvatrack_tracker.py) |
| **Sec. 4.1** | Locked Inference Hyperparameters (`configs/gvatrack_default.json`) & Disjoint Split Manifests (`154` train / `46` cal / `120` test clusters) | — | [`configs/gvatrack_default.json`](configs/gvatrack_default.json), [`splits/`](splits/) |
| **Sec. 4.2** | Exact OPE (`AUC`, `P`, `NP`), State Accuracy (`mSA`, Eq. 8), Decoupled Output Evaluation, and Cluster-Paired Bootstrap | — | [`gvatrack/utils/metrics.py`](gvatrack/utils/metrics.py) |

---

## Main Benchmark Results

All experiments are evaluated on a single GPU in **FP32** with `OMP_NUM_THREADS=1` under identical runtime settings. The same locked weights trained solely on Anti-UAV410 are transferred directly to visible-light **DUT Anti-UAV** and cross-source thermal **CST-AntiUAV** without target-domain retraining or threshold retuning.

### 1. Anti-UAV410 Test Set (120 TIR Sequences, 129,691 Frames)

| Method | Paradigm | Params (M) | MACs (G) | FPS | AUC (%) | P (%) | NP (%) | mSA (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MixFormerV2-B (Baseline) | Local | 58.86 | 18.78 | 88.34 | 59.47 | 80.46 | 77.38 | 60.66 |
| FocusTrack-Full (TGRS 2025) | Local | 117.86 | 30.06 | 53.91 | 62.89 | 85.41 | 81.80 | 64.13 |
| SiamDT (TPAMI 2024) | Global | 62.38 | 225.32 | 6.51 | **66.59** | **90.17** | **87.56** | 67.93 |
| **GVATrack (Ours, Continuous)** | **Local–Global** | **67.58** | **38.65*** | **35.94** | 66.18 | 89.71 | 85.78 | **68.31** |
| **GVATrack (Ours, Empty-on-Absent)** | **Local–Global** | **67.58** | **38.65*** | **35.94** | 65.78 | 89.07 | 85.44 | **68.31** |

*\*Empirical frame-averaged complexity weighted by the 18.31% on-demand TC-GRN activation rate.*

### 2. Zero-Shot Cross-Modal & Cross-Dataset Generalization

| Benchmark | Modality | Sequences / Frames | MixFormerV2-B mSA (%) | **GVATrack mSA (%)** | **GVATrack AUC (%)** | **GVATrack P (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DUT Anti-UAV** | RGB | 20 / 24,804 | 60.91 | **74.32** (+13.41) | **70.98** | **95.14** |
| **CST-AntiUAV** | TIR | 60 / 72,175 | 25.07 | **36.78** (+11.71) | **32.64** | **75.63** |

---

## Repository Structure

```text
GVATrack/
├── configs/
│   └── gvatrack_default.json         # Locked inference & threshold configuration (Sec. 4.1)
├── splits/
│   ├── train_fit_154.csv             # 154 training sequences / 59 source video groups
│   ├── train_cal_46.csv              # 46 disjoint calibration sequences / 11 source groups
│   └── test120_source_groups.csv     # 120 Anti-UAV410 test sequences / 38 source clusters
├── gvatrack/
│   ├── backbone/mv2_adapter.py       # Frozen MixFormerV2-B adapter & 13-dim causal scalars
│   ├── models/
│   │   ├── tc_grn.py                 # TC-GRN global detector, loss, EMA, and NMS decoding
│   │   ├── ccv.py                    # CCV reliability head, candidate selection, presence hysteresis
│   │   └── agt.py                    # AGT template update controller & causal trajectory tracker
│   ├── tracker/gvatrack_tracker.py   # Closed-loop dual-branch tracking engine
│   ├── data/
│   │   ├── datasets.py               # Sequence loaders & TC-GRN training/audit datasets
│   │   └── splits.py                 # Deterministic source-group disjoint partitioner
│   └── utils/metrics.py              # OPE (AUC, P, NP), mSA (Eq. 8), and paired cluster bootstrap
├── scripts/
│   ├── train_backbone.py             # Stage 1: MixFormerV2-B adaptation (20 + 10 epochs)
│   ├── train_gvatrack.py             # Stage 2: TC-GRN (14 ep) -> CCV (25 ep) -> calibration
│   ├── eval_benchmark.py             # Unified benchmark & ablation evaluation script
│   └── profile_complexity.py         # Parameter, thop GMACs, and FP32 latency profiler
├── tests/
│   └── test_gvatrack_logic.py        # CPU unit tests for configs, splits, CCV, AGT, and metrics
├── requirements.txt
└── LICENSE
```

---

## Environment Setup

1. **Create environment and install dependencies** (Python >= 3.9, PyTorch >= 1.12.1):
   ```bash
   conda create -n gvatrack python=3.9 -y
   conda activate gvatrack
   pip install -r requirements.txt
   ```

2. **Clone official MixFormerV2 backbone codebase** (read-only dependency, no modifications required):
   ```bash
   git clone https://github.com/MCG-NJU/MixFormerV2.git third_party/MixFormerV2
   ```
   Alternatively, place MixFormerV2 elsewhere and pass `--mv2-root /path/to/MixFormerV2` or export `MIXFORMERV2_ROOT`.

3. **Run CPU unit tests** (requires only Python + NumPy, no GPU or dataset needed):
   ```bash
   python3 -m unittest discover -s tests -v
   ```

---

## Dataset Preparation

Prepare benchmark datasets in standard per-sequence directory layout (`<split_dir>/<seq_id>/IR_label.json` alongside frame images `000001.jpg`, ...):

- **Anti-UAV410**: `data/Anti-UAV410/{train,val,test}` (200 / 90 / 120 sequences)
- **DUT Anti-UAV** (cross-modal RGB): `data/DUT-AntiUAV/test` (20 sequences)
- **CST-AntiUAV** (cross-dataset TIR): `data/CST-AntiUAV/test` (60 sequences; supports both `"gt"` and `"gt_rect"` keys)

---

## Training & Calibration Pipeline

### Stage 1: Backbone Domain Adaptation (Anti-UAV410 Train, 200 Sequences)
Fine-tune MixFormerV2-B (`288_depth8_score`) for 20 epochs (localization) followed by 10 epochs (local score head), then freeze all backbone parameters:
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_backbone.py \
  --train-dir data/Anti-UAV410/train \
  --pretrained-ckpt checkpoints/mixformerv2_base.pth.tar \
  --out-dir outputs/stage1_backbone
```

### Stage 2: Decoupled TC-GRN Training, CCV Training & Threshold Calibration
Strictly uses the source-group-disjoint `154`-sequence training split (`splits/train_fit_154.csv`) and `46`-sequence calibration split (`splits/train_cal_46.csv`):
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_gvatrack.py \
  --train-dir data/Anti-UAV410/train \
  --backbone-ckpt outputs/stage1_backbone/mv2_base_locked.pth.tar \
  --out-dir outputs/stage2_gvatrack \
  --stage all --resume
```
Individual stages can also be executed sequentially via `--stage rollout`, `--stage train-tcgrn`, `--stage train-ccv`, and `--stage calibrate`.

---

## Evaluation & Ablation Experiments

### Full GVATrack Evaluation (Continuous & Empty-on-Absent Modes)
```bash
# Anti-UAV410 test set (Table 1)
CUDA_VISIBLE_DEVICES=0 python scripts/eval_benchmark.py \
  --data-dir data/Anti-UAV410/test \
  --dataset-name antiuav410_test \
  --backbone-ckpt checkpoints/mv2_base_locked.pth.tar \
  --tcgrn-ckpt checkpoints/tc_grn_best.pt \
  --ccv-ckpt checkpoints/ccv_head.pt \
  --config configs/gvatrack_default.json \
  --mode gvatrack --output-mode both \
  --out-dir outputs/eval_antiuav410_test

# Zero-shot cross-modal RGB transfer on DUT Anti-UAV (Table 3)
CUDA_VISIBLE_DEVICES=0 python scripts/eval_benchmark.py \
  --data-dir data/DUT-AntiUAV/test \
  --dataset-name dut_antiuav_test \
  --backbone-ckpt checkpoints/mv2_base_locked.pth.tar \
  --tcgrn-ckpt checkpoints/tc_grn_best.pt \
  --ccv-ckpt checkpoints/ccv_head.pt \
  --config configs/gvatrack_default.json \
  --mode gvatrack --output-mode both \
  --out-dir outputs/eval_dut20

# Zero-shot cross-dataset TIR transfer on CST-AntiUAV (Table 3)
CUDA_VISIBLE_DEVICES=0 python scripts/eval_benchmark.py \
  --data-dir data/CST-AntiUAV/test \
  --dataset-name cst_antiuav_test \
  --backbone-ckpt checkpoints/mv2_base_locked.pth.tar \
  --tcgrn-ckpt checkpoints/tc_grn_best.pt \
  --ccv-ckpt checkpoints/ccv_head.pt \
  --config configs/gvatrack_default.json \
  --mode gvatrack --output-mode both \
  --out-dir outputs/eval_cst60
```

### Reproducing Component & Template Ablations (Tables 4–6)
- **Table 4 Setting 1 (Baseline)**: `--mode baseline`
- **Table 4 Setting 2 (AGT only)**: `--mode agt_only`
- **Table 4 Setting 3 (TC-GRN without CCV)**: `--mode tc_grn_only`
- **Table 4 Setting 4 / Table 5 Fixed `z0`**: `--mode gvatrack --agt-policy fixed_z0`
- **Table 5 Periodic 200f / AGT 60f / AGT 150f**: `--agt-policy periodic_200` / `agt_60` / `agt_150`
- **Table 6 No Presence Prediction**: `--mode no_presence`

### Complexity & Speed Profiling (Table 2)
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/profile_complexity.py \
  --backbone-ckpt checkpoints/mv2_base_locked.pth.tar \
  --trigger-rate 0.1831 --mean-cands 2.24
```

---

## License & Acknowledgments

This repository is released under the [MIT License](LICENSE). We gratefully acknowledge [MixFormerV2](https://github.com/MCG-NJU/MixFormerV2), [Anti-UAV410](https://github.com/HwangBo94/Anti-UAV410), [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV), and [CST-AntiUAV](https://github.com/Xie-B/CST-AntiUAV) for their open-source codebases and benchmarks.
