# Self-Supervised ViTs for Writer Retrieval — Extensions

Master's thesis code by **Keyi Hou**, built on top of the reference implementation of

> Tim Raven, Arthur Matei, Gernot A. Fink. *Self-Supervised Vision Transformers for Writer Retrieval.* ICDAR 2024. [arXiv:2409.00751](https://arxiv.org/abs/2409.00751)

The original code (AttMask pre-training of a ViT-S/16 on handwriting windows, foreground-token VLAD aggregation) is the starting point (`main` branch). This repository extends it in five directions: a faithful reproduction of the paper's protocol, a distribution regulariser (SIGReg) in the self-supervised objective, new aggregators, zero-shot transfer to BullingerDB, and a retrieval-confidence analysis.

![Overview of the original pipeline](assets/FIg1.drawio_6-1.png)

## Contributions

### 1. Baseline reproduction and inference fixes
- Re-implemented the paper's inference protocol as opt-in switches in `main_cmd.py` / `pipeline.py` / `keypoints.py`: 2.5 % foreground window filter (`--window_min_fg`), codebook and PCA fitted on stride-224 train windows (`--stride_factor_train`, `--codebook_ratio`). Defaults reproduce the legacy behaviour exactly.
- Fixed bugs that affected every evaluation: pages whose patches ended on a batch boundary were dropped or mislabelled; the whiteness filter's threshold was off by a factor of 255; eval keypoints were subsampled after rather than before patch construction; resuming AttMask training crashed because of the `iBOTLoss.center` shape.
- Measured evaluation noise (unseeded k-means codebook) by extracting features once and re-aggregating repeatedly (`run_variance_*`), so differences can be compared against a noise floor.
- Analysed the remaining gap to the paper: about 1.9 of the 2.6 mAP comes from the backbone, about 0.7 from dense (stride-56) inference.

### 2. SIGReg regularisation in AttMask pre-training
- Ported SIGReg (LeJEPA, Epps–Pulley sketched isotropic-Gaussian test) into `attmask/main_attmask.py` as an extra loss on foreground patch tokens, with multi-GPU-consistent scaling.
- λ sweeps at train stride 128 and in the paper-aligned setting (train stride 32, 20 epochs).

### 3. Aggregation
- **SuperVLAD** (`aggregators.py`) and a memory-efficient VLAD that never materialises the (T, K, D) residual tensor.
- **Gated VLAD** (`gated_vlad.py`) and a supervised aggregator trainer (`train_supervised_aggregator.py`, ArcFace + triplet, robust to writer imbalance).
- **X-VLAD head on a frozen backbone** (`xvlad.py`, `train_xvlad_head.py`): tests whether the SIGReg gain survives a learned aggregator; includes both the paper's per-head and the code's joint normalisation.
- Cluster-level VICReg objectives are on the `vicreg` branch.

### 4. BullingerDB zero-shot transfer
- Data preparation, binarisation and SLURM scripts for BullingerDB (`run_prepare_bullinger_*`, `make_bullinger_resplit.py`).
- Full metric set of the BullingerDB paper including the temporal nDCG (`eval_bullinger_metrics.py`, `score_bullinger_run.py`).
- An ICDAR17-trained backbone applied without any Bullinger training beats the in-domain SSL baseline reported in the BullingerDB paper on mAP and nDCG.

### 5. Retrieval confidence
- `analyze_retrieval_confidence.py`, `build_ood_encodings.py`: top-1 cosine and z-score as reliability signals for selective retrieval, open-set / out-of-domain detection and dataset quality control (AUROC, risk–coverage, calibration).

## Main results

**Historical-WI (ICDAR17), paper protocol** — train stride 32, final checkpoint, test stride 56, PCA 384; mean ± std over 4 evaluations:

| Model | fg_VLAD mAP | fg_SuperVLAD mAP |
|---|---|---|
| Paper (reported) | 82.6 | — |
| Reproduction (control) | 80.05 ± 0.04 | 80.86 ± 0.09 |
| + SIGReg λ = 1e-4 | **80.61 ± 0.07** | 81.18 ± 0.04 |
| + SIGReg λ = 3e-5 | 80.49 ± 0.13 | **81.20 ± 0.11** |

**BullingerDB, zero-shot** (ICDAR17 backbone, no Bullinger training):

| Method | mAP | nDCG | Top-1 |
|---|---|---|---|
| BullingerDB paper, in-domain AttMask + VLAD | 78.3 | 90.3 | 95.6 |
| Ours, fg_SuperVLAD | **79.74** | **91.04** | **95.80** |

**Retrieval confidence (ICDAR17):** the z-scored top-1 similarity separates correct from wrong top-1 answers with AUROC 0.88. Answering only the 80 % most confident queries raises Top-1 from 90.8 to 97.3. Open-set AUROC is 0.93–0.94.

All numbers come from single training runs; training-seed variance has not been measured.

## Repository layout

| Path | Content |
|---|---|
| `attmask/` | AttMask pre-training (+ SIGReg) |
| `main_cmd.py`, `pipeline.py`, `keypoints.py`, `features.py` | Feature extraction and retrieval pipeline |
| `aggregators.py`, `gated_vlad.py`, `xvlad.py` | Aggregators |
| `train_supervised_aggregator.py`, `train_xvlad_head.py` | Learned aggregators |
| `eval_bullinger_metrics.py`, `score_bullinger_run.py` | BullingerDB evaluation |
| `analyze_retrieval_confidence.py`, `build_ood_encodings.py` | Confidence analysis |
| `run_*.sh` | SLURM launchers (Alex cluster, NHR@FAU) for every experiment |
| `figures/thesis/`, `thesis/` | Figure-generation scripts and LaTeX snippets |

## Usage

Training (paper-aligned, 2 GPUs):
```bash
sbatch run_attmask_vitsmall_paper_stride32_train.sh            # baseline
sbatch run_attmask_vitsmall_sigreg_paperstride32_train.sh 1e-4 # + SIGReg
```

Inference with the paper protocol:
```bash
sbatch run_infer_paperprotocol_stride56.sh <TRAIN_OUT_DIR>
```

The scripts contain cluster-specific paths (`/home/atuin`, `/anvme`); adjust them to your setup.

## Acknowledgements

Based on the code of Tim Raven, Arthur Matei and Gernot A. Fink (ICDAR 2024), which itself builds on [AttMask](https://github.com/gkakogeorgiou/attmask). SIGReg comes from LeJEPA; X-VLAD follows Raven et al.'s `writer-retrieval-at-scale`. Please cite the original paper when using this code.
