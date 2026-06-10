# Zero-Shot Fault Detection Across Unseen Industrial Domains

A domain gap analysis on the MIMII machine sound dataset, performed for the ITSOLERA PVT LTD AI Internship Screening Task (June 2026).

This study investigates whether a model trained on normal acoustic recordings of three industrial machine types can detect anomalies in a fourth, unseen machine type — the **zero-shot setting** for industrial fault detection. The headline finding is that a naive supervised pretext-task approach **collapses from AUC 0.868 (in-distribution) to a mean AUC of 0.463 (zero-shot)**, demonstrating a severe domain gap that ablations confirm cannot be closed by standard architectural tweaks.

---

## Key Results

### Main experiments

| Experiment | AUC | pAUC@0.1 |
|---|:---:|:---:|
| In-distribution baseline (all 4 machines) | **0.868** | 0.505 |
| LOO — held out: pump | 0.519 | 0.067 |
| LOO — held out: fan | 0.447 | 0.050 |
| LOO — held out: valve | 0.440 | 0.022 |
| LOO — held out: slider | 0.445 | 0.008 |
| **Mean zero-shot LOO** | **0.463** | **0.037** |

The model can learn the task well when the test machine type is seen at training time (AUC 0.87), but generalization to unseen machine types collapses to near-random.

### Ablation study (held out: valve)

| Configuration | AUC | Δ vs baseline |
|---|:---:|:---:|
| Baseline (Mahalanobis + SpecAugment) | 0.440 | — |
| − SpecAugment (no augmentation) | **0.571** | **+0.131** |
| − Mahalanobis (k-NN scoring instead) | 0.405 | −0.035 |

**Counterintuitive finding:** Removing SpecAugment **improves** zero-shot AUC. Augmentation produces sharper machine-specific clusters during in-distribution learning, which pushes unseen-machine samples even further off the source manifold and reduces signal at evaluation time.

### Domain gap analysis

![Domain gap vs zero-shot AUC](results/domain_gap_plot.png)

Maximum Mean Discrepancy (RBF kernel, median heuristic) is computed between source-training embeddings and held-out target normals. All four points sit close to the random baseline (red) and far below the in-distribution baseline (green), regardless of MMD value — confirming that the supervised pretext task fails to produce machine-agnostic representations.

| Held-out machine | MMD | Zero-shot AUC |
|---|:---:|:---:|
| valve | 0.445 | 0.440 |
| slider | 0.560 | 0.445 |
| pump | 0.615 | 0.519 |
| fan | 0.626 | 0.447 |

---

## Method

Audio clips are converted to 128-band log-mel spectrograms (16 kHz, 10 s, hop 512). A MobileNetV2 backbone (ImageNet-pretrained) is fine-tuned on a supervised machine-identification pretext task using only normal samples from source machines. At evaluation time, penultimate-layer embeddings (1280-d) are scored against per-class Mahalanobis distributions fitted on source normals; the anomaly score is the minimum distance across source classes. No target-machine samples (normal or abnormal) are used at training time.

For full methodological detail, see [`report/Zero_Shot_Fault_Detection_Report.pdf`](report/).

---

## Repository Structure

```
.
├── README.md                                  # this file
├── requirements.txt                           # Python dependencies
├── notebook/
│   └── zero_shot_fault_detection.ipynb        # end-to-end reproducible pipeline
├── report/
│   └── Zero_Shot_Fault_Detection_Report.pdf   # full written analysis (10 pages)
└── results/
    ├── all_results.csv                        # AUC/pAUC for every experiment
    ├── domain_gap.csv                         # MMD vs AUC per held-out machine
    └── domain_gap_plot.png                    # the headline figure
```

---

## Setup

Tested on Python 3.11 + CUDA 11.8 (Google Colab T4 GPU). Local installation:

```bash
git clone https://github.com/haroon-ai1/itsolera-zero-shot-fault-detection.git
cd itsolera-zero-shot-fault-detection
pip install -r requirements.txt
```

Or open the notebook directly in Colab and run from the top:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/haroon-ai1/itsolera-zero-shot-fault-detection/blob/main/notebook/zero_shot_fault_detection.ipynb)

---

## Reproduction

The notebook is structured to run end-to-end. On a fresh T4 runtime, expect **roughly 2.5–3 hours** total:

1. **Setup & imports** (~30 s)
2. **Download MIMII (6 dB)** from Zenodo record [3384388](https://zenodo.org/record/3384388) — ~30 minutes for ~24 GB across pump/fan/valve/slider (parallel downloads).
3. **Preprocess to log-mel** and cache to Drive — ~25 minutes; only runs once.
4. **In-distribution baseline** — ~15 minutes.
5. **Leave-one-machine-out (4 runs)** — ~60 minutes.
6. **Ablation study (2 runs)** — ~30 minutes.
7. **MMD computation + plot** — ~5 minutes.

All cached features, model checkpoints, and result CSVs are written to a Google Drive `WORK_DIR` so subsequent re-runs reuse cached artifacts.

### Data source

- MIMII dataset, 6 dB SNR variant: <https://zenodo.org/record/3384388>
- Citation: Purohit et al., *MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection*, arXiv:1909.09347 (2019).

---

## Limitations

**ToyADMOS exclusion.** The task brief listed ToyADMOS as the unseen 5th machine type. Its Zenodo distribution consists of multi-part split 7z archives totaling 50–75 GB per subset (ToyCar, ToyConveyor, ToyTrain), which exceeded the 48-hour task window's disk and bandwidth budget on Colab. Split 7z archives cannot be partially extracted. The leave-one-out protocol on MIMII serves as the zero-shot evaluation in its place, providing four distinct unseen-machine test points.

**Single SNR.** Only the 6 dB MIMII condition was used. Performance at 0 dB and −6 dB is likely worse and would inform whether the domain gap is partly a noise-robustness issue.

**Single seed.** Each experiment was run once. AUC standard deviation across seeds in this regime is typically ±0.02 — the observed collapse from 0.87 to 0.46 is well outside this noise band, but quantitative claims would be tightened by seed-averaging.

**ImageNet-pretrained backbone.** MobileNetV2 was pretrained on natural images. Audio-pretrained backbones (PANNs, AudioMAE, BEATs) would constitute a stronger baseline and are the natural next step.

---

## Future Work

The most impactful next step is replacing supervised machine-ID pretext with one of:

- **Contrastive self-supervised learning** (SimCLR, MoCo, BYOL) — learns representations that are not coupled to source-machine identity by construction.
- **Pretrained audio foundation models** (PANNs, BEATs, AudioMAE) — provide embeddings learned from millions of diverse audio clips.
- **Domain-adversarial training** — explicitly penalize predictability of source-machine identity from embeddings.

These are the dominant paradigms in DCASE Task 2 winners since 2022 and address the root cause identified in this study: supervised pretext on a small machine taxonomy fails to learn what "normality" means in a transferable way.

---

## References

- Purohit, H. et al. (2019). *MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection.* arXiv:1909.09347.
- Koizumi, Y. et al. (2019). *ToyADMOS: A Dataset of Miniature-Machine Operating Sounds for Anomalous Sound Detection.* WASPAA 2019.
- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018.
- Ledoit, O., & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices.* J. Multivariate Analysis, 88(2), 365–411.
- Park, D. S. et al. (2019). *SpecAugment.* Interspeech 2019.
- Gretton, A. et al. (2012). *A Kernel Two-Sample Test.* JMLR, 13, 723–773.

---

## License

MIT License. See `LICENSE` for details.

---

## Acknowledgment

Submitted for the ITSOLERA PVT LTD AI Internship Screening Task (June 2026).  
Author: **Haroon** · [github.com/haroon-ai1](https://github.com/haroon-ai1) · [linkedin.com/in/haroon-ai](https://linkedin.com/in/haroon-ai)
