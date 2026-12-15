# Time-Depth Relationship Inversion Benchmark

This repository contains the code and archived numerical outputs for the fully
synthetic benchmark described in:

> **From Dynamic Time Warping to Variational Functional Inversion: A Fully
> Synthetic Benchmark for Time-Depth Relationship Estimation in Well-Seismic
> Calibration**
>
> Jingzhe Li, Yang Dai, Yunuo Liu, and Hua Li

The benchmark compares four estimators of the time-depth relationship (TDR):

1. Standard dynamic time warping (DTW).
2. Waveform-only variational inversion.
3. Waveform plus sparse VSP constraints.
4. The complete waveform + VSP + bending-energy functional.

All observations are generated synthetically from a known ground-truth TDR, so
the inversion error can be measured directly in metres.

## Repository structure

```text
.
├── code/
│   ├── tdr_inversion.py
│   ├── tdr_inversion_supplementary.py
│   └── redraw_fig6.py
├── data/
│   ├── metrics.csv
│   ├── metrics.json
│   ├── metrics_supplementary.json
│   └── vsp_points.csv
├── LICENSE
└── README.md
```

The files in `data/` are the archived results used in the manuscript. When the
scripts are run, they create their working output in `code/data/` and
`code/figures/`.

## Requirements

- Python 3.9 or later
- NumPy
- SciPy 1.7 or later
- Matplotlib
- A CPU; no GPU is required
- Approximately 1 hour for the complete main pipeline on one CPU core,
  depending on hardware

Create an isolated environment and install the dependencies:

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "numpy>=1.21" "scipy>=1.7" "matplotlib>=3.5"
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "numpy>=1.21" "scipy>=1.7" "matplotlib>=3.5"
```

## Reproduce the paper

Run the scripts from the repository root, in the following order.

### 1. Main benchmark and main-result plots

```bash
python code/tdr_inversion.py
```

This script constructs the depth-domain geological model, computes the
ground-truth TDR, generates the noisy synthetic trace and VSP observations, runs
the four comparison methods, computes the quantitative metrics, and regenerates
the main figures.

Outputs:

- `code/data/metrics.csv`
- `code/data/metrics.json`
- `code/data/vsp_points.csv`
- `code/figures/fig1_geological_model.png`
- `code/figures/fig2_tdr_gt_vs_init.png`
- `code/figures/fig3_forward_seismic.png`
- `code/figures/fig4_tdr_recovery.png`
- `code/figures/fig5_seismic_match.png`
- `code/figures/fig6_metrics_bar.png`
- `code/figures/fig7_vsp_sparsity.png`
- `code/figures/fig8_noise_robustness.png`
- `code/figures/fig9_convergence.png`
- `code/figures/fig10_dtw_warping.png`
- `code/figures/fig11_init_dependence.png`

### 2. Supplementary analyses and supplementary plots

```bash
python code/tdr_inversion_supplementary.py
```

This standalone script reproduces the supplementary experiments:

- two-point VSP placement sensitivity;
- noise robustness over ten realizations per noise level;
- truth-free smoothing-weight selection using an L-curve;
- warm-start versus cold-start ablation.

Outputs:

- `code/data/metrics_supplementary.json`
- `code/figures/fig12_vsp_position.png`
- `code/figures/fig13_noise_errorbar.png`
- `code/figures/fig14_lcurve.png`
- `code/figures/fig15_warmstart_ablation.png`

### 3. Redraw the corrected metric panel

Run this after `tdr_inversion.py`, because it reads the generated
`code/data/metrics.csv` file:

```bash
python code/redraw_fig6.py
```

The script regenerates `code/figures/fig6_metrics_bar.png` with the discrete
bending-energy label, units, and ground-truth reference line used in the paper.

## Archived numerical results

The canonical outputs used in the manuscript are stored in `data/`:

- `metrics.csv` and `metrics.json`: main four-method comparison, VSP sparsity,
  noise sweep, initial-model sensitivity, and hyperparameter screening;
- `metrics_supplementary.json`: supplementary VSP-placement, multi-realization
  noise, L-curve, and warm-start experiments;
- `vsp_points.csv`: noisy VSP points generated for the main benchmark.

The headline main-benchmark TDR RMSD values are 252.9 m for DTW, 110.3 m for
waveform-only inversion, 16.3 m for waveform + VSP inversion, and 4.33 m for the
complete functional.

## Figure numbering

Figure numbers follow first citation in the manuscript; several archive file
names differ from the printed figure numbers.

| Manuscript figure | Output file |
|---|---|
| Figure 1 | `fig1_geological_model.png` |
| Figure 2 | `fig2_tdr_gt_vs_init.png` |
| Figure 3 | `fig3_forward_seismic.png` |
| Figure 4 | `fig4_tdr_recovery.png` |
| Figure 5 | `fig5_seismic_match.png` |
| Figure 6 | `fig6_metrics_bar.png` |
| Figure 7 | `fig9_convergence.png` |
| Figure 8 | `fig7_vsp_sparsity.png` |
| Figure 9 | `fig8_noise_robustness.png` (a) and `fig11_init_dependence.png` (b), combined for the manuscript |
| Figure 10 | `fig10_dtw_warping.png` |
| Figure S1 | `fig12_vsp_position.png` |
| Figure S2 | `fig13_noise_errorbar.png` |
| Figure S3 | `fig14_lcurve.png` |
| Figure S4 | `fig15_warmstart_ablation.png` |

## Random seeds and reproducibility

The complete pipeline uses fixed seeds and deliberately creates no additional
working data beyond the files listed above.

- Main benchmark master seed: `42`
- Main differential-evolution seed: `42`
- Supplementary VSP-noise seed: `1234`
- Supplementary trace-noise seed: `42`
- Supplementary multi-realization seeds: `200 + i`, where `i = 0, …, 9`

The experiment is CPU-only. Numerical results should be reproduced closely with
the listed dependency versions; small platform-dependent differences may occur
inside the optimization routines.

## Data

No field data or third-party datasets are required. All geological structure,
ground-truth travel times, seismic traces, VSP observations, noise, and inversion
results are generated by the scripts in this repository.

## License

See the `LICENSE` file in the repository.

## Contact

Corresponding author: Jingzhe Li  
College of Electromechanics, Qingdao University of Science and Technology  
Email: lijingzhe@qust.edu.cn
