# CSC14005 - LIME on KDD 2016

[![LIME CI](https://github.com/thieuquang18/ML_LIME_KDD2016/actions/workflows/ci.yml/badge.svg)](https://github.com/thieuquang18/ML_LIME_KDD2016/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![Tests](https://img.shields.io/badge/Recorded%20Tests-32%2F32-brightgreen)
![Paper](https://img.shields.io/badge/Paper-KDD%202016-purple)
![Algorithms](https://img.shields.io/badge/Algorithms-LIME%20%7C%20Text--LIME%20%7C%20SP--LIME-orange)



Repository chứa mã nguồn triển khai LIME, Text-LIME, SP-LIME,
các thí nghiệm bổ sung, kết quả thực nghiệm và unit tests.

Báo cáo chính: [Report.pdf](Report.pdf).


## 1. Requirements

- Windows 10/11
- Python 3.13
- pip
- Internet cho các thí nghiệm dữ liệu văn bản

## 2. Installation

```powershell
py -3.13 -m pip install -r requirements.txt
```

## 3. Project structure

- Source/: mã nguồn LIME, Text-LIME, SP-LIME.
- Source/tests/: unit tests.
- Source/results/: kết quả CSV, JSON và biểu đồ.
- Manim/: mã nguồn hoạt họa.
- References/: tài liệu tham khảo.

## 4. Run experiments

```powershell
py -3.13 Source\run_experiments.py
py -3.13 Source\additional_experiments.py
py -3.13 Source\compare_paper_text.py
py -3.13 Source\run_text_lime.py
py -3.13 Source\run_sp_lime.py
```

Lưu ý: compare_paper_text.py và run_text_lime.py cần Internet.
Chạy run_text_lime.py trước run_sp_lime.py nếu chưa có dữ liệu đầu vào.

## 5. Run tests

```powershell
py -3.13 -m compileall -q Source Manim build_final_video.py
py -3.13 -m pytest -q Source\tests
```

## 6. Environment information

```powershell
py -3.13 Source\capture_environment.py
```

## 7. Optional video build

Cần FFmpeg, FFprobe và các tài sản video cục bộ.

```powershell
py -3.13 -m pip install -r Manim\manim_requirements.txt
.\Manim\BUILD_WINDOWS.cmd
```

Các tài sản hỗ trợ dựng video được lưu trong thư mục Video/.

## 8. Optional W&B

```powershell
py -3.13 -m pip install wandb
py -3.13 Source\log_wandb.py
```

### W&B configuration

Set `WANDB_ENTITY` in your local environment if a specific team is required;
otherwise W&B uses its configured default. Importing `log_wandb.py` does not
upload anything. Running it explicitly uploads only the allowlisted root-level
results; Text-LIME and SP-LIME directories (including participant responses)
are excluded. The maintenance patch does not run this uploader.

### Method and audit notes

- This project implements an adapted Ridge + top-K surrogate, not original
  K-LASSO. Tabular std floor 0.15, Gaussian noise scale 0.70, Ridge penalty 0.02,
  and binary probability clipping are project design choices. Text uses
  cosine distance in [0, 1], exponential width 0.25 and Ridge alpha 1.0;
  0.75*sqrt(p) is a tabular library default, not a text requirement.
- TF-IDF candidate tokens have at least two characters, but explicit word
  removal supports one-character words as well. Undefined local R² is returned
  as None/null (not 1.0); aggregate R² excludes undefined values.
- Detection and stability share case 15/perturbation seed 2029 within each
  dataset seed. The 96 detection cases remain distinct within each dataset;
  the two analyses must not be pooled as independent observations.
- Archived experiment results and the report describe their original runs.
  The audit adds regression tests without overwriting those saved results or
  silently changing the method, kernel or experimental seeds.
- Manim reads saved metrics for the slide text. Narration audio and subtitle
  hashes check asset identity only; they do not prove semantic synchronization.

## 9. Research scope

Core reproduction and extension of Ribeiro et al. (KDD 2016):

- Tabular LIME
- Text-LIME
- SP-LIME
- LASSO-path feature selection
- K-LASSO with weighted least-squares refitting

Human-subject experiments are outside the reproduction scope.

## 10. Experimental results

| Metric | Result |
|---|---:|
| Tabular weighted R2 | 0.8573 |
| Shortcut Top-1 | 94.79% |
| Shortcut Top-4 | 100.00% |
| Jaccard stability | 0.9700 |
| Deployment accuracy before removal | 68.61% |
| Deployment accuracy after removal | 86.76% |
| Text-LIME held-out R2 | 0.2536 |
| SP-LIME coverage B=10 | 76.30% |
| Random coverage B=10 | 57.55% |
| Recorded local unit tests | 32/32 PASS |

## 11. Comparison with KDD 2016

| Configuration | Dataset | Paper (%) | Group (%) | Gap (pp) |
|---|---|---:|---:|---:|
| original | 20 Newsgroups | 94.00 | 93.03 | -0.97 |
| original | Religion | 57.30 | 58.21 | +0.91 |
| cleaned_headers | 20 Newsgroups | 88.60 | 79.64 | -8.96 |
| cleaned_headers | Religion | 69.00 | 64.91 | -4.09 |

This comparison reproduces the classifier-accuracy
trend in Section 6.2, not the original human study.

## 12. K-LASSO benchmark

- 96 cases across 8 dataset seeds.
- 700 fitting perturbations per case.
- 350 independent evaluation perturbations per case.
- Maximum 4 explanatory features.

| Method | Train R2 | Held-out R2 | Held-out MAE |
|---|---:|---:|---:|
| Ridge + Top-K | 0.873575 | 0.869838 | 0.066715 |
| LASSO path + Ridge | 0.873582 | 0.869524 | 0.066805 |
| K-LASSO + WLS | 0.873582 | 0.869522 | 0.066805 |

The three methods achieve similar results.
Statistical superiority has not been established.

K-LASSO follows the feature-selection and least-squares
refitting principle of Algorithm 1 in an adapted tabular setup.

### Run benchmarks

    py -3.13 Source/benchmark_lasso.py
    py -3.13 Source/benchmark_k_lasso.py

## 13. Continuous integration

GitHub Actions checks Windows and Ubuntu with Python 3.13,
pinned dependencies, syntax verification and unit tests.

## 14. Limitations

- Synthetic tabular experiments are adapted experiments.
- Text-LIME has limited held-out local fidelity.
- Local explanations do not establish causality.
- SP-LIME coverage does not directly measure human trust.
- Human-subject and image experiments are outside scope.
- Archived results retain their original environments.

## 15. Reference

Ribeiro, Singh and Guestrin (2016).
Why Should I Trust You? Explaining the Predictions
of Any Classifier. KDD 2016.

https://doi.org/10.1145/2939672.2939778
