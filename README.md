# CSC14005 - LIME on KDD 2016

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
