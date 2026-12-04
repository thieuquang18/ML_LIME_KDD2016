# CSC14005 - LIME on KDD 2016

Repository chứa mã nguồn triển khai LIME, Text-LIME, SP-LIME,
các thí nghiệm bổ sung, kết quả thực nghiệm và unit tests.

Hai báo cáo PDF và LaTeX vẫn đang được hiệu chỉnh,
nên không thuộc repository mã nguồn này.

## 1. Requirements

- Windows 10/11
- Python 3.13
- pip
- Internet cho các thí nghiệm dữ liệu văn bản

## 2. Installation

```powershell
py -3.13 -m pip install -r requirements.txt
```

Không cần tạo virtual environment.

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

Các file video và audio lớn không được đưa vào repository mã nguồn.

## 8. Optional W&B

```powershell
py -3.13 -m pip install wandb
py -3.13 Source\log_wandb.py
```

