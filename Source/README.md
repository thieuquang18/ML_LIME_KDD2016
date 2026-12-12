# Mã nguồn và thực nghiệm LIME

Thư mục `Source/` chứa các thuật toán giải thích cục bộ, chương trình thực nghiệm, kết quả và kiểm thử đơn vị của đồ án.

## 1. Thành phần chính

| Tệp | Chức năng |
| --- | --- |
| `lime_core.py` | LIME dạng bảng với hồi quy Ridge có trọng số và chọn K đặc trưng |
| `run_experiments.py` | Thực nghiệm chính trên dữ liệu mô phỏng |
| `additional_experiments.py` | Phát hiện biến giả, độ ổn định và đối chứng loại đặc trưng |
| `lime_text.py` | LIME văn bản với biểu diễn nhị phân sự xuất hiện của từ và biến thể Ridge |
| `run_text_lime.py` | Cố định các từ được chọn trên tập kiểm định trước khi đánh giá trên tập kiểm tra |
| `compare_paper_text.py` | Đối chiếu độ chính xác phân loại với bài báo KDD 2016 |
| `sp_lime.py` | Thuật toán lựa chọn tập lời giải thích đại diện |
| `run_sp_lime.py` | Đánh giá SP-LIME và đối chứng chọn ngẫu nhiên |
| `user_study.py` | Chuẩn bị giao thức đánh giá người dùng; chưa thu thập phản hồi thực tế |
| `benchmark_lasso.py` | Đối chứng Ridge + Top-K với đường nghiệm LASSO |
| `benchmark_k_lasso.py` | Bổ sung đối chứng K-LASSO bằng bình phương tối thiểu có trọng số |
| `capture_environment.py` | Ghi nhận cấu hình môi trường thực thi |
| `log_wandb.py` | Ghi nhận các kết quả được phép lên Weights & Biases (tùy chọn) |

## 2. Hướng dẫn thực thi

Chạy từ thư mục gốc của đồ án bằng Python 3.13 trên Windows:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 Source/run_experiments.py
py -3.13 Source/additional_experiments.py
py -3.13 Source/compare_paper_text.py
py -3.13 Source/run_text_lime.py
py -3.13 Source/run_sp_lime.py
py -3.13 Source/benchmark_lasso.py
py -3.13 Source/benchmark_k_lasso.py
```

Các thực nghiệm văn bản cần kết nối Internet. Chạy Text-LIME trước SP-LIME nếu chưa có lời giải thích đầu vào. Các kết quả lưu sẵn thuộc những lần thực nghiệm tương ứng; chạy lại có thể cập nhật tệp kết quả.

Lưu ý về môi trường: `results/summary.json` của thực nghiệm bảng chính ghi Python 3.13.1, NumPy 2.5.4 và scikit-learn 1.9.1; `results/text_lime/summary.json` ghi Python 3.12.14, NumPy 2.3.5 và scikit-learn 1.8.0; `results/k_lasso_benchmark.json` ghi Python 3.13.17, NumPy 2.3.5 và scikit-learn 1.8.0. Đây là các lần chạy lịch sử riêng biệt, không phải một môi trường duy nhất. `requirements.txt` mô tả môi trường cài đặt/kiểm thử hiện tại. Xem phần Bổ sung 3 trong `Report.pdf` để biết cách diễn giải các kết quả này.

## 3. Kiểm thử

```powershell
py -3.13 -m compileall -q Source
py -3.13 -m pytest -q Source/tests
```

Lần xác minh phiên bản cuối trước khi rà soát được ghi trong [verification_final.txt](results/verification_final.txt): Python 3.13.17, biên dịch thành công và 32/32 kiểm thử đạt. Sau khi cập nhật tài liệu/đóng gói ngày 12/12/2026, nhóm chạy lại compileall và unit tests, tiếp tục đạt 32/32; cấu hình lần rà soát được ghi riêng trong [verification_review_20261212.txt](results/verification_review_20261212.txt). GitHub Actions được cấu hình chạy trên Windows và Ubuntu; xem [lịch sử Actions](https://github.com/thieuquang18/ML_LIME_KDD2016/actions).

## 4. Kết quả thực nghiệm

- `results/`: số liệu và biểu đồ thực nghiệm dạng bảng.
- `results/text_lime/`: kết quả văn bản, được lưu riêng với các thực nghiệm trước đó.
- `results/sp_lime/`: kết quả lựa chọn lời giải thích và giao thức đánh giá người dùng.
- [Kết quả đối chứng LASSO](results/lasso_benchmark.json).
- [Kết quả đối chứng K-LASSO](results/k_lasso_benchmark.json).

Để ghi nhận môi trường thực thi, chạy `py -3.13 Source/capture_environment.py` từ thư mục gốc.

## 5. Tài liệu liên quan

- [Hướng dẫn chung và kết quả tổng hợp](../README.md).
- [Báo cáo chính thức](../Report.pdf).
- [Bài báo gốc KDD 2016](../References/LIME_KDD2016_Paper.pdf).
