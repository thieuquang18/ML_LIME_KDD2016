# CSC14005 – GIẢI THÍCH DỰ ĐOÁN CỦA MÔ HÌNH HỌC MÁY BẰNG LIME

**Đại học Quốc gia Thành phố Hồ Chí Minh**

**Trường Đại học Khoa học Tự nhiên – Khoa Công nghệ Thông tin**

- Học phần: CSC14005 – Nhập môn Học máy
- Nhóm thực hiện: Nhóm 9
- Giảng viên phụ trách: Nguyễn Thanh Tình
- Bài báo nghiên cứu: Ribeiro, Singh và Guestrin (KDD 2016)

## Thành viên nhóm

| STT | Họ và tên | MSSV |
| ---: | --- | --- |
| 1 | Thiều Quang (Nhóm trưởng) | 24127114 |
| 2 | Nguyễn Hải Trọng | 24127311 |
| 3 | Nguyễn Vũ Thiên Khanh | 24127416 |
| 4 | Trương Hiển Long | 24127445 |

## Giới thiệu đồ án

Đồ án nghiên cứu phương pháp LIME (Local Interpretable
Model-agnostic Explanations) nhằm giải thích dự đoán của
các mô hình học máy hộp đen.

Nhóm thực hiện tái lập cơ chế cốt lõi của bài báo KDD 2016,
triển khai các phương pháp giải thích trên dữ liệu dạng bảng,
dữ liệu văn bản và mở rộng thực nghiệm với SP-LIME,
đường nghiệm LASSO và K-LASSO.

Đồ án tập trung vào độ trung thành cục bộ, khả năng phát hiện
đặc trưng tương quan giả, độ ổn định của lời giải thích
và khả năng khái quát khi phân phối dữ liệu thay đổi.

**Báo cáo chính thức:** [Report.pdf](Report.pdf)

## 1. Yêu cầu môi trường

- Windows 10/11 hoặc Ubuntu.
- Python 3.13.
- Trình quản lý thư viện pip.
- Kết nối Internet cho thực nghiệm dữ liệu văn bản.
- FFmpeg và FFprobe nếu cần dựng lại video.
- Không bắt buộc sử dụng môi trường ảo.

Các thư viện chính:

| Thư viện | Phiên bản |
| --- | --- |
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| scikit-learn | 1.8.0 |
| Matplotlib | 3.10.8 |
| Pytest | 9.2.0 |

## 2. Cài đặt thư viện

Chạy từ thư mục gốc của đồ án:

    py -3.13 -m pip install -r requirements.txt
    py -3.13 -m pip check

Trên Ubuntu, sử dụng python thay cho py -3.13
nếu Python 3.13 đã được thiết lập.

## 3. Cấu trúc thư mục

| Thành phần | Nội dung |
| --- | --- |
| [Source/](Source/README.md) | Mã nguồn thuật toán và thực nghiệm |
| Source/tests/ | Các chương trình kiểm thử |
| Source/results/ | Kết quả CSV, JSON và biểu đồ |
| [Manim/](Manim/README.md) | Mã nguồn trực quan hóa thuật toán |
| Video/ | Tài nguyên âm thanh và phụ đề |
| References/ | Bài báo gốc và đề đồ án |
| .github/workflows/ | Cấu hình kiểm thử tự động |
| Report.pdf | Báo cáo chính thức |
| requirements.txt | Danh sách thư viện |
| README.md | Tài liệu hướng dẫn đồ án |

## 4. Hướng dẫn chạy thực nghiệm

### 4.1. Thực nghiệm LIME trên dữ liệu dạng bảng

    py -3.13 Source/run_experiments.py
    py -3.13 Source/additional_experiments.py

### 4.2. Thực nghiệm trên dữ liệu văn bản

    py -3.13 Source/compare_paper_text.py
    py -3.13 Source/run_text_lime.py

### 4.3. Thực nghiệm SP-LIME

    py -3.13 Source/run_sp_lime.py

### 4.4. Thực nghiệm đối chứng K-LASSO

    py -3.13 Source/benchmark_lasso.py
    py -3.13 Source/benchmark_k_lasso.py

Cần chạy Text-LIME trước SP-LIME nếu chưa có dữ liệu
lời giải thích đầu vào.

Kết quả thực nghiệm được lưu tại Source/results/. Các tệp JSON
summary ghi lại phiên bản thư viện tại từng lần chạy. Những kết quả
đã lưu không mặc nhiên được tạo bằng cùng một môi trường với
requirements.txt; xem ma trận môi trường ở Mục 6 và phần Bổ sung 3
trong Report.pdf trước khi so sánh hoặc chạy lại.

## 5. Kiểm thử mã nguồn

Kiểm tra cú pháp và chạy toàn bộ kiểm thử đơn vị:

    py -3.13 -m compileall -q Source Manim build_final_video.py
    py -3.13 -m pytest -q Source/tests

Kết quả kiểm thử phiên bản cuối:

| Môi trường | Kết quả |
| --- | --- |
| Windows cục bộ | 32/32 đạt |
| GitHub Actions – Windows | 32/32 đạt |
| GitHub Actions – Ubuntu | 32/32 đạt |

Các kiểm thử bao gồm:

- Tính hợp lệ của đầu vào và đầu ra.
- Tính xác định theo hạt giống ngẫu nhiên.
- Độ trung thành của mô hình giải thích.
- Lựa chọn đặc trưng bằng đường nghiệm LASSO.
- Hồi quy Ridge có trọng số.
- Bình phương tối thiểu có trọng số.
- Thuật toán Text-LIME và SP-LIME.
- Kiểm thử hồi quy đối với các lỗi đã phát hiện.

Nhật ký kiểm thử phiên bản gốc đã xác minh: [verification_final.txt](Source/results/verification_final.txt).

Sau khi rà soát và cập nhật tài liệu/đóng gói ngày 12/12/2026, nhóm đã chạy lại compileall và toàn bộ unit tests: 32/32 đạt. Môi trường lần rà soát này (Python 3.13.5, pytest 9.0.2) được ghi riêng tại [verification_review_20261212.txt](Source/results/verification_review_20261212.txt); không ghi đè nhật ký của lần xác minh trước.

## 6. Ghi nhận môi trường thực nghiệm

    py -3.13 Source/capture_environment.py

Thông tin môi trường giúp xác định phiên bản Python,
thư viện và hệ thống được sử dụng khi chạy chương trình.

Các kết quả lịch sử được tạo trong những môi trường khác nhau; không gộp chúng thành một cấu hình duy nhất. Cụ thể: thực nghiệm bảng chính ghi Python 3.13.1, NumPy 2.5.4 và scikit-learn 1.9.1; thực nghiệm Text-LIME ghi Python 3.12.14, NumPy 2.3.5 và scikit-learn 1.8.0; đối chứng K-LASSO và kiểm thử cuối dùng Python 3.13.17, NumPy 2.3.5 và scikit-learn 1.8.0.

requirements.txt là môi trường khai báo để cài đặt và kiểm thử mã nguồn hiện tại, không phải bản ghi ngược của mọi lần chạy lịch sử. Chạy lại có thể tạo số liệu khác do khác phiên bản thư viện hoặc môi trường. Xem phần Bổ sung 3 trong Report.pdf để biết chi tiết.

## 7. Trực quan hóa bằng Manim

Nhóm sử dụng Manim để xây dựng video giải thích nguyên lý,
quy trình thuật toán và kết quả thực nghiệm.

Cài đặt thư viện và dựng lại video trên Windows:

    py -3.13 -m pip install -r Manim/manim_requirements.txt
    .\Manim\BUILD_WINDOWS.cmd

Video được xây dựng với 12 phân cảnh, độ phân giải
1920 x 1080 và tốc độ 30 khung hình/giây.

Tài nguyên âm thanh, phụ đề và thông tin thời gian
được lưu trong thư mục Video/.

Video hoàn chỉnh được cung cấp qua YouTube tại mục 16.

## 8. Theo dõi thực nghiệm bằng Weights & Biases

Weights & Biases (W&B) được sử dụng để ghi nhận,
quản lý và đối chiếu kết quả thực nghiệm.

Đây là thành phần tùy chọn, không bắt buộc khi chạy
các thuật toán chính.

    py -3.13 -m pip install wandb
    py -3.13 Source/log_wandb.py

Chương trình chỉ tải lên các kết quả được cho phép.
Dữ liệu phản hồi người tham gia không được tải lên.

Có thể thiết lập biến môi trường WANDB_ENTITY
để xác định nhóm làm việc phù hợp.

## 9. Phạm vi nghiên cứu và phương pháp

Đồ án lựa chọn hình thức tái lập cốt lõi và mở rộng
nghiên cứu của Ribeiro và cộng sự (KDD 2016).

| Phương pháp | Nội dung triển khai |
| --- | --- |
| LIME dạng bảng | Giải thích dự đoán trên dữ liệu dạng bảng |
| Text-LIME | Giải thích dự đoán phân loại văn bản |
| SP-LIME | Lựa chọn tập lời giải thích đại diện |
| Ridge + Top-K | Lựa chọn đặc trưng theo hệ số Ridge |
| đường nghiệm LASSO | Lựa chọn đặc trưng theo đường chính quy hóa |
| K-LASSO + WLS | đường nghiệm LASSO kết hợp bình phương tối thiểu có trọng số |

Biến thể LIME chính sử dụng Ridge + Top-K (chọn K đặc trưng có hệ số lớn nhất về trị tuyệt đối).
K-LASSO được triển khai bổ sung để đối chứng với nguyên lý lựa chọn đặc trưng trong bài báo gốc.

### Ghi chú kỹ thuật

- LIME dạng bảng sử dụng ngưỡng độ lệch chuẩn 0,15, hệ số nhiễu Gaussian 0,70, hệ số phạt Ridge 0,02 và giới hạn xác suất lấy mẫu biến nhị phân.
- Text-LIME sử dụng khoảng cách cosine trong [0, 1], độ rộng hàm nhân 0,25 và hệ số phạt Ridge 1,0.
- TF-IDF chọn từ có ít nhất hai ký tự; thao tác loại từ tường minh vẫn hỗ trợ từ một ký tự. R² không xác định được lưu dưới dạng `null` và không được đưa vào giá trị trung bình.
- Phân tích phát hiện biến giả và độ ổn định có chung trường hợp 15 với hạt giống nhiễu 2029 trong mỗi hạt giống dữ liệu; không gộp hai phân tích như các quan sát độc lập.
- Mã băm âm thanh và phụ đề của Manim chỉ xác minh danh tính tệp, không chứng minh nội dung hoặc thời điểm đồng bộ.

Nhóm không tuyên bố tái lập toàn bộ thực nghiệm
hình ảnh hoặc nghiên cứu với người tham gia.

## 10. Kết quả thực nghiệm

### 10.1. Tổng hợp kết quả chính

| Chỉ số đánh giá | Kết quả |
| --- | ---: |
| R² cục bộ trên mẫu khớp của LIME dạng bảng | 0,8573 |
| Biến giả đứng đầu | 94,79% |
| Biến giả thuộc 4 đặc trưng được chọn | 100,00% |
| Độ ổn định Jaccard | 0,9700 |
| Độ chính xác triển khai trước khi loại biến giả | 68,61% |
| Độ chính xác triển khai sau khi loại biến giả | 86,76% |
| R² ngoài mẫu của Text-LIME | 0,2536 |
| Độ bao phủ SP-LIME (B=10) | 76,30% |
| Độ bao phủ chọn ngẫu nhiên (B=10) | 57,55% |
| Kiểm thử phiên bản cuối | 32/32 đạt |

### 10.2. Hiệu quả khi phân phối dữ liệu thay đổi

![Kết quả thực nghiệm](Source/results/accuracy.png)

Việc loại bỏ đặc trưng tương quan giả giúp độ chính xác
trên tập triển khai tăng 18,15 điểm phần trăm
trong thiết lập dữ liệu mô phỏng của nhóm.

### 10.3. Giải thích dự đoán cục bộ

![Giải thích LIME](Source/results/lime_weights.png)

LIME giúp nhận diện các đặc trưng được mô hình sử dụng mạnh tại vùng lân cận của một dự đoán. Với ví dụ lưu trong summary.json, mô hình hộp đen cho xác suất 0,8980 còn surrogate cho 0,7826 tại chính x (sai khác tuyệt đối 0,11536, tương đương 11,54 điểm phần trăm). R² có trọng số 0,9237 được tính trên 1.400 mẫu nhiễu dùng để khớp, nên mô tả độ khớp trên vùng lân cận đã lấy mẫu chứ không khẳng định sai số tại x bằng 0 hoặc là điểm số kiểm tra độc lập. Xem phần Bổ sung 1 trong Report.pdf.

### 10.4. Khảo sát độ nhạy

![Khảo sát độ nhạy](Source/results/sensitivity.png)

### 10.5. Độ ổn định và khả năng phát hiện biến giả

![Độ ổn định](Source/results/robustness.png)

### 10.6. Đánh giá SP-LIME

![Độ bao phủ SP-LIME](Source/results/sp_lime/coverage.png)

SP-LIME đạt độ bao phủ cao hơn phương pháp lựa chọn
ngẫu nhiên tại các mức ngân sách được khảo sát.

## 11. Đối chiếu với bài báo KDD 2016

Nhóm thực hiện đối chiếu độ chính xác phân loại
trên 20 Newsgroups và tập dữ liệu Religion.

| Cấu hình | Dữ liệu | Bài báo (%) | Nhóm (%) | Sai lệch (điểm %) |
| --- | --- | ---: | ---: | ---: |
| Nguyên bản | 20 Newsgroups | 94,00 | 93,03 | -0,97 |
| Nguyên bản | Religion | 57,30 | 58,21 | +0,91 |
| Bỏ phần đầu, chân và trích dẫn thư | 20 Newsgroups | 88,60 | 79,64 | -8,96 |
| Bỏ phần đầu, chân và trích dẫn thư | Religion | 69,00 | 64,91 | -4,09 |

Kết quả tái hiện được xu hướng thay đổi độ chính xác
của mục 6.2 trong bài báo gốc.

Những yếu tố có thể giải thích sai khác gồm thiết lập dữ liệu, phương pháp
tiền xử lý, cấu hình mô hình và môi trường thực nghiệm.

Đây là đối chiếu kết quả phân loại, không phải tái lập
toàn bộ nghiên cứu với người tham gia của tác giả.

## 12. Thực nghiệm đối chứng K-LASSO

Thiết lập thực nghiệm:

- 96 trường hợp giải thích.
- 8 hạt giống ngẫu nhiên.
- 700 mẫu nhiễu dùng để khớp mô hình giải thích.
- 350 mẫu nhiễu độc lập dùng để đánh giá.
- Tối đa 4 đặc trưng cho mỗi lời giải thích.

| Phương pháp | R² huấn luyện | R² ngoài mẫu | Sai số tuyệt đối trung bình ngoài mẫu (MAE) |
| --- | ---: | ---: | ---: |
| Ridge + Top-K | 0,873575 | 0,869838 | 0,066715 |
| đường nghiệm LASSO + Ridge | 0,873582 | 0,869524 | 0,066805 |
| K-LASSO + WLS | 0,873582 | 0,869522 | 0,066805 |

Cả ba phương pháp đều lựa chọn được biến tương quan giả
trong 100% trường hợp khảo sát.

Kết quả cho thấy ba phương pháp có độ trung thành
ngoài mẫu gần tương đương. Chưa đủ bằng chứng thống kê
để kết luận phương pháp nào vượt trội.

Kết quả chi tiết:

- [Kết quả đối chứng LASSO](Source/results/lasso_benchmark.json)
- [Kết quả đối chứng K-LASSO](Source/results/k_lasso_benchmark.json)
- [Dữ liệu đối chứng CSV](Source/results/k_lasso_benchmark.csv)

## 13. Kiểm thử tự động và tích hợp liên tục

GitHub Actions được sử dụng để tự động kiểm tra mã nguồn
trên Windows và Ubuntu với Python 3.13.

Quy trình kiểm tra gồm:

1. Cài đặt các thư viện theo requirements.txt.
2. Kiểm tra tính tương thích của thư viện.
3. Kiểm tra cú pháp mã nguồn Python.
4. Chạy toàn bộ 32 kiểm thử đơn vị.

Phiên bản mã nguồn đã được xác nhận vượt qua 32/32 kiểm thử
trên cả hai hệ điều hành tại [lần chạy đã xác minh](https://github.com/thieuquang18/ML_LIME_KDD2016/actions/runs/48554531044).

Kiểm thử tự động không thay thế việc chạy lại toàn bộ thực nghiệm
hoặc dựng lại video Manim.

[Xem lịch sử kiểm thử GitHub Actions](https://github.com/thieuquang18/ML_LIME_KDD2016/actions)

## 14. Hạn chế và hướng phát triển

- Dữ liệu tín dụng là dữ liệu tổng hợp, không phải dữ liệu thực tế.
- Việc sinh nhiễu độc lập có thể phá vỡ quan hệ giữa các biến.
- Text-LIME vẫn có độ trung thành ngoài mẫu còn hạn chế.
- Lời giải thích cục bộ không chứng minh quan hệ nhân quả.
- SP-LIME đo độ bao phủ, không trực tiếp đo niềm tin người dùng.
- Chưa thực hiện nghiên cứu với người tham gia.
- Chưa tái lập thực nghiệm LIME trên hình ảnh.
- Ridge + Top-K là biến thể điều chỉnh của nhóm.
- K-LASSO được đối chứng trong thiết lập dữ liệu bảng.

Các kết quả âm và giới hạn thực nghiệm được giữ nguyên
nhằm đảm bảo tính minh bạch và trung thực khoa học.

## 15. Tài liệu tham khảo

Ribeiro, M. T., Singh, S., và Guestrin, C. (2016).

**“Tại sao tôi nên tin bạn?”: Giải thích dự đoán của mọi mô hình phân loại.**

Tên gốc: “Why Should I Trust You?”: Explaining the Predictions of Any Classifier.
Kỷ yếu Hội nghị quốc tế ACM SIGKDD lần thứ 22 về khám phá tri thức và khai phá dữ liệu, trang 1135–1144.

- [DOI: 10.1145/2939672.2939778](https://doi.org/10.1145/2939672.2939778)
- [Bài báo gốc KDD 2016](References/LIME_KDD2016_Paper.pdf)
- [Đề đồ án CSC14005](References/CSC14005_Course_Project.pdf)
- [Mã nguồn thực nghiệm của tác giả](https://github.com/marcotcr/lime-experiments)
- [Tài liệu scikit-learn](https://scikit-learn.org/)
- [Tài liệu Manim](https://docs.manim.community/)

## 16. Liên kết đồ án

| Thành phần | Đường dẫn |
| --- | --- |
| Kho mã nguồn GitHub | [Xem toàn bộ đồ án](https://github.com/thieuquang18/ML_LIME_KDD2016) |
| Video thuyết trình YouTube | [Xem video Manim](https://www.youtube.com/watch?v=7r4DEWiFIFM) |
| Báo cáo chính thức | [Report.pdf](Report.pdf) |
| Kiểm thử tự động | [GitHub Actions](https://github.com/thieuquang18/ML_LIME_KDD2016/actions) |

---

**Nhóm 9 – CSC14005 – Nhập môn Học máy**

**Trường Đại học Khoa học Tự nhiên – ĐHQG TP.HCM, 2026.**
