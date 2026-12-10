# Trực quan hóa phương pháp LIME bằng Manim

Thư mục này chứa mã nguồn dựng video trình bày nguyên lý LIME và kết quả thực nghiệm của nhóm.

## 1. Yêu cầu và cách thực hiện

- Manim 0.22.1.
- FFmpeg và FFprobe.
- Tài nguyên âm thanh, phụ đề và thông tin thời gian trong thư mục `Video/`.

Chạy các lệnh sau từ thư mục gốc của đồ án trên Windows:

```powershell
py -3.13 -m pip install -r Manim/manim_requirements.txt
.\Manim\BUILD_WINDOWS.cmd
```

## 2. Quy trình dựng video

1. Kết xuất 12 phân cảnh ở độ phân giải 1920 × 1080, 30 khung hình/giây.
2. Căn chỉnh các chương hình ảnh theo thông tin thời gian của lời thuyết minh đã lưu.
3. Chèn dải phụ đề có sẵn và ghép âm thanh thuyết minh gốc.

Quy trình không gọi dịch vụ chuyển văn bản thành giọng nói bên ngoài.

## 3. Tài nguyên và kết quả

| Tệp | Vai trò |
| --- | --- |
| [narration_audio.m4a](../Video/narration_audio.m4a) | Âm thanh thuyết minh |
| [narration_subtitles.mp4](../Video/narration_subtitles.mp4) | Dải phụ đề |
| [narration_timing.json](../Video/narration_timing.json) | Thông tin thời gian và mã băm |
| [narration_vi.txt](../Video/narration_vi.txt) | Kịch bản thuyết minh tiếng Việt |

Giữ nguyên các tài nguyên trên để có thể dựng lại video. Tệp đầu ra là `Video/Manim_Final.mp4`. Thư mục `Manim/media/` được sinh tự động và có thể xóa sau khi dựng thành công.

Tệp thông tin thời gian lưu mã băm của kịch bản, âm thanh và phụ đề (SHA-256 đối với âm thanh và phụ đề). Khi chủ động thay tài nguyên, cần đối chiếu nội dung và thời gian của kịch bản, âm thanh, phụ đề trước khi ghi mã băm mới. Mã băm chỉ xác minh danh tính tệp, không chứng minh nội dung hoặc sự đồng bộ thực tế.

## 4. Nguồn tài liệu và liên kết

- Phương pháp: Ribeiro, Singh và Guestrin (KDD 2016), [DOI](https://doi.org/10.1145/2939672.2939778).
- Số liệu biểu đồ: thực nghiệm mô phỏng của nhóm, đọc từ `Source/results/`.
- [Video thuyết trình trên YouTube](https://www.youtube.com/watch?v=7r4DEWiFIFM).
- [Hướng dẫn chung của đồ án](../README.md).
