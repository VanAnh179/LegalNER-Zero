# Bàn giao chạy thử LegalNER-Zero

**Vanh, Linh Khánh, Trang** · Chốt pilot **25/11/2026** · Hạn nộp **16/12/2026**

## Cách bắt đầu

1. Đọc [đề cương](LegalNER-Zero-De-cuong.md) và [hướng dẫn cài đặt](../README.md).
2. Dùng hai CSV train và public test đã nhận từ VLSP. Thành viên cần dữ liệu có thể lấy theo [trang chính thức của cuộc thi](https://www.aihub.ml/competitions/1033). ZIP chứa mã, tài liệu và kiểm thử tổng hợp.
3. Chạy lệnh chuẩn bị dữ liệu trong README. Nếu chỉ tách đoạn hoặc gán nhãn, cài mã dự án bằng `python -m pip install -e .` trong môi trường ảo là đủ. Bộ tách đoạn dùng thư viện chuẩn Python.
4. Kiểm tra môi trường bằng `python -m unittest discover -s tests -v` từ thư mục gốc.

## Phần kế thừa từ VLSP

- `src/legalner_zero/structure.py` kế thừa phần phân đoạn giữ vị trí ký tự từ `document_mt/structure.py` của VLSP, có bổ sung nhận dạng tiêu đề in đậm và đề mục đánh số La Mã.
- `src/legalner_zero/prepare_vlsp.py` đọc đúng hai CSV song ngữ, lấy phía tiếng Việt, lọc văn bản trùng toàn bộ sau khi chuẩn hóa khoảng trắng và chữ hoa, rồi xuất các đoạn thân bài có ID, vị trí và tiêu đề. Nhóm rà thêm đoạn gần trùng khi lấy mẫu.
- Trong `vlsp_segments.jsonl`, lọc `split=dev` để lấy mẫu phát triển. Trường `section_id` dùng để tìm câu lân cận trong cùng điều hoặc mục. Bộ gán nhãn dùng vị trí ký tự trong `text`. Hai trường `start`, `end` chỉ vị trí của đoạn trong văn bản gốc theo quy ước `[start, end)`.
- Phần Hy-MT2 là demo sau pilot. Có thể nối tiếp cơ chế dịch lại và prompt `HY_TERMS` của VLSP khi nhóm chốt cấu hình NER.

## Việc đến mốc pilot

| Thẻ | Thành viên | Hạn | Đầu ra |
|---|---|---|---|
| T01 · Hướng dẫn nhãn | Linh Khánh | 19/11 | Quy tắc cho hai nhãn và ví dụ ca dễ nhầm. |
| T02 · Chạy thử mô hình | Vanh | 20/11 | Lệnh, checkpoint và đầu ra có vị trí ký tự từ Otter hoặc GLiNER dự phòng. |
| T03 · Lấy mẫu phát triển | Trang | 20/11 | Chọn 40 đoạn từ tập `dev` đã chuẩn bị, gồm cả đoạn không có thực thể. |
| T04 · Gán nhãn dev | Linh Khánh | 22/11 | Nhãn và vị trí ký tự của 40 đoạn. |
| T05 · Gán chéo | Trang | 22/11 | Nhãn độc lập cho 10 đoạn. |
| T06 · Chạy cấu hình A và B | Vanh | 23/11 | Lệnh chạy hai cấu hình dùng chung mô hình và ngưỡng. |
| T07 · Viết bộ chấm | Trang | 23/11 | Precision, recall và F1 với điều kiện khớp cả vị trí và nhãn. |
| T08 · Khóa nhãn dev | Linh Khánh | 23/11 | 40 đoạn đã thống nhất sau khi rà các ca bất đồng. |
| T09 · Chấm pilot | Trang | 24/11 | Bảng A–B và ví dụ lỗi trên cùng 40 đoạn. |
| T10 · Chốt hướng | Vanh | 25/11 | Quyết định cùng cả nhóm dựa trên kết quả T09. Sau đó khóa cấu hình để chấm public test. |
