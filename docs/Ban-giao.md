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

Linh Khánh phụ trách chuyên môn đánh giá NER, từ quy tắc gán nhãn đến bộ chấm và kết luận về lỗi A–B. Trang phụ trách chuẩn bị dữ liệu, gán nhãn lượt đầu và chạy lại thực nghiệm theo cấu hình đã chốt. Vanh phụ trách mô hình, tích hợp và chốt hướng cùng nhóm.

| Thẻ | Thành viên | Hạn | Đầu ra |
|---|---|---|---|
| T01 · Hướng dẫn nhãn | Linh Khánh | 19/11 | Quy tắc cho hai nhãn và ví dụ ca dễ nhầm. |
| T02 · Chạy thử mô hình | Vanh | 20/11 | Lệnh, checkpoint và đầu ra có vị trí ký tự từ Otter hoặc GLiNER dự phòng. |
| T03 · Lấy mẫu phát triển | Trang | 20/11 | Chọn 40 đoạn từ tập `dev` đã chuẩn bị, gồm cả đoạn không có thực thể. |
| T04 · Gán nhãn dev | Trang | 22/11 | Gán nhãn lượt đầu cho 40 đoạn theo T01, ghi vị trí ký tự và đánh dấu các ca cần Linh Khánh xem. |
| T05 · Gán chéo | Linh Khánh | 22/11 | Gán độc lập 10 trong 40 đoạn để kiểm tra quy tắc nhãn trước khi đối chiếu với Trang. |
| T06 · Chạy cấu hình A và B | Vanh | 23/11 | Lệnh chạy hai cấu hình dùng chung mô hình và ngưỡng. |
| T07 · Xây và kiểm bộ chấm NER | Linh Khánh | 23/11 | Precision, recall và F1 theo nhãn. Chỉ tính đúng khi khớp cả vị trí và loại thực thể. Kiểm thử ca sai ranh giới, sai nhãn và đoạn rỗng. Vanh rà cách tính. |
| T08 · Khóa nhãn dev | Linh Khánh | 23/11 | Chốt các ca bất đồng cùng Trang, cập nhật hướng dẫn nếu cần và bàn giao 40 đoạn đã rà. |
| T09 · Đánh giá và phân tích pilot | Linh Khánh | 24/11 | Trang chạy A–B trên cùng 40 đoạn và bàn giao dự đoán, log. Linh Khánh chấm F1 theo nhãn, đối chiếu ít nhất 5 ca khác nhau nếu có và ghi nhận định để chốt T10. |
| T10 · Chốt hướng | Vanh | 25/11 | Quyết định cùng cả nhóm dựa trên kết quả T09. Sau đó khóa cấu hình để chấm public test. |
