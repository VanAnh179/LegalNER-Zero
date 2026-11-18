# LegalNER-Zero

Đồ án nhận diện tên cơ quan và dẫn chiếu văn bản pháp luật trong tiếng Việt. Nhóm so sánh mô hình đọc từng đoạn với mô hình đọc thêm tiêu đề Điều/Mục và câu lân cận, rồi chấm zero-shot trên hai miền pháp lý giữ riêng. Phần ứng dụng minh họa dùng kết quả nhận diện để sửa lỗi thực thể trong bản dịch Việt–Anh.

**Thành viên** Vanh, Linh Khánh, Trang · **Thời gian** 19/11–16/12/2026

## Cấu trúc thư mục

| Thư mục | Dùng để làm gì |
|---|---|
| `docs/` | [Đề cương](docs/LegalNER-Zero-De-cuong.md) và [bàn giao chạy thử](docs/Ban-giao.md). |
| `src/legalner_zero/` | Mã Python dùng chung để tạo ngữ cảnh, chạy NER và tính điểm. |
| `scripts/` | Các lệnh chuẩn bị dữ liệu, chạy hai cấu hình và xuất bảng kết quả. |
| `configs/` | Cấu hình mô hình, nhãn, ngưỡng dự đoán và tham số của từng lượt chạy. |
| `tests/` | Kiểm thử vị trí ký tự, ranh giới ngữ cảnh và cách tính điểm. |
| `data/raw/` | Văn bản VLSP gốc dùng trong dự án. |
| `data/processed/` | Các đoạn đã tách, ID văn bản và danh sách chia tập. |
| `data/annotations/` | Nhãn thực thể đã gán và đã rà soát. |
| `outputs/` | Dự đoán, log và bảng điểm sinh ra khi chạy. |

Các thư mục `data/` và `outputs/` dùng cho dữ liệu và kết quả trên máy. Git chỉ theo dõi các tệp giữ chỗ trong hai thư mục này.

## Cài môi trường

Dùng Python 3.12 trở lên. Từ thư mục gốc trên Windows, chạy:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` dành cho mô hình chính [Otter](https://huggingface.co/whoisjones/otter-cross-mmbert). Nếu dùng GLiNER dự phòng, thêm `gliner` vào cuối lệnh cài trên.

## Chuẩn bị dữ liệu

Đặt `en-vi-train.csv` và `en-vi-public_test.csv` từ [VLSP 2026](https://www.aihub.ml/competitions/1033) vào `data/raw/`, rồi chạy:

```powershell
.\.venv\Scripts\python.exe -m legalner_zero.prepare_vlsp --train data/raw/en-vi-train.csv --public-test data/raw/en-vi-public_test.csv
```

Lệnh tạo `data/processed/vlsp_segments.jsonl`. Tập `dev` lấy từ miền Sở hữu trí tuệ trong train. Hai miền Bất động sản và Thủ tục tố tụng trong public test dành cho đánh giá zero-shot. Xem [bàn giao](docs/Ban-giao.md) để lấy mẫu, gán nhãn và chạy kiểm thử.
