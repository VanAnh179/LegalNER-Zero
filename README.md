# LegalNER-Zero

Đồ án nhận diện tên cơ quan (`CO_QUAN`) và dẫn chiếu văn bản pháp luật (`VAN_BAN`) tiếng Việt theo hướng zero-shot. Nhóm so sánh cấu hình **A** (chỉ đọc đoạn đích) với cấu hình **B** (thêm tiêu đề Điều/Mục và tối đa một câu liền kề mỗi bên trong cùng Điều/Mục) trên cùng mô hình [Otter](https://huggingface.co/whoisjones/otter-cross-mmbert) (`configs/ner_ab.json`, revision `8729188e`, ngưỡng `0,50`), chốt cấu hình trên tập phát triển Sở hữu trí tuệ (40 đoạn) và chấm zero-shot trên hai miền giữ riêng của public test là Bất động sản (60 đoạn) và Thủ tục tố tụng (60 đoạn). Phần ứng dụng minh họa dùng đầu ra cấu hình B qua bộ lọc hậu xử lý để chèn gợi ý `HY_TERMS` khi dịch lại các đoạn nghi sai thực thể bằng Hy-MT2.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
| --- | --- |
| `src/legalner_zero/structure.py` | Phân đoạn văn bản pháp lý giữ nguyên vị trí ký tự gốc và nhận dạng tiêu đề Điều/Mục. |
| `src/legalner_zero/prepare_vlsp.py` | Chuẩn hóa dữ liệu VLSP (train/public test), lọc trùng và xuất tệp đoạn có ID. |
| `src/legalner_zero/ner_context.py` | Dựng đầu vào A/B, cắt câu liền kề và chiếu ngược span về vị trí ký tự của đoạn đích. |
| `src/legalner_zero/run_ner_ab.py` | Chạy đối xứng A và B trên cùng mô hình, ngưỡng và danh sách đoạn mục tiêu. |
| `src/legalner_zero/score.py` | Bộ chấm T07 tính Precision, Recall, F1 khớp chính xác `(segment_id, start, end, label)`. |
| `src/legalner_zero/hymt2_demo.py` | Bộ lọc hậu xử lý NER (T20/T22), dựng prompt `HY_TERMS` và cổng hậu kiểm bảo toàn cho demo Hy-MT2. |
| `scripts/sample_dev_segments.py` | Lấy mẫu phân tầng 40 đoạn dev (Sở hữu trí tuệ) và đánh dấu 10 đoạn gán chéo. |
| `scripts/sample_public_test_segments.py` | Lấy mẫu khóa 120 đoạn public test (60 Bất động sản, 60 Thủ tục tố tụng; 30 đoạn gán chéo). |
| `scripts/check_token_budget.py` | Đếm số token đầu vào A/B không cắt trước khi chạy Otter trên public test. |
| `scripts/check_pass1_labels.py` | Kiểm tra tệp nhãn JSONL (ID, thứ tự, chỉ tiêu miền, ranh giới, chồng lấn, cờ `needs_decision`). |
| `scripts/submit_kaggle_ner_ab.py` | Đóng gói và gửi lượt chạy NER A/B lên Kaggle private kernel (CPU/GPU). |
| `scripts/check_ab_predictions.py` | Hậu kiểm `predictions_a.jsonl`, `predictions_b.jsonl` và `run_summary.json`. |
| `scripts/extract_hymt2_baseline.py` | Trích bản dịch gốc Hy-MT2 từ trace VLSP khớp theo 120 đoạn public test. |
| `scripts/run_hymt2_demo.py` | Chạy demo Hy-MT2 20 đoạn (`--dry-run` trên CPU hoặc suy luận với `--model-dir`). |
| `scripts/submit_kaggle_hymt2_demo.py` | Đóng gói và gửi lượt chạy demo Hy-MT2 20 đoạn lên Kaggle GPU (`--dry-run` để kiểm trước). |
| `scripts/build_demo_viewer.py` | Sinh tệp `demo_viewer.html` chạy hoàn toàn offline từ gói bàn giao T29 (`legalner_zero_bundle_20261202.zip`), tự đối chiếu 105 điểm số liệu trước khi ghi. |
| `scripts/check_demo_viewer_browser.py` | Hậu kiểm tùy chọn trên Edge/Chrome headless qua Playwright (lỗi console/mạng, số liệu và tương tác trên cả 2 tab). |
| `configs/ner_ab.json` | Cấu hình khóa cho Otter (checkpoint, revision, mô tả 2 nhãn, ngưỡng `0,50`, `heading_ends` dev). |
| `tests/` | 9 tệp kiểm thử đơn vị (85 unit test khi có `LEGALNER_T29_ZIP`, 82 test không phụ thuộc gói ngoài Git) cho tách đoạn, lấy mẫu, ngữ cảnh A/B, kiểm nhãn, chấm điểm, demo Hy-MT2 và trình dựng demo viewer. |
| `data/` và `outputs/` | Dữ liệu VLSP, tệp nhãn và kết quả chạy lưu cục bộ ngoài Git (Git chỉ theo dõi `.gitkeep`). |

## Cài môi trường

Dùng Python 3.12 trở lên. Từ thư mục gốc trên Windows (PowerShell):

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Các lệnh bên dưới giả định đang chạy từ thư mục gốc với môi trường đã cài `-e .` (hoặc đặt `PYTHONPATH=src` nếu chạy trực tiếp).

## Chuẩn bị dữ liệu và kiểm nhãn

1. **Tách đoạn từ dữ liệu VLSP:** Đặt `en-vi-train.csv` và `en-vi-public_test.csv` từ [VLSP 2026](https://www.aihub.ml/competitions/1033) vào `data/raw/`, rồi chạy:

```powershell
python -m legalner_zero.prepare_vlsp --train data/raw/en-vi-train.csv --public-test data/raw/en-vi-public_test.csv
```

2. **Kiểm tra tệp nhãn JSONL** (hỗ trợ cả một tệp gộp lẫn tách riêng tệp gán chéo qua `--double`):

```powershell
python scripts/check_pass1_labels.py --labels data/annotations/test_pass1_labels.jsonl --double data/annotations/test_pass1_labels_double30.jsonl --sample data/annotations/test_sample_120.jsonl --per-domain 60
```

## Chạy thực nghiệm NER A/B và hậu kiểm

> **Lưu ý:** Luôn truyền toàn bộ tệp `public_test_segments.jsonl` cho `--segments` để cấu hình B lấy đủ câu liền kề ngoài danh sách 120 đoạn mục tiêu.

1. **Chạy cục bộ (CPU hoặc CUDA):**

```powershell
python -m legalner_zero.run_ner_ab --segments data/processed/vlsp_clean/public_test_segments.jsonl --targets data/annotations/test_sample_120.jsonl --config configs/ner_ab.json --out-dir outputs/public_test_120_ab_v1 --device cpu
```

2. **Hoặc chạy trên Kaggle** (thiết lập `KAGGLE_API_TOKEN`, thay `TEN_TAI_KHOAN`; đổi `--accelerator NvidiaTeslaT4` nếu dùng GPU):

```powershell
python scripts/submit_kaggle_ner_ab.py --segments data/processed/vlsp_clean/public_test_segments.jsonl --targets data/annotations/test_sample_120.jsonl --config configs/ner_ab.json --kernel TEN_TAI_KHOAN/legalner-public120-ab --accelerator cpu
kaggle kernels output TEN_TAI_KHOAN/legalner-public120-ab -p outputs/public_test_120_ab_v1
```

3. **Hậu kiểm đầu ra dự đoán A/B:**

```powershell
python scripts/check_ab_predictions.py --targets data/annotations/test_sample_120.jsonl --run-dir outputs/public_test_120_ab_v1 --expected-count 120 --threshold 0.5
```

## Chấm điểm bằng bộ chấm T07 (`score.py`)

Chấm khớp chính xác `(segment_id, start, end, label)` cho toàn tập hoặc từng miền (`Bat_dong_san`, `Thu_tuc_to_tung`, `all`):

```powershell
python -m legalner_zero.score --gold data/annotations/test120_reviewed_labels.jsonl --pred outputs/public_test_120_ab_v1/predictions_a.jsonl
python -m legalner_zero.score --gold data/annotations/test120_reviewed_labels.jsonl --pred outputs/public_test_120_ab_v1/predictions_b.jsonl
```

Để chấm từng miền với các tệp đã tách miền trong `outputs/public_test_120_eval/`:

```powershell
python -m legalner_zero.score --gold outputs/public_test_120_eval/gold_Bat_dong_san.jsonl --pred outputs/public_test_120_eval/pred_B_Bat_dong_san.jsonl
python -m legalner_zero.score --gold outputs/public_test_120_eval/gold_Thu_tuc_to_tung.jsonl --pred outputs/public_test_120_eval/pred_B_Thu_tuc_to_tung.jsonl
```

## Chạy demo minh họa Hy-MT2 (`HY_TERMS`, 20 đoạn)

1. **Chạy `dry-run` trên CPU** (kiểm tra bộ lọc hậu xử lý NER, phát hiện nghi sai và tạo prompt `HY_TERMS` mà không cần nạp trọng số Hy-MT2):

```powershell
python scripts/run_hymt2_demo.py --dry-run --baseline outputs/public_test_120_hymt2_baseline/public_test_120_hymt2_baseline.jsonl --demo-ids data/annotations/t22_demo_hymt2/t22_demo_20_ids.txt --t22-csv data/annotations/t22_demo_hymt2/t22_demo_20_ids.csv --glossary data/annotations/t22_demo_hymt2/t22_co_quan_glossary.jsonl --out-dir outputs/hymt2_demo_20_dryrun
```

2. **Chạy suy luận cục bộ** (khi đã có thư mục trọng số HY-MT2 hợp nhất trên máy):

```powershell
python scripts/run_hymt2_demo.py --model-dir PATH/TO/vlsp26-hy-a1-merged --out-dir outputs/hymt2_demo_20 --device cuda --dtype float16
```

3. **Hoặc gửi chạy Kaggle GPU** (thêm `--dry-run` để kiểm đóng gói trước khi đẩy):

```powershell
python scripts/submit_kaggle_hymt2_demo.py --kernel TEN_TAI_KHOAN/legalner-hymt2-demo-20 --model-dataset TEN_DATASET/vlsp26-hy-a1-merged --accelerator NvidiaTeslaT4 --dry-run
python scripts/submit_kaggle_hymt2_demo.py --kernel TEN_TAI_KHOAN/legalner-hymt2-demo-20 --model-dataset TEN_DATASET/vlsp26-hy-a1-merged --accelerator NvidiaTeslaT4
```

## Dựng giao diện demo offline (`demo_viewer.html`)

Dựng một tệp HTML độc lập (mở trực tiếp trên Chrome/Edge, không cần Internet, GPU hay server) từ gói bàn giao T29 đã khóa ngoài Git:

```powershell
python scripts/build_demo_viewer.py outputs/ban_giao_tai_lap/legalner_zero_bundle_20261202.zip -o outputs/demo_viewer/demo_viewer.html
```

Nếu muốn kiểm thêm trên Edge/Chrome headless (cần cài `playwright`):

```powershell
python scripts/check_demo_viewer_browser.py outputs/demo_viewer/demo_viewer.html outputs/ban_giao_tai_lap/legalner_zero_bundle_20261202.zip outputs/demo_viewer/anh
```

## Kiểm thử đơn vị

Chạy toàn bộ kiểm thử đơn vị (chỉ dùng thư viện chuẩn Python, không cần tải mô hình; đặt `LEGALNER_T29_ZIP` để chạy thêm 3 kiểm thử trên gói T29 thật):

```powershell
python -m unittest discover -s tests -v
```
