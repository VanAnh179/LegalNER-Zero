# LegalNER-Zero

Đồ án nhận diện tên cơ quan (`CO_QUAN`) và dẫn chiếu văn bản pháp luật (`VAN_BAN`) tiếng Việt theo hướng thuần zero-shot (`0` mẫu gán nhãn tay khi huấn luyện hay tạo prompt), kết hợp ứng dụng dịch máy bảo toàn thực thể pháp lý Việt–Anh (EA-MT).

- **Phiên bản 1 (v1, mốc đối chứng):** So sánh cấu hình **A** (chỉ đọc đoạn đích) với **B** (thêm tiêu đề Điều/Mục và tối đa một câu liền kề mỗi bên) trên [Otter](https://huggingface.co/whoisjones/otter-cross-mmbert) (`configs/ner_ab.json`), chốt trên 40 đoạn dev Sở hữu trí tuệ và chấm zero-shot trên 120 đoạn public test (`F1 = 0,341 / 0,364`), kèm demo `HY_TERMS` 20 đoạn trên Hy-MT2.
- **Phiên bản 2 (v2, đã chốt Gate 3 — khóa trên `main`):** Chưng cất nhãn bạc 3 góc nhìn (`View 1` Qwen2.5-14B, `View 2` đối chứng song ngữ Việt–Anh, `View 3` hậu kiểm quy tắc v9) để huấn luyện **LegalGLiNER-Zero (`M1-full`)** và **LegalGoLLIE-Zero (`M2`)**, chấm khóa trên 3 tầng benchmark (`VLSP 160`, `PAP_NER 2.000`, `IntLawNER 605`) và đánh giá dịch máy 5 mốc (`MT-0..MT-4`) trên trọng số HY-MT2-1.8B A1 đóng băng. Gate 3 khóa `M1-full` (nhánh NER) và `MT-2` (nhánh EA-MT an toàn nhất, giữ đủ bảng 5 mốc làm bằng chứng khoa học) tại `configs/v2/locked_eval_g3.json`.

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
| `src/legalner_zero/v2/` | Mã nguồn lõi v2: chưng cất bạc 3 góc nhìn, hậu kiểm luật v9, huấn luyện GLiNER/GoLLIE, bộ chấm mở rộng + bootstrap, gióng hàng song ngữ, làm sạch từ điển, pipeline dịch máy EA-MT (`MT-1..MT-4`) và bộ chấm `M-ETA / EPR / DECR / COMET`. |
| `scripts/v2/` | Bộ script chạy v2: huấn luyện & suy luận khóa Gate 2 (`train_gliner_v2.py`, `train_gollie_qlora.py`, `infer_locked_g2_*.py`), chấm khóa Gate 2 (`score_g2_official.py`), kiểm định T57 (`t57_human_review.py`, `build_vlsp_eamt_refs.py`), dịch máy EA-MT (`run_eamt_v2.py`, `submit_kaggle_v2_eamt.py`), chấm khóa Gate 3 (`score_gd3_official.py`, `score_m1_case_aug.py`) và đóng gói tái lập (`build_repro_bundle_v2.py`). |
| `configs/v2/` | Cấu hình khóa v2: `locked_eval_g2.json` (khóa Gate 2 NER), `locked_eval_g3.json` (đóng băng Gate 3 + SHA-256 21 tệp chuẩn), cấu hình chưng cất và huấn luyện GLiNER/GoLLIE. |
| `tests/` | Kiểm thử đơn vị cho cả v1 (`tests/test_*.py`) và v2 (`tests/v2/test_*.py`), chạy hoàn toàn offline không cần tải mô hình (tự nhận gói T29 ngoài Git nếu đặt `LEGALNER_T29_ZIP` hoặc có sẵn trong `outputs/ban_giao_tai_lap/`). |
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

## Chạy và tái lập LegalNER-Zero v2 (Gate 2 & Gate 3)

Toàn bộ cấu hình khóa và mã băm SHA-256 của 21 tệp đầu ra chính thức được lưu trong `configs/v2/locked_eval_g3.json`. Khi đã giải nén các gói dữ liệu/kết quả vào đúng `outputs/v2/`, có thể chạy lại trực tiếp trên CPU:

1. **Chấm lại bảng điểm NER khóa Gate 2 (8 cấu hình, ablation ngữ cảnh, thực thể > 12 token, kiểm toán biên PAP_NER):**

```powershell
$env:PYTHONPATH="src"
python scripts/v2/score_g2_official.py
```

2. **Chấm lại phân tích hậu kiểm `M1-case-aug` so với `M1-full` (T59 / T65):**

```powershell
$env:PYTHONPATH="src"
python scripts/v2/score_m1_case_aug.py
```

3. **Kiểm tra lại kết quả rà tay người thật T57 (60 mẫu song ngữ):**

```powershell
python scripts/v2/t57_human_review.py score --sheet outputs/v2/t57_human_review/phieu_ra_tay_60.csv
```

4. **Chạy thử `dry-run` pipeline dịch máy EA-MT v2 (`MT-1..MT-4`) hoặc gửi chạy Kaggle GPU:**

```powershell
$env:PYTHONPATH="src"
python scripts/v2/run_eamt_v2.py --help
python scripts/v2/submit_kaggle_v2_eamt.py --dry-run --kernel TEN_TAI_KHOAN/legalner-v2-eamt
```

5. **Tái lập kế hoạch & chấm chính thức 5 mốc dịch máy Gate 3 (`MT-0..MT-4`):**

```powershell
$env:PYTHONPATH="src"
python scripts/v2/score_gd3_official.py plan
python scripts/v2/score_gd3_official.py score   # cần cài thêm sacrebleu để tính BLEU/chrF++
```

6. **Đóng gói và kiểm tra gói tái lập v2 (`legalner_zero_v2_bundle.zip`):**

```powershell
$env:PYTHONPATH="src"
python scripts/v2/build_repro_bundle_v2.py
python scripts/v2/build_repro_bundle_v2.py --verify-only outputs/ban_giao_tai_lap/legalner_zero_v2_bundle.zip
```

Lệnh đóng gói tự động kiểm tra đủ 21 tệp khóa theo SHA-256 trong `configs/v2/locked_eval_g3.json`, kiểm lại CSV rà tay T57, chạy toàn bộ kiểm thử đơn vị v1 + v2 và xuất `SHA256SUMS.txt` cùng `BUNDLE_MANIFEST.json` bên trong tệp `.zip`.

## Kiểm thử đơn vị

Chạy toàn bộ kiểm thử đơn vị v1 và v2 (chỉ dùng thư viện chuẩn Python, không cần tải mô hình; đặt `LEGALNER_T29_ZIP` để chạy thêm 3 kiểm thử trên gói T29 thật):

```powershell
$env:PYTHONPATH="src"
python -m unittest discover -s tests -v
```
