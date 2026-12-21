# LegalNER-Zero

Nhận diện tên cơ quan nhà nước `CO_QUAN` và dẫn chiếu văn bản quy phạm `VAN_BAN` trong văn bản pháp luật tiếng Việt theo hướng thuần zero-shot, kết hợp ứng dụng dịch máy Việt-Anh bảo toàn thực thể trên mô hình HY-MT2-1.8B giữ nguyên trọng số.

## Bài toán và cách tiếp cận

Toàn bộ quá trình huấn luyện, tạo prompt và chọn cấu hình không dùng bất kỳ câu gán nhãn tay nào ở miền pháp lý đích. Thay vào đó, dữ liệu bạc được chưng cất tự động từ kho song ngữ pháp lý VLSP qua ba góc nhìn: Qwen2.5-14B chạy 3 lượt bỏ phiếu, câu dịch tiếng Anh của người dịch dùng để gán trọng số tin cậy và bộ 13 luật tất định chuẩn hóa biên kèm 669 mẫu âm cứng. Nguồn dữ liệu này tạo ra 2.000 đoạn huấn luyện, 200 đoạn phát triển và 365 cặp thuật ngữ Việt-Anh sạch.

Trên cùng tập bạc, dự án đối chứng hai kiến trúc nhận diện là bộ mã hóa chấm span LegalGLiNER-Zero gọi tắt là `M1` và mô hình sinh LegalGoLLIE-Zero gọi tắt là `M2` dùng Qwen2.5-3B tinh chỉnh QLoRA. Đầu ra từ `M1-full` cùng từ điển 365 cặp sau đó được nối vào pipeline dịch lại Việt-Anh trên HY-MT2-1.8B đóng băng, kiểm soát bằng cổng hậu kiểm 11 luật để bảo toàn số hiệu và tên cơ quan mà không làm lệch nghĩa câu.

## Kết quả chính

### Nhận diện thực thể

Đánh giá trên ba tầng dữ liệu giữ nguyên nhãn gốc gồm pháp lý Việt Nam VLSP, thủ tục hành chính công PAP_NER và luật quốc tế tiếng Anh IntLawNER. Cột VLSP báo Exact micro F1; hai cột ngoài miền báo lần lượt Exact F1 / Span-IoU F1 ở ngưỡng 0,5, riêng IntLawNER chỉ tính nhãn `VAN_BAN`. Độ trễ và VRAM đo trung bình 3 lượt trên 1 GPU Tesla T4.

| Hệ thống | VLSP 120 đoạn | VLSP 160 đoạn | PAP_NER 2.000 | IntLawNER 605 | Độ trễ | VRAM |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 Otter có ngữ cảnh | 0,364 | - | - | - | 24,94 ms | 1,73 GB |
| B1 GLiNER zero-shot | 0,533 | 0,527 | 0,434 / 0,611 | 0,000 / 0,000 | 28,73 ms | 1,20 GB |
| M2 Qwen-3B QLoRA | 0,726 | 0,705 | 0,233 / 0,312 | 0,013 / 0,088 | 1.628,18 ms | 5,03 GB |
| **M1-full chính thức** | **0,773** | **0,795** | **0,349 / 0,451** | **0,310 / 0,653** | **28,76 ms** | **1,20 GB** |
| M1-case-aug phân tích sau khóa | 0,831 | 0,829 | 0,544 / 0,669 | 0,323 / 0,657 | 28,78 ms | 1,20 GB |

### Dịch máy Việt-Anh trên HY-MT2-1.8B đóng băng

Đối chứng bản gốc `MT-0` với các cấu hình dịch lại có gợi ý dùng `M1-full` và từ điển 365 cặp. EPR số đo tỉ lệ giữ nguyên số hiệu văn bản; EPR tên đo tỉ lệ giữ đúng tên cơ quan trên 200 câu PAP_NER; COMET tính trên 155 đơn vị tham chiếu sạch của 9 tài liệu VLSP; cột cuối là số lỗi nặng đổi nghĩa pháp lý khi đọc tay toàn bộ 25 câu PAP thay đổi và 20 đoạn đối chứng VLSP.

| Cấu hình | EPR số | EPR tên PAP 200 | COMET VLSP | Lỗi nặng đọc tay |
| --- | :---: | :---: | :---: | :---: |
| MT-0 gốc | 1,000 | 0,408 | 0,843 | 0 |
| **MT-2 tham lam + cổng 11 luật** | **1,000** | **0,446** | **0,844** | **0** |
| MT-3 MBR 9 ứng viên | 1,000 | 0,449 | 0,844 | 3 |
| MT-4 MBR + nhất quán tài liệu | 1,000 | 0,449 | 0,844 | 2 |

`MT-2` được chọn làm cấu hình chính thức vì giữ 100% số hiệu văn bản, cải thiện có ý nghĩa tỉ lệ giữ tên trên PAP_NER với `p < 0,001` và không phát sinh lỗi nặng đổi nghĩa khi đọc tay.

## Cấu trúc kho mã nguồn

| Đường dẫn | Vai trò |
| --- | --- |
| `src/legalner_zero/v2/` | Mã nguồn chính gồm chưng cất dữ liệu bạc, chuẩn hóa biên, huấn luyện M1/M2, chấm bootstrap và pipeline dịch máy. |
| `scripts/v2/` | Script huấn luyện, suy luận, chấm điểm chính thức, đóng gói SHA-256 và dựng trình xem ngoại tuyến. |
| `configs/v2/` | Cấu hình huấn luyện và tệp khóa `locked_eval_g3.json` lưu mã băm SHA-256 của 21 tệp kết quả chính thức. |
| `src/legalner_zero/`, `scripts/`, `configs/` | Mã nguồn baseline Otter và bộ chấm đối chứng ban đầu. |
| `tests/` | 269 bài kiểm thử đơn vị chạy offline trên CPU. |
| `data/`, `outputs/` | Dữ liệu và đầu ra thực nghiệm lưu cục bộ ngoài Git. |

## Cài đặt và kiểm thử

Yêu cầu Python 3.12 trở lên. Để chạy toàn bộ 269 kiểm thử đơn vị chỉ bằng thư viện chuẩn Python trên Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Để cài đầy đủ môi trường chạy suy luận và huấn luyện:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Tái lập kết quả

Sau khi đặt dữ liệu và dự đoán khóa vào `outputs/v2/`, có thể chạy lại toàn bộ bước chấm điểm, kiểm tra toàn vẹn và dựng trình xem tương tác ngoại tuyến từ thư mục gốc:

```powershell
$env:PYTHONPATH = "src"
python scripts/v2/score_g2_official.py
python scripts/v2/score_m1_case_aug.py
python scripts/v2/t57_human_review.py score --sheet outputs/v2/t57_human_review/phieu_ra_tay_60.csv
python scripts/v2/score_gd3_official.py plan
python scripts/v2/build_repro_bundle_v2.py
python scripts/v2/build_demo_viewer_v2.py
```

Để chạy thêm bước tính BLEU và chrF++ qua `python scripts/v2/score_gd3_official.py score`, cần cài thêm gói `sacrebleu`.
