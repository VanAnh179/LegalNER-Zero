# LegalNER-Zero

**Đề tài.** Nhận diện thực thể pháp lý tiếng Việt zero-shot qua nhiều miền.

**Nhóm** Vanh, Linh Khánh, Trang · **Thời gian** 19/11–16/12/2026

## 1. Bài toán

Nhóm dùng lại văn bản và bộ tách đoạn từ project VLSP để tìm **tên cơ quan** và **dẫn chiếu đến văn bản pháp luật cụ thể**. Nhóm chốt cấu hình trên Sở hữu trí tuệ lấy từ train, rồi đo khả năng nhận diện cùng hai loại thực thể trên Bất động sản và Thủ tục tố tụng lấy từ public test. Hai miền đích được giữ riêng để đánh giá zero-shot.

**Câu hỏi nghiên cứu chính.** Tiêu đề Điều/Mục và câu lân cận có giúp mô hình nhận diện chính xác hơn trên các miền chưa dùng để huấn luyện hay chỉnh cấu hình không?

**Ứng dụng thử.** Dùng thực thể đã nhận diện để sửa một số lỗi trong bản dịch Việt–Anh của Hy-MT2.

## 2. Tham khảo Hibiscus và các nghiên cứu liên quan

| Công trình | Nhóm áp dụng gì |
|---|---|
| **Hibiscus, VLSP 2026** | Dùng cấu trúc chương, điều và đoạn để chia và căn chỉnh văn bản. Lấy ý tưởng dùng **Điều/Mục làm mốc** khi thêm ngữ cảnh và ghép đoạn Việt–Anh. Học cách chốt phép so sánh và tiêu chí trước khi chấm tập giữ riêng. |
| **Otter, EMNLP 2026** | Dùng mô hình NER đa ngôn ngữ có sẵn, trả về đoạn ký tự và nhãn. Otter là ứng viên chính để thử trên dữ liệu VLSP. [Bài báo](https://aclanthology.org/2026.findings-emnlp.2403/) · [Checkpoint](https://huggingface.co/whoisjones/otter-cross-mmbert) |
| **PAP_NER và IntLawNER, 2026** | PAP_NER có nhãn cơ quan và văn bản pháp luật tiếng Việt. IntLawNER cho thấy NER zero-shot có thể gặp khó với các nhãn pháp lý phụ thuộc ngữ cảnh. Dùng hai công trình để tham khảo quy tắc nhãn và phân tích lỗi. [PAP_NER](https://doi.org/10.1371/journal.pone.0353166) · [IntLawNER](https://arxiv.org/abs/2609.22529) |
| **NER có ngữ cảnh và dịch thực thể** | Thêm câu lân cận là một cách bổ sung thông tin cho NER. Khi chấm lỗi dịch, chấp nhận các cách diễn đạt tiếng Anh khác nhau nếu cùng chỉ một thực thể. [Luoma và Pyysalo](https://aclanthology.org/2020.coling-main.78/) · [SemEval EA-MT](https://aclanthology.org/2025.semeval-1.326/) |
| **Extract and Attend, ACL 2023** | Nhận diện thực thể nguồn rồi đưa cách dịch tương ứng vào quá trình dịch. Nhóm áp dụng ý tưởng này khi dịch lại đoạn nghi có lỗi, dùng mẫu gợi ý `HY_TERMS` đã có trong VLSP. [Bài báo](https://aclanthology.org/2023.findings-acl.107/) |

Hibiscus tận dụng cấu trúc chương, điều và đoạn khi dịch văn bản dài. LegalNER-Zero dùng chính cấu trúc đó để chọn ngữ cảnh cho NER. Trong phần ứng dụng, nhóm giữ bản dịch Hy-MT2 hiện có làm mốc và thử sửa theo từng đoạn.

## 3. Hai cấu hình nhận diện

| Cấu hình | Otter đọc gì? | Mục đích |
|---|---|---|
| **A · Mốc so sánh** | Chỉ đoạn cần nhận diện. | Đo khả năng nhận diện với đầu vào hiện có. |
| **B · Thêm ngữ cảnh** | Cùng đoạn, thêm tiêu đề Điều/Mục gần nhất và tối đa một câu trước, một câu sau trong cùng điều. | Đo tác động của việc thêm ngữ cảnh. |

Giữ cùng mô hình, nhãn, ngưỡng dự đoán và tập chấm. Với B, chỉ lấy thực thể có vị trí nằm trong đoạn cần chấm. Thử Otter trên mẫu phát triển trong tuần đầu. Nếu checkpoint không chạy ổn, dùng GLiNER đa ngôn ngữ cho **cả A và B**. [Checkpoint GLiNER](https://huggingface.co/urchade/gliner_multi-v2.1)

## 4. Dữ liệu và cách chấm zero-shot

| Tập | Nguồn trong dữ liệu VLSP | Số đoạn dự kiến |
|---|---|---:|
| Phát triển | Sở hữu trí tuệ · VLSP train · 92 tài liệu nguồn | 40 |
| Kiểm tra | Bất động sản · VLSP public test · 5 tài liệu nguồn | 60 |
| Kiểm tra | Thủ tục tố tụng · VLSP public test · 4 tài liệu nguồn | 60 |

- **Gán nhãn.** Lấy mẫu rải theo tài liệu, gồm cả đoạn không có thực thể. Hai người gán nhãn độc lập 25% số đoạn và thống nhất các ca bất đồng. Rà trùng giữa các tập. Chốt nhãn, ngưỡng và cách lấy ngữ cảnh trên tập phát triển. Nhóm tự gán nhãn NER cho hai miền đích từ văn bản tiếng Việt trong public test và chỉ dùng nhãn đó để tính điểm.
- **Kết quả chính.** So A với B bằng F1 cho từng miền và từng loại thực thể. Một dự đoán đúng khi khớp cả vị trí bắt đầu, vị trí kết thúc và loại thực thể. Báo thêm precision, recall và thời gian chạy. Rà các lỗi cắt thiếu tên, nhầm tên riêng với cụm gọi chung và bỏ sót thực thể.

## 5. Ứng dụng thử vào bản dịch VLSP

```text
Đoạn gốc tiếng Việt ──→ NER ──────────┐
                                     ├→ Đối chiếu thực thể → Dịch lại có gợi ý
Bản dịch Hy-MT2 ─────────────────────┘                              ↓
                                                 Kiểm tra và chọn bản cuối
```

**Gợi ý lấy từ đâu?** NER trả về cụm tiếng Việt và loại thực thể. Với tên cơ quan, pipeline tra cách dịch đã duyệt trong bảng thuật ngữ Việt–Anh được chốt trước. Với số hiệu văn bản, giá trị cần giữ lấy trực tiếp từ đoạn tiếng Việt. Bản dịch tham chiếu của tập kiểm tra dành cho người chấm.

**Gợi ý chèn ở đâu?** Nếu bản dịch nghi sai và có gợi ý đáng tin cậy, pipeline thêm gợi ý **vào đầu prompt gửi Hy-MT2 khi dịch lại đoạn đó** bằng mẫu `HY_TERMS` của VLSP. Ví dụ, với một cặp tên đã duyệt, prompt có dạng:

```text
Reference the following translations:
Bộ Tư pháp translates to Ministry of Justice

Translate the following text into English:
[Đoạn tiếng Việt cần dịch lại]
```

Nhóm chọn một cấu hình NER trên tập phát triển cho phần ứng dụng. Mỗi đoạn có gợi ý đáng tin cậy được dịch lại tối đa một lần. Chọn bản mới khi đã sửa đúng thực thể và qua kiểm tra số liệu, cấu trúc. Trên **20 đoạn lấy từ hai miền đích**, nhóm so bản Hy-MT2 trước và sau sửa, đếm số lỗi thực thể sửa được và số lỗi mới. Đây là kết quả minh họa. Kết luận chính của đề tài dựa trên F1 zero-shot.

## 6. Tiến độ và phân công đề xuất

| Mốc | Vanh | Linh Khánh | Trang |
|---|---|---|---|
| **19–25/11** | Chạy thử Otter, triển khai A và B, chốt cấu hình cùng nhóm. | Chốt quy tắc nhãn, xử lý bất đồng, viết bộ chấm và phân tích lỗi pilot. | Lấy mẫu, gán nhãn lượt đầu cho 40 đoạn và chạy pilot theo cấu hình đã chốt. |
| **26/11–02/12** | Chuẩn bị chạy hai miền đích theo quyết định sau pilot. | Rà chất lượng nhãn tập đích và kiểm bộ chấm. | Chuẩn bị và gán nhãn tập đích theo hướng dẫn. |
| **03–09/12** | Chạy A và B trên hai miền đích. | Phân tích F1 và lỗi theo miền, theo loại thực thể. | Tổng hợp log và chuẩn bị mẫu dịch trước và sau sửa cho demo. |
| **10–16/12** | Đóng gói mã, cấu hình và lệnh chạy lại. | Chốt bảng kết quả, ví dụ lỗi và báo cáo. | Chốt demo trước và sau sửa, cả nhóm rà trước khi nộp. |

**Bàn giao ngày 16/12.** Bộ nhãn kiểm tra, mã tái lập A và B, bảng điểm zero-shot theo miền và demo dịch lại đoạn có lỗi thực thể.
