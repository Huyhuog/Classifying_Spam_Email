# Preprocessing và TF-IDF — TV4

Đã ghép các cell vào mục 6–7 của [notebook tổng](../notebook/classifying_spam_email.ipynb). Notebook dùng trực tiếp các tập chia của TV1 trong bộ nhớ; không đọc hoặc chia lại lần nữa. Giữ kiểm tra chặn TF-IDF khi còn trùng chéo.

## Input và output

- Input: `datasets/train.csv`, `validation.csv`, `test.csv` và kết luận EDA của TV1.
- Output: cột `clean_text`; khi không còn trùng chéo, `build_features` trả về vectorizer fit trên train và ma trận thưa của ba tập.

## Quy trình làm sạch

```mermaid
flowchart TD
    A[text gốc] --> B[Giải mã HTML entity, chuyển chữ thường]
    B --> C[Bỏ tiền tố Subject:]
    C --> D[Bỏ thẻ HTML]
    D --> E[Bỏ ký tự ngoài a-z, 0-9]
    E --> F[Chuẩn hóa khoảng trắng]
    F --> G{Rỗng?}
    G -- Có --> H[Loại dòng]
    G -- Không --> I[clean_text]
```

## Quy tắc và lý do

| Bước | Lý do |
| --- | --- |
| Chữ thường, chuẩn hóa khoảng trắng | Quy tắc cố định theo PIPELINE.md |
| Bỏ thẻ HTML | Theo đề bài; áp dụng cố định |
| Bỏ tiền tố `Subject:` | Train: cả hai lớp đều 100% có tiền tố, không giúp phân biệt |
| Bỏ dấu câu, giữ chữ và số | Đề bài yêu cầu; TF-IDF mốc chỉ dùng từ. Tín hiệu `!`, `$` sẽ trích từ `text` gốc khi thử đặc trưng |
| Bỏ stop words tiếng Anh (ở TF-IDF) | Train: stop words chiếm khoảng 37–38% số từ ở cả hai lớp |
| TF-IDF unigram, fit trên train | Mốc đề xuất trong EDA; chống leakage |

Email mới dùng `clean_new_email`: báo lỗi nếu sai kiểu hoặc rỗng sau làm sạch.

## Kết quả đã chạy (main, 28/12/2026)

| Tập | Trước | Sau | Rỗng bị loại |
| --- | ---: | ---: | ---: |
| train | 7284 | 7283 | 1 |
| validation | 1561 | 1561 | 0 |
| test | 1562 | 1561 | 1 |

Số nội dung trùng chéo sau làm sạch: train–validation 8, train–test 5, validation–test 3. Đây là số nội dung khác nhau bị trùng, không phải tổng số dòng email trùng.

## Trạng thái: chưa đạt mốc M3

Theo PIPELINE.md, còn trùng chéo thì dừng, thống nhất quy tắc nhóm theo nội dung và tạo lại tập chia (TV1). Vì vậy chưa bàn giao TF-IDF cho TV2, TV3, TV5. Đề xuất: TV1 gộp nhóm theo `clean_text` trước khi chia. Feature Engineering làm sau khi có baseline.

## Cách chạy

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.run_features
```
