# Trích xuất đặc trưng TF-IDF — TV4

## Cách làm

TF-IDF đổi mỗi email thành một dãy số: từ xuất hiện nhiều trong email nhưng ít gặp ở email khác có trọng số cao hơn.

- Input: cột `clean_text` (xem [PREPROCESSING.md](PREPROCESSING.md)).
- Cấu hình mốc: unigram, bỏ stop words tiếng Anh.
- `fit_transform` trên train; chỉ `transform` validation và test.
- Output: vectorizer và ba ma trận thưa cùng số cột (`src/features.py`).

## Kiểm chứng

`tests/test_features.py` kiểm tra từ chỉ có ở validation/test không lọt vào từ vựng và ba ma trận cùng số cột.

## Trạng thái

Chưa bàn giao ma trận cho TV2, TV3, TV5 vì split còn trùng chéo sau làm sạch.

## Bước sau (chưa làm)

Sau khi có baseline, thử bigram, tần suất `!`, `$`, chữ hoa và độ dài email; chọn bằng validation.
