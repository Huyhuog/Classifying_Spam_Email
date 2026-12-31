# Trích xuất đặc trưng TF-IDF — TV4

Xem mục 7 của [notebook tổng](../../notebook/classifying_spam_email.ipynb). Phần TF-IDF chỉ chạy khi kiểm tra trùng chéo đạt; biểu đồ đặc trưng bổ sung hiện là quan sát trên train, chưa phải kết quả mô hình.

## Cách làm

TF-IDF đổi mỗi email thành một dãy số: từ xuất hiện nhiều trong email nhưng ít gặp ở email khác có trọng số cao hơn.

- Input: cột `clean_text` (xem [PREPROCESSING.md](PREPROCESSING.md)).
- Cấu hình mốc: unigram, bỏ stop words tiếng Anh.
- `fit_transform` trên train; chỉ `transform` validation và test.
- Output: vectorizer và ba ma trận thưa cùng số cột ([src/features.py](../../src/features.py)).

## Kiểm chứng

`tests/test_features.py` kiểm tra từ chỉ có ở validation/test không lọt vào từ vựng và ba ma trận cùng số cột.

## Trạng thái

Đã chạy notebook tổng sau khi thống nhất khóa khử trùng với `clean_text`: không còn trùng chéo. Ma trận train `(7261, 58990)`, validation `(1556, 58990)`, test `(1556, 58990)`. Nhãn lấy từ `clean_splits[name]["spam"]` tương ứng với `matrices[name]`; test đã loại một dòng rỗng. Chưa train mô hình hoặc dùng test để lựa chọn cấu hình.

## Đặc trưng bổ sung (Feature Engineering)

- `extra_features`: số dấu `!`, số ký hiệu `$`, tỷ lệ chữ hoa, độ dài email, đếm từ `text` gốc.
- `build_engineered_features`: ghép 4 đặc trưng trên với TF-IDF; bộ chia tỷ lệ chỉ fit trên train.
- Bigram: truyền `ngram_range=(1, 2)`.
- Lưu ý: dữ liệu train gần như không còn chữ hoa, nên tỷ lệ chữ hoa ít có giá trị.
- Chưa kết luận cấu hình nào tốt hơn: cần baseline và so sánh trên validation.

## Bước sau

So sánh trên validation: TF-IDF mốc, TF-IDF + bigram, TF-IDF + đặc trưng bổ sung.
