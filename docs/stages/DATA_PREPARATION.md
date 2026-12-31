# Bàn giao dữ liệu thu thập — TV1

## Trạng thái

Đã gộp hai nguồn, kiểm tra đầu vào, tạo ba tập cố định và EDA chi tiết trên train bằng [notebook](../../notebook/classifying_spam_email.ipynb). Hai CSV gốc được giữ nguyên. Chưa triển khai preprocessing mô hình, TF-IDF hoặc huấn luyện. Xem [báo cáo EDA và bàn giao TV4](EDA.md).

## Nguồn hiện có (`emails.csv`)

| Trường | Thông tin |
| --- | --- |
| Dataset | Spam email Dataset |
| Tác giả trên Kaggle | jackksoncsie |
| URL | https://www.kaggle.com/datasets/jackksoncsie/spam-email-dataset/data |
| License | GNU Lesser General Public License 3.0|
| File gốc trong repo | `datasets/emails.csv` |
| SHA-256 | `52c5305aa14dccda9735e4b9a821604cc2893914b3d8de5458e451bb4555b0ee` |

## Nguồn mới

| Trường | Thông tin |
| --- | --- |
| Dataset | Spam Mails Dataset |
| Tác giả trên Kaggle | venky73 |
| URL | https://www.kaggle.com/datasets/venky73/spam-mails-dataset |
| License | CC0: Public Domain |
| File gốc trong repo | [spam_ham_dataset.csv](../../datasets/spam_ham_dataset.csv) |
| SHA-256 | `65386c0361eb99c0be3835d6488cbb9dda2ae0575eb37d2ab543c52a2c7619cb` |

File này được giữ nguyên như bản tải xuống. Cột đầu có tên rỗng là chỉ số từ `0` đến `5170`; các cột dữ liệu còn lại là `label`, `text`, `label_num`.

## Kết quả kiểm tra đầu vào

| Nguồn | Số bản ghi | Ham (`0`) | Spam (`1`) | Nội dung duy nhất* | Dòng dư do lặp* |
| --- | ---: | ---: | ---: | ---: | ---: |
| `datasets/emails.csv` hiện có | 5.728 | 4.360 | 1.368 | 5.532 | 196 |
| `datasets/spam_ham_dataset.csv` | 5.171 | 3.672 | 1.499 | 4.894 | 277 |

- CSV mới có 5.171 bản ghi; không thiếu `text`, `label` hoặc `label_num`.
- Nhãn chữ và nhãn số khớp trên toàn bộ file: `ham = 0`, `spam = 1`.
- Trong CSV mới có 241 nhóm nội dung lặp; không có nhóm lặp nào có nhãn mâu thuẫn.
- So với nguồn hiện có, có 19 nội dung trùng; tất cả cùng nhãn ham. Không thấy xung đột nhãn giữa hai nguồn.
- Lần kiểm kê trước có **10.407 nội dung** theo khóa chữ thường/khoảng trắng. Bản hiện tại dùng chung `clean_text` với preprocessing, còn **10.374 nội dung** (7.546 ham, 2.828 spam); xem [audit hiện tại](../../reports/eda/data_audit.json).

\* Thống kê kiểm kê nguồn ở trên dùng khóa chữ thường/khoảng trắng cũ. Khóa hiện tại dùng `clean_text`: giải mã HTML entity, chuyển chữ thường, bỏ Subject:, HTML, dấu câu và chuẩn hóa khoảng trắng. Chỉ dùng khóa để so sánh; giữ text gốc. Các số liệu bàn giao hiện tại lấy từ notebook và audit.

## Cách kiểm tra và tái lập

Các số liệu trên được lấy bằng Python `csv.DictReader`, đọc CSV theo cấu trúc CSV chuẩn để nội dung email có xuống dòng vẫn được tính là một bản ghi. Sau đó:

1. Đếm bản ghi, giá trị nhãn, ô trống và số giá trị duy nhất của khóa nội dung.
2. So sánh `label` với `label_num`, và `spam` của CSV hiện có.
3. Dùng khóa chuẩn hóa nêu trên để đếm nội dung trùng, phát hiện nhãn mâu thuẫn và đối chiếu các nguồn.
4. Tính SHA-256 để định danh các file đã kiểm tra.

Khi cần kiểm tra lại checksum từ thư mục gốc repo:

```bash
sha256sum datasets/spam_ham_dataset.csv
```

## Hướng dẫn chuẩn bị và split

Chỉ dùng hai nguồn email (`emails.csv`, `spam_ham_dataset.csv`) cho split bài toán. Chỉ dùng khóa chuẩn hóa để kiểm tra/gộp bản ghi trùng; giữ nguyên nội dung email. Trước khi split, thống nhất bảng dữ liệu chung có `text`, `spam`, `source`, kiểm tra nhãn thiếu/không hợp lệ và xem xét các nhóm trùng có nhãn mâu thuẫn. Không tự gán nhãn nếu phát hiện mâu thuẫn.

Có thể tạo các tập cố định bằng Python khi môi trường đã cài `pandas` và `scikit-learn`:

```python
import pandas as pd
from src.data import load_dataset, prepare_email_data
from src.split import split_data

old = load_dataset()
new = pd.read_csv("datasets/spam_ham_dataset.csv")
data, audit = prepare_email_data(old, new)
splits = split_data(data)
for name, part in splits.items():
    part.to_csv(f"datasets/{name}.csv", index=False)
    print(name, len(part), part["spam"].value_counts().sort_index().to_dict())
```

Tỷ lệ đạt xấp xỉ 70/15/15; số dòng thực tế lệch tối đa do làm tròn và cần ghi lại cùng phân bố nhãn khi bàn giao. Cột `source` giúp truy nguyên nguồn, không phải đặc trưng mô hình. Không fit TF-IDF trước split. Chỉ tạo khóa khử trùng theo quy tắc cố định dùng chung với preprocessing; text gốc không bị thay đổi. Chỉ dùng test để đánh giá cuối sau khi đã chọn cấu hình.

## Việc còn lại

- Nhóm xác nhận bảng thống nhất cho hai nguồn email, cách xử lý nhóm trùng và thống kê split.
- Sau khi thống nhất, tạo và kiểm tra ba file split; chưa đánh dấu checkpoint collect/split hoàn thành trước khi có đầu ra thực tế.
- EDA chi tiết thực hiện trên train theo pipeline nhóm. Không ghi nhận kết quả mô hình ở giai đoạn này.
## Cách chạy và bàn giao hiện tại

Chạy toàn bộ [notebook](../../notebook/classifying_spam_email.ipynb) từ kernel sạch. Logic dùng [module dữ liệu](../../src/data.py), [split](../../src/split.py) và [EDA](../../src/eda.py); không chạy lại đoạn split riêng khác với các thành viên.

| Tập | Tổng số dòng | Ham | Spam |
| --- | ---: | ---: | ---: |
| [Train](../../datasets/train.csv) | 7.261 | 5.282 | 1.979 |
| [Validation](../../datasets/validation.csv) | 1.556 | 1.132 | 424 |
| [Test](../../datasets/test.csv) | 1.557 | 1.132 | 425 |

Ba tập dùng seed 42, phân tầng theo nhãn, không giao nhau theo record_id hoặc khóa nội dung. Giữ text gốc, spam, source và record_id; source là nguồn của bản được giữ sau gộp trùng, không là đặc trưng model.

Checksum emails.csv được cập nhật theo file hiện tại trong repo; giá trị cũ trong tài liệu không khớp. Chưa xác minh nguyên nhân khác byte và không kết luận dữ liệu nguồn đã bị thay đổi nội dung. Lần triển khai EDA kiểm tra lại hash trước/sau và không sửa hai CSV gốc. Thông tin nguồn/license ở trên được giữ theo bàn giao trước, chưa xác minh lại độc lập.

Chi tiết phiên bản thư viện, checksum file gốc/split và audit: [data_audit.json](../../reports/eda/data_audit.json). Báo cáo và hướng đi: [EDA.md](EDA.md); ảnh PNG nằm trong [reports/eda/figures](../../reports/eda/figures/).

## Việc còn lại

- TV4 nhận ba tập cố định và kết luận EDA để triển khai preprocessing/TF-IDF; chỉ fit trên train.
- Kiểm tra lại trùng chéo và nội dung rỗng sau preprocessing.
- Đối chiếu thêm nguồn/giấy phép nếu cần phân phối dữ liệu; không đánh đồng kiểm tra schema với xác minh toàn bộ nhãn hoặc quyền sử dụng.
- Chưa huấn luyện, đánh giá mô hình hoặc khẳng định khả năng tổng quát hóa từ EDA.
