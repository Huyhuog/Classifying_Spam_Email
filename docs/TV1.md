# Bàn giao dữ liệu thu thập — TV1

## Trạng thái

Đã gộp hai nguồn, kiểm tra đầu vào, tạo ba tập cố định và EDA chi tiết trên train bằng [notebook](../notebook/classifying_spam_email.ipynb). Hai CSV gốc được giữ nguyên. Chưa triển khai preprocessing mô hình, TF-IDF hoặc huấn luyện. Xem [báo cáo EDA và bàn giao TV4](EDA.md).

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
| File gốc trong repo | [spam_ham_dataset.csv](../datasets/spam_ham_dataset.csv) |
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
- Sau khi gộp và kiểm tra các nội dung trùng, hiện có **10.407 nội dung duy nhất**: 7.578 ham và 2.829 spam.

\* Khóa phát hiện trùng chỉ dùng để so sánh: chuyển chữ thường, bỏ khoảng trắng đầu/cuối và đổi nhiều khoảng trắng liên tiếp thành một dấu cách. Nội dung gốc không bị sửa. Cách này không phát hiện các email gần giống nhưng có khác biệt trong văn bản.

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
from sklearn.model_selection import train_test_split

old = pd.read_csv("datasets/emails.csv")[["text", "spam"]].copy()
old["source"] = "emails.csv"

new = pd.read_csv("datasets/spam_ham_dataset.csv")[["text", "label_num"]]
new = new.rename(columns={"label_num": "spam"})
new["spam"] = new["spam"].map({"0": 0, "1": 1}).fillna(new["spam"])
new["spam"] = pd.to_numeric(new["spam"], errors="raise").astype(int)
new["source"] = "spam_ham_dataset.csv"

data = pd.concat([old, new], ignore_index=True)
data["spam"] = pd.to_numeric(data["spam"], errors="raise").astype(int)
if (
    data["text"].isna().any()
    or data["text"].astype(str).str.strip().eq("").any()
    or not data["spam"].isin([0, 1]).all()
):
    raise ValueError("Có text thiếu hoặc nhãn không hợp lệ; cần rà soát trước khi split.")

data["dedup_key"] = (
    data["text"].astype(str).str.lower()
    .str.replace(r"\s+", " ", regex=True).str.strip()
)
conflicts = data.groupby("dedup_key")["spam"].nunique()
if (conflicts > 1).any():
    raise ValueError("Có nội dung trùng nhưng nhãn mâu thuẫn; cần nhóm quyết định.")
data = data.drop_duplicates("dedup_key", keep="first").drop(columns="dedup_key")

train, remainder = train_test_split(
    data, test_size=0.30, random_state=42, stratify=data["spam"]
)
validation, test = train_test_split(
    remainder, test_size=0.50, random_state=42, stratify=remainder["spam"]
)

for name, split in [
    ("train", train), ("validation", validation), ("test", test)
]:
    split.to_csv(f"datasets/{name}.csv", index=False)
    print(name, len(split), split["spam"].value_counts().sort_index().to_dict())
```

Tỷ lệ đạt xấp xỉ 70/15/15; số dòng thực tế lệch tối đa do làm tròn và cần ghi lại cùng phân bố nhãn khi bàn giao. Cột `source` giúp truy nguyên nguồn, không phải đặc trưng mô hình. Không fit TF-IDF hoặc làm sạch văn bản trong bước collect/split; phần đó thuộc công đoạn sau. Chỉ dùng test để đánh giá cuối sau khi đã chọn cấu hình.

## Việc còn lại

- Nhóm xác nhận bảng thống nhất cho hai nguồn email, cách xử lý nhóm trùng và thống kê split.
- Sau khi thống nhất, tạo và kiểm tra ba file split; chưa đánh dấu checkpoint collect/split hoàn thành trước khi có đầu ra thực tế.
- EDA chi tiết thực hiện trên train theo pipeline nhóm. Không ghi nhận kết quả mô hình ở giai đoạn này.
## Cách chạy và bàn giao hiện tại

Chạy toàn bộ [notebook](../notebook/classifying_spam_email.ipynb) từ kernel sạch. Logic dùng [module dữ liệu](../src/data.py), [split](../src/split.py) và [EDA](../src/eda.py); không chạy lại đoạn split riêng khác với các thành viên.

| Tập | Tổng số dòng | Ham | Spam |
| --- | ---: | ---: | ---: |
| [Train](../datasets/train.csv) | 7.284 | 5.304 | 1.980 |
| [Validation](../datasets/validation.csv) | 1.561 | 1.137 | 424 |
| [Test](../datasets/test.csv) | 1.562 | 1.137 | 425 |

Ba tập dùng seed 42, phân tầng theo nhãn, không giao nhau theo record_id hoặc khóa nội dung. Giữ text gốc, spam, source và record_id; source là nguồn của bản được giữ sau gộp trùng, không là đặc trưng model.

Checksum emails.csv được cập nhật theo file hiện tại trong repo; giá trị cũ trong tài liệu không khớp. Chưa xác minh nguyên nhân khác byte và không kết luận dữ liệu nguồn đã bị thay đổi nội dung. Lần triển khai EDA kiểm tra lại hash trước/sau và không sửa hai CSV gốc. Thông tin nguồn/license ở trên được giữ theo bàn giao trước, chưa xác minh lại độc lập.

Chi tiết phiên bản thư viện, checksum file gốc/split và audit: [data_audit.json](../reports/eda/data_audit.json). Báo cáo và hướng đi: [EDA.md](EDA.md); ảnh PNG nằm trong [reports/eda/figures](../reports/eda/figures/).

## Việc còn lại

- TV4 nhận ba tập cố định và kết luận EDA để triển khai preprocessing/TF-IDF; chỉ fit trên train.
- Kiểm tra lại trùng chéo và nội dung rỗng sau preprocessing.
- Đối chiếu thêm nguồn/giấy phép nếu cần phân phối dữ liệu; không đánh đồng kiểm tra schema với xác minh toàn bộ nhãn hoặc quyền sử dụng.
- Chưa huấn luyện, đánh giá mô hình hoặc khẳng định khả năng tổng quát hóa từ EDA.
