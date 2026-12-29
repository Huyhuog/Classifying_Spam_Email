## 1. Project overview

Quy tắc làm việc cho thành viên và AI: [agents/AGENTS.md](agents/AGENTS.md).

## 2. Problem statement

## 3. Main features

## 4. System architecture

Xem [pipeline nhóm 7 người](docs/PIPELINE.md): collect → kiểm tra đầu vào → split 70/15/15 → EDA trên train → preprocessing/TF-IDF → phát triển mô hình (baseline NB/LR/SVM, Feature Engineering, tuning, ensemble) → chốt phương án bằng validation → test cuối. TV1 phụ trách collect đến EDA sau split; TV4 phụ trách preprocessing và đặc trưng.

Hạn collect: **hết thứ Năm 24/12/2026**, bắt đầu từ 22/12; lịch các bước sau chưa chốt. Xem [timeline nhóm](docs/TIMELINE.md).

## 5. Folder structure

- [Notebook tổng](notebook/classifying_spam_email.ipynb): TV1 ở mục 1–5, preprocessing và features TV4 ở mục 6–7; các phần mô hình 8–10 chưa triển khai.
- [src/data.py](src/data.py), [src/split.py](src/split.py), [src/eda.py](src/eda.py): kiểm tra/gộp nguồn, split và phân tích train.
- [src/preprocessing.py](src/preprocessing.py), [src/features.py](src/features.py): logic TV4, dùng lại trong notebook tổng và CLI.
- [Báo cáo EDA](docs/EDA.md): nhận xét, bốn tiêu chí PDF và kết luận bàn giao TV4.
- [reports/eda](reports/eda/): năm ảnh PNG, bảng thống kê và audit/checksum tái lập.
- [tests](tests/): kiểm tra chuẩn bị dữ liệu, split và EDA.

## 6. Installation / Run / Test

Từ thư mục gốc, cài phụ thuộc bằng `python -m pip install -r requirements.txt`. Mở notebook trong môi trường Jupyter/VS Code hiện có, chọn đúng kernel rồi Restart Kernel → Run All. Notebook chạy được khi kernel bắt đầu ở root hoặc thư mục notebook/; không tải NLTK hoặc dữ liệu qua mạng.

Chạy kiểm tra: `python -m unittest discover -s tests -v`.

Chạy lại notebook tái tạo `datasets/train.csv`, `datasets/validation.csv`, `datasets/test.csv`, biểu đồ và báo cáo từ hai CSV gốc. Không sửa tay các file split; cả nhóm dùng cùng bản được sinh ra. File gốc được kiểm tra SHA-256 trước/sau khi chạy. Các thư viện được ghi phiên bản trong requirements.txt và audit; lần này kiểm chứng trên Python 3.12.

## 7. Example input-output

## 8. Results

Đã hoàn thiện chuẩn bị dữ liệu và EDA train của hai nguồn hiện có. Xem [kết quả và giới hạn](docs/EDA.md); chưa có kết quả huấn luyện hoặc đánh giá mô hình.

Đã tích hợp notebook TV4 vào notebook tổng. Kiểm tra sau làm sạch hiện còn nội dung trùng chéo nên TF-IDF được bỏ qua có chủ đích; chưa đạt mốc bàn giao đặc trưng M3. Xem [trạng thái TV4](docs/PREPROCESSING.md).

## 9. Limitations

## 10. Future improvements
