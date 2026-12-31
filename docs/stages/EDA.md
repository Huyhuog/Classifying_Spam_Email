# EDA và bàn giao dữ liệu — TV1

Báo cáo sinh từ hai CSV hiện có; EDA chi tiết chỉ sử dụng train. Đây chưa phải kết quả mô hình.

## 1. Kiểm tra đầu vào và split

| source | raw_rows | valid_rows | invalid_text | invalid_label | label_mismatch | ham | spam | unique_contents | duplicate_rows | conflicting_groups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| emails.csv | 5728 | 5728 | 0 | 0 | 0 | 4360 | 1368 | 5505 | 223 | 0 |
| spam_ham_dataset.csv | 5171 | 5171 | 0 | 0 | 0 | 3672 | 1499 | 4888 | 283 | 0 |

Tổng 10,899 dòng; loại 0 dòng không hợp lệ, 0 dòng thuộc nhóm nhãn mâu thuẫn và 525 dòng trùng; còn 10,374 nội dung. Có 19 khóa nội dung xuất hiện ở cả hai nguồn.

Khóa trùng dùng chung clean_text với preprocessing: giải mã HTML entity, chuyển chữ thường, bỏ tiền tố Subject:, thẻ HTML và ký tự ngoài a-z/0-9, chuẩn hóa khoảng trắng. Chỉ dùng khóa để khử trùng trước split; giữ text gốc cho EDA và trích tín hiệu. Giữ bản đầu theo thứ tự emails.csv rồi spam_ham_dataset.csv. Cột source chỉ ghi nguồn của bản được giữ, không đại diện toàn bộ nguồn xuất hiện của nội dung trùng. Chưa thực hiện phát hiện gần trùng.

| split | rows | ham | spam |
| --- | --- | --- | --- |
| train | 7261 | 5282 | 1979 |
| validation | 1556 | 1132 | 424 |
| test | 1557 | 1132 | 425 |

Split phân tầng 70/15/15 với seed 42; không giao nhau theo record_id hoặc khóa nội dung. Mã dòng gồm tên nguồn và chỉ số bản ghi CSV bắt đầu từ 0.

## 2. Biểu đồ và nhận xét trên train

![label_distribution](../../reports/eda/figures/label_distribution.png)

Spam chiếm 27.26% train. Cần báo precision/recall/F1, không chỉ accuracy; chưa resampling hoặc ép tỷ lệ 50/50.

![length_distribution](../../reports/eda/figures/length_distribution.png)

Histogram dùng log(1 + độ dài) để nhìn cả email ngắn và dài; mật độ chuẩn hóa riêng từng nhãn, cùng bins. Đây là biến đổi hiển thị, không phải preprocessing mô hình. Không spam: median 830 ký tự, 182 từ; Spam: median 651 ký tự, 132 từ.

![top_tokens](../../reports/eda/figures/top_tokens.png)

Tách token bằng [a-z]+ trên chữ thường rồi lọc ENGLISH_STOP_WORDS của scikit-learn; tần suất tính trên 1.000 token còn lại trong từng nhãn. Không tải NLTK, chưa xóa riêng tên người/nguồn. Top 3 Không spam: ect, enron, subject; Top 3 Spam: subject, s, com. Đây là liên hệ trong train, không chứng minh từ đó quyết định nhãn.

![source_distribution](../../reports/eda/figures/source_distribution.png)

Đối chiếu số lượng và tỷ lệ nhãn theo nguồn để phát hiện lệch nguồn. Nhãn có thể liên hệ với cách thu thập; hai nguồn không bảo đảm hai miền dữ liệu độc lập.

![text_signals](../../reports/eda/figures/text_signals.png)

Tính tỷ lệ email chứa HTML, tiền tố Subject:, ! và $ trên văn bản gốc của train. Đây là tín hiệu để đề xuất thử nghiệm, chưa chứng minh cải thiện mô hình.

| Nguồn giữ lại | Không spam | Spam | Spam (%) |
| --- | --- | --- | --- |
| emails.csv | 2884 | 956 | 24.9 |
| spam_ham_dataset.csv | 2398 | 1023 | 29.9 |

Tỷ lệ dấu hiệu theo nhãn (% email train):

| spam | HTML | Subject: | ! | $ |
| --- | --- | --- | --- | --- |
| Không spam | 0.0 | 100.0 | 18.1 | 9.84 |
| Spam | 0.0 | 100.0 | 55.48 | 26.58 |

Đối chiếu bảng dấu hiệu trước khi chọn đặc trưng: dấu hiệu có cùng tỷ lệ ở hai lớp chưa cho thấy khả năng phân biệt trong train. Token một ký tự như s/t có thể sinh ra do tách dấu nháy; đây là giới hạn cách đếm từ, cần cân nhắc khi thiết kế tokenizer cho model thay vì coi mọi token phổ biến là từ có nghĩa.

Thống kê độ dài đầy đủ: [CSV](../../reports/eda/length_statistics.csv); top từ: [CSV](../../reports/eda/token_frequencies.csv).

## 3. Đánh giá bốn tiêu chí

- **Size:** 7,261 email train sau kiểm tra; chưa kết luận đủ cho mọi tình huống thực tế.
- **Quality:** đã kiểm tra schema, nhãn, text thiếu/rỗng, trùng và nhãn mâu thuẫn; xem bảng audit. Chưa kiểm chứng thủ công toàn bộ nhãn.
- **Diversity:** hai nguồn thu thập, có nội dung chồng lặp; từ phổ biến cho thấy cần xem xét tín hiệu tên riêng/nguồn. Chưa chứng minh đại diện email ngoài thực tế hoặc đa ngôn ngữ.
- **Relevance:** nội dung email tiếng Anh có nhãn spam/ham, phù hợp bài phân loại văn bản; chưa xác minh lại giấy phép hoặc nguồn xuất xứ cuối của từng email.

## 4. Kết luận và bàn giao TV4

- Đề xuất preprocessing: xem xét tiền tố Subject:, HTML, chuẩn hóa chữ thường/khoảng trắng và stop words; quyết định từ train, dùng cùng quy trình cho ba tập và email mới. Cách đếm từ ở EDA không tự động trở thành cách xử lý mô hình.
- Đặc trưng đề xuất: TF-IDF unigram làm mốc; thử bigram, độ dài và dấu hiệu !/$/HTML theo kế hoạch phát triển. Giữ tín hiệu trước khi xóa dấu câu; chưa khẳng định các đề xuất giúp tăng điểm.
- Không tự động xóa enron, tên riêng hoặc subject chỉ vì chúng phổ biến; kiểm tra nguy cơ lệch nguồn và đánh giá lựa chọn bằng validation.
- Chỉ fit preprocessing học từ dữ liệu và TF-IDF trên train. Không resampling validation/test; nếu cần cân bằng train phải ghi rõ và xử lý trong fold train khi cross-validation.
- TV4 nhận ba tập cố định [train](../../datasets/train.csv), [validation](../../datasets/validation.csv), [test](../../datasets/test.csv). Chưa preprocessing mô hình hoặc trích xuất TF-IDF trong báo cáo này.

## 5. Tái lập và giới hạn

Chạy toàn bộ [notebook](../../notebook/classifying_spam_email.ipynb) từ kernel sạch. Notebook tự xác định thư mục gốc khi mở tại root hoặc notebook/, không tải tài nguyên qua mạng. Đầu ra được tái tạo theo thứ tự nguồn cố định và seed 42.

Checksum, phiên bản thư viện, audit và số dòng: [data_audit.json](../../reports/eda/data_audit.json). Không so sánh checksum giữa hai lần chạy nếu đã đổi file gốc mà chưa ghi nhận phiên bản dữ liệu.

Chưa huấn luyện mô hình, chưa EDA nội dung validation/test, chưa xác minh lại giấy phép; không kết luận độ chính xác hoặc khả năng tổng quát hóa từ EDA.
