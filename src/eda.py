import hashlib
import json
import re
from collections import Counter
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


LABELS = {0: "Không spam", 1: "Spam"}
COLORS = {0: "#4477AA", 1: "#EE6677"}


def text_features(train):
    features = train[["spam", "source"]].copy()
    features["characters"] = train["text"].str.len()
    features["words"] = train["text"].str.split().str.len()
    features["HTML"] = train["text"].str.contains(r"<[^>]+>", regex=True)
    features["Subject:"] = train["text"].str.contains(r"^\s*subject\s*:", case=False, regex=True)
    features["!"] = train["text"].str.contains("!", regex=False)
    features["$"] = train["text"].str.contains("$", regex=False)
    return features


def token_frequencies(train, top_n=15):
    rows = []
    for label in LABELS:
        counts = Counter()
        for text in train.loc[train["spam"].eq(label), "text"]:
            tokens = re.findall(r"[a-z]+", text.lower())
            counts.update(token for token in tokens if token not in ENGLISH_STOP_WORDS)
        total = sum(counts.values())
        for token, count in counts.most_common(top_n):
            rows.append({
                "spam": label, "token": token, "count": count,
                "per_1000_tokens": count / total * 1000,
            })
    return pd.DataFrame(rows, columns=["spam", "token", "count", "per_1000_tokens"])


def length_statistics(train):
    return (
        text_features(train).groupby("spam")[["characters", "words"]]
        .describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99])
        .round(2)
    )


def plot_eda(train):
    features = text_features(train)
    figures = {}
    counts = train["spam"].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(list(LABELS.values()), counts, color=list(COLORS.values()))
    ax.bar_label(bars, labels=[f"{n:,} ({n / len(train):.1%})" for n in counts], padding=4)
    ax.set(title="Phân bố nhãn trên train", ylabel="Số email")
    ax.margins(y=0.15)
    figures["label_distribution"] = fig

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, column, title in zip(axes, ["characters", "words"], ["ký tự", "từ"]):
        values = np.log1p(features[column])
        bins = np.histogram_bin_edges(values, bins=35)
        for label in LABELS:
            selected = values[features["spam"].eq(label)]
            if not selected.empty:
                ax.hist(selected, bins=bins, density=True, alpha=0.5,
                        label=LABELS[label], color=COLORS[label])
        ax.set(title=f"Độ dài theo số {title}", xlabel=f"log(1 + số {title})", ylabel="Mật độ trong từng nhãn")
        ax.legend()
    figures["length_distribution"] = fig

    frequencies = token_frequencies(train)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, label in zip(axes, LABELS):
        selected = frequencies.loc[frequencies["spam"].eq(label)].iloc[::-1]
        if selected.empty:
            ax.text(0.5, 0.5, "Không có token hợp lệ", ha="center", transform=ax.transAxes)
        else:
            ax.barh(selected["token"], selected["per_1000_tokens"], color=COLORS[label])
        ax.set(title=LABELS[label], xlabel="Lần xuất hiện / 1.000 token đã lọc")
    fig.suptitle("Top từ trên train — cùng cách tách token và lọc stop words")
    figures["top_tokens"] = fig

    by_source = pd.crosstab(train["source"], train["spam"]).reindex(columns=[0, 1], fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    by_source.sum(axis=1).plot.bar(ax=axes[0], color="#228833", rot=15)
    axes[0].set(title="Số mẫu train theo nguồn giữ lại", ylabel="Số email", xlabel="")
    (by_source.div(by_source.sum(axis=1), axis=0) * 100).rename(columns=LABELS).plot.bar(
        stacked=True, ax=axes[1], color=list(COLORS.values()), rot=15
    )
    axes[1].set(title="Tỷ lệ nhãn trong từng nguồn — train", ylabel="%", xlabel="")
    figures["source_distribution"] = fig

    fig, ax = plt.subplots(figsize=(9, 4))
    signals = features.groupby("spam")[["HTML", "Subject:", "!", "$"]].mean().T * 100
    signals.rename(columns=LABELS).plot.bar(ax=ax, color=[COLORS[label] for label in signals.columns], rot=0)
    ax.set(title="Tỷ lệ email có dấu hiệu văn bản — train", ylabel="% email", xlabel="")
    ax.set_ylim(0, 110)
    figures["text_signals"] = fig
    for fig in figures.values():
        fig.tight_layout()
    return figures


def markdown_table(frame):
    return "\n".join([
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None)],
    ])


def write_report(root, train, audit, splits):
    output = root / "reports" / "eda"
    output.mkdir(parents=True, exist_ok=True)
    report_directory = root / "docs" / "stages"
    report_directory.mkdir(parents=True, exist_ok=True)
    hashes = {
        name: hashlib.sha256((root / "datasets" / name).read_bytes()).hexdigest()
        for name in ["emails.csv", "spam_ham_dataset.csv"]
    }
    split_rows = []
    for name, data in splits.items():
        counts = data["spam"].value_counts()
        split_rows.append({"split": name, "rows": len(data),
                           "ham": int(counts.get(0, 0)), "spam": int(counts.get(1, 0))})
    manifest = {
        "source_sha256": hashes, "seed": 42,
        "split_method": "test_size=0.30 then 0.50; stratify=spam; old source first",
        "packages": {name: version(name) for name in ["pandas", "scikit-learn", "matplotlib"]},
        "audit": audit, "splits": split_rows,
        "split_sha256": {
            name: hashlib.sha256((root / "datasets" / f"{name}.csv").read_bytes()).hexdigest()
            for name in splits
        },
    }
    (output / "data_audit.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    statistics = length_statistics(train)
    statistics.to_csv(output / "length_statistics.csv")
    frequencies = token_frequencies(train)
    frequencies.to_csv(output / "token_frequencies.csv", index=False)
    features = text_features(train)
    medians = features.groupby("spam")[["characters", "words"]].median()
    source_table = pd.crosstab(train["source"], train["spam"]).reindex(columns=[0, 1], fill_value=0).reset_index()
    source_table.columns = ["Nguồn giữ lại", "Không spam", "Spam"]
    source_table["Spam (%)"] = (100 * source_table["Spam"] / (source_table["Không spam"] + source_table["Spam"])).round(2)
    signal_table = (features.groupby("spam")[["HTML", "Subject:", "!", "$"]].mean() * 100).round(2).reset_index()
    signal_table["spam"] = signal_table["spam"].map(LABELS)
    text = "# EDA và bàn giao dữ liệu — TV1\n\n"
    text += "Báo cáo sinh từ hai CSV hiện có; EDA chi tiết chỉ sử dụng train. Đây chưa phải kết quả mô hình.\n\n"
    text += "## 1. Kiểm tra đầu vào và split\n\n"
    text += markdown_table(pd.DataFrame(audit["sources"])) + "\n\n"
    text += (f"Tổng {audit['input_rows']:,} dòng; loại {audit['invalid_rows']:,} dòng không hợp lệ, "
             f"{audit['conflict_rows_removed']:,} dòng thuộc nhóm nhãn mâu thuẫn và "
             f"{audit['duplicate_rows_removed']:,} dòng trùng; còn {audit['prepared_rows']:,} nội dung. "
             f"Có {audit['cross_source_shared_contents']} khóa nội dung xuất hiện ở cả hai nguồn.\n\n")
    text += "Khóa trùng dùng chung clean_text với preprocessing: giải mã HTML entity, chuyển chữ thường, bỏ tiền tố Subject:, thẻ HTML và ký tự ngoài a-z/0-9, chuẩn hóa khoảng trắng. Chỉ dùng khóa để khử trùng trước split; giữ text gốc cho EDA và trích tín hiệu. Giữ bản đầu theo thứ tự emails.csv rồi spam_ham_dataset.csv. Cột source chỉ ghi nguồn của bản được giữ, không đại diện toàn bộ nguồn xuất hiện của nội dung trùng. Chưa thực hiện phát hiện gần trùng.\n\n"
    text += markdown_table(pd.DataFrame(split_rows)) + "\n\n"
    text += "Split phân tầng 70/15/15 với seed 42; không giao nhau theo record_id hoặc khóa nội dung. Mã dòng gồm tên nguồn và chỉ số bản ghi CSV bắt đầu từ 0.\n\n"
    text += "## 2. Biểu đồ và nhận xét trên train\n\n"
    spam_rate = train["spam"].mean()
    paragraphs = {
        "label_distribution": f"Spam chiếm {spam_rate:.2%} train. Cần báo precision/recall/F1, không chỉ accuracy; chưa resampling hoặc ép tỷ lệ 50/50.",
        "length_distribution": "Histogram dùng log(1 + độ dài) để nhìn cả email ngắn và dài; mật độ chuẩn hóa riêng từng nhãn, cùng bins. Đây là biến đổi hiển thị, không phải preprocessing mô hình. " + "; ".join(f"{LABELS[label]}: median {medians.loc[label, 'characters']:.0f} ký tự, {medians.loc[label, 'words']:.0f} từ" for label in medians.index) + ".",
        "top_tokens": "Tách token bằng [a-z]+ trên chữ thường rồi lọc ENGLISH_STOP_WORDS của scikit-learn; tần suất tính trên 1.000 token còn lại trong từng nhãn. Không tải NLTK, chưa xóa riêng tên người/nguồn. " + "; ".join(f"Top 3 {LABELS[label]}: " + ", ".join(frequencies.loc[frequencies['spam'].eq(label), 'token'].head(3)) for label in LABELS) + ". Đây là liên hệ trong train, không chứng minh từ đó quyết định nhãn.",
        "source_distribution": "Đối chiếu số lượng và tỷ lệ nhãn theo nguồn để phát hiện lệch nguồn. Nhãn có thể liên hệ với cách thu thập; hai nguồn không bảo đảm hai miền dữ liệu độc lập.",
        "text_signals": "Tính tỷ lệ email chứa HTML, tiền tố Subject:, ! và $ trên văn bản gốc của train. Đây là tín hiệu để đề xuất thử nghiệm, chưa chứng minh cải thiện mô hình.",
    }
    for name, paragraph in paragraphs.items():
        text += f"![{name}](../../reports/eda/figures/{name}.png)\n\n{paragraph}\n\n"
    text += markdown_table(source_table) + "\n\n"
    text += "Tỷ lệ dấu hiệu theo nhãn (% email train):\n\n" + markdown_table(signal_table) + "\n\n"
    text += "Đối chiếu bảng dấu hiệu trước khi chọn đặc trưng: dấu hiệu có cùng tỷ lệ ở hai lớp chưa cho thấy khả năng phân biệt trong train. Token một ký tự như s/t có thể sinh ra do tách dấu nháy; đây là giới hạn cách đếm từ, cần cân nhắc khi thiết kế tokenizer cho model thay vì coi mọi token phổ biến là từ có nghĩa.\n\n"
    text += "Thống kê độ dài đầy đủ: [CSV](../../reports/eda/length_statistics.csv); top từ: [CSV](../../reports/eda/token_frequencies.csv).\n\n"
    text += "## 3. Đánh giá bốn tiêu chí\n\n"
    text += (f"- **Size:** {len(train):,} email train sau kiểm tra; chưa kết luận đủ cho mọi tình huống thực tế.\n"
             f"- **Quality:** đã kiểm tra schema, nhãn, text thiếu/rỗng, trùng và nhãn mâu thuẫn; xem bảng audit. Chưa kiểm chứng thủ công toàn bộ nhãn.\n"
             "- **Diversity:** hai nguồn thu thập, có nội dung chồng lặp; từ phổ biến cho thấy cần xem xét tín hiệu tên riêng/nguồn. Chưa chứng minh đại diện email ngoài thực tế hoặc đa ngôn ngữ.\n"
             "- **Relevance:** nội dung email tiếng Anh có nhãn spam/ham, phù hợp bài phân loại văn bản; chưa xác minh lại giấy phép hoặc nguồn xuất xứ cuối của từng email.\n\n")
    text += "## 4. Kết luận và bàn giao TV4\n\n"
    text += "- Đề xuất preprocessing: xem xét tiền tố Subject:, HTML, chuẩn hóa chữ thường/khoảng trắng và stop words; quyết định từ train, dùng cùng quy trình cho ba tập và email mới. Cách đếm từ ở EDA không tự động trở thành cách xử lý mô hình.\n"
    text += "- Đặc trưng đề xuất: TF-IDF unigram làm mốc; thử bigram, độ dài và dấu hiệu !/$/HTML theo kế hoạch phát triển. Giữ tín hiệu trước khi xóa dấu câu; chưa khẳng định các đề xuất giúp tăng điểm.\n"
    text += "- Không tự động xóa enron, tên riêng hoặc subject chỉ vì chúng phổ biến; kiểm tra nguy cơ lệch nguồn và đánh giá lựa chọn bằng validation.\n"
    text += "- Chỉ fit preprocessing học từ dữ liệu và TF-IDF trên train. Không resampling validation/test; nếu cần cân bằng train phải ghi rõ và xử lý trong fold train khi cross-validation.\n"
    text += "- TV4 nhận ba tập cố định [train](../../datasets/train.csv), [validation](../../datasets/validation.csv), [test](../../datasets/test.csv). Chưa preprocessing mô hình hoặc trích xuất TF-IDF trong báo cáo này.\n\n"
    text += "## 5. Tái lập và giới hạn\n\n"
    text += "Chạy toàn bộ [notebook](../../notebook/classifying_spam_email.ipynb) từ kernel sạch. Notebook tự xác định thư mục gốc khi mở tại root hoặc notebook/, không tải tài nguyên qua mạng. Đầu ra được tái tạo theo thứ tự nguồn cố định và seed 42.\n\n"
    text += "Checksum, phiên bản thư viện, audit và số dòng: [data_audit.json](../../reports/eda/data_audit.json). Không so sánh checksum giữa hai lần chạy nếu đã đổi file gốc mà chưa ghi nhận phiên bản dữ liệu.\n\n"
    text += "Chưa huấn luyện mô hình, chưa EDA nội dung validation/test, chưa xác minh lại giấy phép; không kết luận độ chính xác hoặc khả năng tổng quát hóa từ EDA.\n"
    (report_directory / "EDA.md").write_text(text, encoding="utf-8")
    return manifest
