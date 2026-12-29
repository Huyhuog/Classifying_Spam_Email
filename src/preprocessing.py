"""Làm sạch email, dùng chung cho train, validation, test và email mới (TV4)."""
import html
import re

SPLIT_NAMES = ("train", "validation", "test")


def clean_text(text):
    """Trả về chuỗi đã làm sạch. Hàm không học gì từ dữ liệu."""
    if not isinstance(text, str):
        raise TypeError("text phải là chuỗi")
    text = html.unescape(text).lower()
    text = re.sub(r"^\s*subject\s*:", " ", text)          # bỏ tiền tố Subject:
    text = re.sub(r"</?[a-z][^<>]*>", " ", text)          # bỏ thẻ HTML
    text = re.sub(r"[^a-z0-9]+", " ", text)               # bỏ dấu câu, giữ chữ và số
    return " ".join(text.split())


def clean_new_email(text):
    """Dùng cho email mới: báo lỗi nếu sai kiểu hoặc rỗng sau làm sạch."""
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("email rỗng sau khi làm sạch")
    return cleaned


def preprocess(data):
    """Thêm cột clean_text và loại dòng rỗng sau khi làm sạch."""
    result = data.copy()
    result["clean_text"] = result["text"].map(clean_text)
    return result[result["clean_text"] != ""].reset_index(drop=True)


def cross_duplicates(splits):
    """Đếm nội dung trùng giữa từng cặp tập sau khi làm sạch."""
    keys = {name: set(splits[name]["clean_text"]) for name in SPLIT_NAMES}
    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    return {f"{a}-{b}": len(keys[a] & keys[b]) for a, b in pairs}
