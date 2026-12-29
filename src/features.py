"""TF-IDF: chỉ fit trên train (TV4)."""
from sklearn.feature_extraction.text import TfidfVectorizer


def build_features(splits):
    """Trả về (vectorizer, {tên tập: ma trận thưa})."""
    vectorizer = TfidfVectorizer(stop_words="english")
    matrices = {"train": vectorizer.fit_transform(splits["train"]["clean_text"])}
    for name in ("validation", "test"):
        matrices[name] = vectorizer.transform(splits[name]["clean_text"])
    return vectorizer, matrices
