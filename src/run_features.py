"""Chạy từ thư mục gốc repo: python -m src.run_features"""
import pandas as pd

from src.features import build_features
from src.preprocessing import SPLIT_NAMES, cross_duplicates, preprocess


def main():
    splits = {}
    for name in SPLIT_NAMES:
        raw = pd.read_csv(f"datasets/{name}.csv")
        splits[name] = preprocess(raw)
        print(name, "trước:", len(raw), "sau:", len(splits[name]))

    duplicates = cross_duplicates(splits)
    print("Trùng chéo:", duplicates)
    if any(duplicates.values()):
        raise SystemExit("Dừng: còn trùng chéo, cần nhóm thống nhất và TV1 chia lại.")

    vectorizer, matrices = build_features(splits)
    for name, matrix in matrices.items():
        print(name, matrix.shape)


if __name__ == "__main__":
    main()
