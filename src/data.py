from pathlib import Path
import html
import re
import pandas as pd


def load_dataset(path=None):
    if path is None:
        path = Path(__file__).resolve().parent.parent / "datasets" / "emails.csv"
    data = pd.read_csv(path)
    missing = {"text", "spam"} - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    return data


def remove_duplicates(data):
    return data.drop_duplicates()


def content_keys(text):
    text = text.str.lower()
    text = re.sub(r"^\\s*subject\\s*:", " ", text)          
    text = re.sub(r"</?[a-z][^<>]*>", " ", text)          
    text = re.sub(r"[^a-z0-9]+", " ", text)                
    text = html.unescape(text)                              
    return " ".join(text.str.split())                     

def prepare_email_data(old, new):
    sources = []
    frames = []
    for name, frame, label_column in [
        ("emails.csv", old, "spam"),
        ("spam_ham_dataset.csv", new, "label_num"),
    ]:
        required = {"text", label_column}
        if name == "spam_ham_dataset.csv":
            required.add("label")
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
        data = frame[["text", label_column]].rename(columns={label_column: "spam"}).copy()
        data["spam"] = pd.to_numeric(data["spam"], errors="coerce")
        valid_text = data["text"].map(lambda value: isinstance(value, str) and bool(value.strip()))
        valid_label = data["spam"].isin([0, 1])
        label_match = pd.Series(True, index=data.index)
        if name == "spam_ham_dataset.csv":
            words = frame["label"].astype("string").str.strip().str.lower()
            label_match = words.map({"ham": 0, "spam": 1}).eq(data["spam"]).fillna(False)
        valid = valid_text & valid_label & label_match
        data["source"] = name
        data["record_id"] = [f"{name}:{i}" for i in range(len(data))]
        data = data.loc[valid].copy()
        data["spam"] = data["spam"].astype(int)
        data["dedup_key"] = content_keys(data["text"])
        source_conflicts = data.groupby("dedup_key")["spam"].nunique().gt(1)
        sources.append({
            "source": name,
            "raw_rows": len(frame),
            "valid_rows": len(data),
            "invalid_text": int((~valid_text).sum()),
            "invalid_label": int((~valid_label).sum()),
            "label_mismatch": int((~label_match).sum()),
            "ham": int(data["spam"].eq(0).sum()),
            "spam": int(data["spam"].eq(1).sum()),
            "unique_contents": int(data["dedup_key"].nunique()),
            "duplicate_rows": int(data["dedup_key"].duplicated().sum()),
            "conflicting_groups": int(source_conflicts.sum()),
        })
        frames.append(data)
    combined = pd.concat(frames, ignore_index=True)
    groups = combined.groupby("dedup_key")
    conflicts = groups["spam"].nunique().gt(1)
    conflict_keys = conflicts[conflicts].index
    conflict_mask = combined["dedup_key"].isin(conflict_keys)
    nonconflicting = combined.loc[~conflict_mask]
    prepared = nonconflicting.drop_duplicates("dedup_key", keep="first")
    audit = {
        "sources": sources,
        "input_rows": len(old) + len(new),
        "invalid_rows": len(old) + len(new) - len(combined),
        "cross_source_shared_contents": int(groups["source"].nunique().gt(1).sum()),
        "conflicting_groups": int(conflicts.sum()),
        "conflict_rows_removed": int(conflict_mask.sum()),
        "duplicate_rows_removed": len(nonconflicting) - len(prepared),
        "prepared_rows": len(prepared),
    }
    if prepared.empty:
        raise ValueError("No valid email remains after input checks")
    return prepared.drop(columns="dedup_key").reset_index(drop=True), audit
