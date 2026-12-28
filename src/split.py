from sklearn.model_selection import train_test_split

from src.data import content_keys


def split_data(data):
    if data["record_id"].duplicated().any() or content_keys(data["text"]).duplicated().any():
        raise ValueError("Resolve duplicate records/content before splitting")
    train, remaining = train_test_split(
        data, test_size=0.30, random_state=42, stratify=data["spam"]
    )
    validation, test = train_test_split(
        remaining, test_size=0.50, random_state=42, stratify=remaining["spam"]
    )
    return {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
