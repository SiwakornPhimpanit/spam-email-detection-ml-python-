import pandas as pd
from sklearn.model_selection import train_test_split
from config import SEED
from src.preprocessing import clean


def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    df.columns = df.columns.str.strip().str.lower()
    if not {"text", "label"} <= set(df.columns):
        raise ValueError("CSV must contain text and label")
    df = df[["text", "label"]].copy()
    df["label"] = df.label.astype(str).str.lower().str.strip()
    if not df.label.isin(["spam", "ham"]).all():
        raise ValueError("Use only spam and ham labels")
    df["text"] = df.text.map(clean)
    df = df[df.text != ""]
    if (df.groupby("text").label.nunique() > 1).any():
        raise ValueError("Conflicting labels for identical cleaned messages")
    df = df.drop_duplicates("text").reset_index(drop=True)
    if df.label.nunique() != 2 or df.label.value_counts().min() < 10:
        raise ValueError("Need at least 10 distinct cleaned messages per class")
    return df


def split(df):
    # Split before downsampling so the test set retains the original proportions.
    rest, test = train_test_split(df, test_size=.2, stratify=df.label, random_state=SEED)
    train, val = train_test_split(rest, test_size=.125, stratify=rest.label, random_state=SEED)
    size = train.label.value_counts().min()
    train = train.groupby("label").sample(n=size, random_state=SEED)
    return train.sample(frac=1, random_state=SEED), val, test
