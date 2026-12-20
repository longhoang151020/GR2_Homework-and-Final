import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing_utils import clean_text, dup_key, segment, drop_conflicts_and_duplicates, drop_leakage, build_vocab, save_vocab

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "ablation"
SPLITS = ["train", "validation", "test"]


def read_raw():
    return {k: pd.read_csv(RAW / f"{k}.csv", keep_default_na=False, dtype={"sentence": str}) for k in SPLITS}


def build(name, normalize=True, dedup=True):
    data = read_raw()
    for k, df in data.items():
        df["clean"] = df["sentence"].map(clean_text) if normalize else df["sentence"].map(lambda s: str(s).strip())
        df["key"] = df["clean"].map(dup_key)
        data[k] = df[df["clean"].str.len() > 0].reset_index(drop=True)
    if dedup:
        data["train"] = drop_conflicts_and_duplicates(data["train"])
        data["train"] = drop_leakage(data["train"], data["validation"], data["test"])
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    for k, df in data.items():
        df["label"] = df["sentiment"].astype(int)
        df["seg"] = df["clean"].map(segment)
        df[["sentence", "clean", "seg", "sentiment", "topic", "label"]].to_csv(out / f"{k}.csv", index=False, encoding="utf-8")
    vocab = build_vocab(data["train"]["seg"])
    save_vocab(vocab, out / "vocab.json")
    print(f"{name}: train {len(data['train'])} | val {len(data['validation'])} | test {len(data['test'])} | vocab {len(vocab)}")


if __name__ == "__main__":
    build("full")
    build("nonorm", normalize=False)
    build("nodedup", dedup=False)
