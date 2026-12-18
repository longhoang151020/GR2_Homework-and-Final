import json
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

from core.model_io import checkpoint_signature, has_checkpoint, predict_segs
from core.theme import APP_DIR, LABELS, ROOT, canon_label

RESULTS = ROOT / "results"
DATA = ROOT / "data" / "processed"
CACHE = APP_DIR / ".cache"
SPLITS = {"Train": "train.csv", "Dev": "validation.csv", "Test": "test.csv"}
ID2LABEL = dict(enumerate(LABELS))


def rel(p):
    return str(p.relative_to(ROOT)).replace("\\", "/")


# Đọc metrics
@st.cache_data(show_spinner=False)
def load_metrics(model):
    p = RESULTS / f"metrics_{model.lower()}.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    rep = m.get("test_report", {})
    if not all(any(canon_label(k) == lab for k in rep) for lab in LABELS):
        return None
    m["test_report"] = {canon_label(k) if canon_label(k) in LABELS else k: v for k, v in rep.items()}
    m["_path"] = rel(p)
    return m


def metrics_path(model):
    return rel(RESULTS / f"metrics_{model.lower()}.json")


# Đọc lịch sử train
@st.cache_data(show_spinner=False)
def load_history(model):
    p = RESULTS / "tables" / f"{model.lower()}_history.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


# Đọc cấu hình
@st.cache_data(show_spinner=False)
def load_json(relpath):
    p = ROOT / relpath
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# Đọc dữ liệu
@st.cache_data(show_spinner=False)
def load_split(name):
    p = DATA / SPLITS[name]
    if not p.exists():
        return None
    df = pd.read_csv(p, keep_default_na=False)
    df["label_name"] = df["label"].astype(int).map(ID2LABEL)
    df["n_tokens"] = df["seg"].astype(str).str.split().str.len()
    return df


@st.cache_data(show_spinner=False)
def split_summary():
    rows = []
    for name in SPLITS:
        df = load_split(name)
        if df is None:
            continue
        counts = df["label_name"].value_counts()
        rows.append({"split": name, "n": len(df), **{lab: int(counts.get(lab, 0)) for lab in LABELS}})
    return pd.DataFrame(rows)


PUNCT = set(".,!?;:()[]\"'-…/%")


@st.cache_data(show_spinner=False)
def top_ngrams(split, n, k):
    df = load_split(split)
    out = {}
    for lab in LABELS:
        c = Counter()
        for s in df.loc[df["label_name"] == lab, "seg"].astype(str):
            toks = [t for t in s.split() if t not in PUNCT]
            c.update(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))
        out[lab] = c.most_common(k)
    return out


# Dự đoán lại tập test
def _test_pred_file(model):
    return CACHE / f"test_pred_{model.lower()}.parquet"


@st.cache_data(show_spinner=False)
def _read_test_pred(path, mtime, signature):
    cached = pd.read_parquet(path)
    if cached.empty or cached["signature"].iloc[0] != signature:
        return None
    return cached.drop(columns=["signature"])


def _compute_test_pred(model, signature):
    f = _test_pred_file(model)
    df = load_split("Test")
    probs = []
    segs = df["seg"].astype(str).tolist()
    bar = st.progress(0.0, text=f"Đang chạy {model} trên tập test…")
    step = 256
    for i in range(0, len(segs), step):
        probs += predict_segs(model, segs[i:i + step])
        bar.progress(min(1.0, (i + step) / len(segs)), text=f"Đang chạy {model} trên tập test… {min(i + step, len(segs))}/{len(segs)} câu")
    bar.empty()
    out = pd.DataFrame({lab: [p[lab] for p in probs] for lab in LABELS})
    out["pred"] = out[LABELS].idxmax(axis=1)
    out["true"] = df["label_name"].values
    out["sentence"] = df["sentence"].values
    CACHE.mkdir(exist_ok=True)
    out.assign(signature=signature).to_parquet(f, index=False)
    return out


def cached_test_predictions(model):
    if not has_checkpoint(model):
        return None
    f = _test_pred_file(model)
    if not f.exists():
        return None
    try:
        return _read_test_pred(str(f), f.stat().st_mtime, checkpoint_signature(model))
    except Exception:
        return None


def get_test_predictions(model):
    if not has_checkpoint(model) or load_split("Test") is None:
        return None
    hit = cached_test_predictions(model)
    if hit is not None:
        return hit
    return _compute_test_pred(model, checkpoint_signature(model))


def confusion(pred_df):
    m = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    idx = {l: i for i, l in enumerate(LABELS)}
    for t, p in zip(pred_df["true"], pred_df["pred"]):
        m[idx[t], idx[p]] += 1
    return m


def accuracy(pred_df):
    return float((pred_df["true"] == pred_df["pred"]).mean())


def macro_f1(pred_df):
    f1s = []
    for lab in LABELS:
        tp = int(((pred_df["pred"] == lab) & (pred_df["true"] == lab)).sum())
        fp = int(((pred_df["pred"] == lab) & (pred_df["true"] != lab)).sum())
        fn = int(((pred_df["pred"] != lab) & (pred_df["true"] == lab)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))
