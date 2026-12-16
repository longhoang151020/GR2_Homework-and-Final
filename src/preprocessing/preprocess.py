"""
preprocess.py - Pipeline tiền xử lý dùng chung cho BiLSTM và PhoBERT.
Dữ liệu: câu phản hồi sinh viên (sentence, sentiment 0/1/2, topic 0-3).
Mọi quyết định bên dưới đều dựa trên kết quả EDA (xem ghi chú "EDA:").
"""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

# ----------------------------------------------------------------------------
# CẤU HÌNH
# ----------------------------------------------------------------------------
PAD, UNK = "<PAD>", "<UNK>"
MIN_FREQ = 2                 # EDA bước 11: val OOV chỉ tăng ~0,8 điểm %, vocab giảm gần một nửa
PHOBERT_MAX_LEN = 48         # EDA bước 15: P99 subword (kể cả <s>, </s>) ~ 48
BILSTM_LEN_CANDIDATES = [32, 40, 48, 64]   # chọn số nhỏ nhất phủ >= 99% train
COVERAGE_TARGET = 99.0

# EDA bước 13/14: placeholder emoticon dạng chữ bị PhoBERT tách 4-8 mảnh -> đổi về ký hiệu ngắn.
# LƯU Ý: đây là GIẢ ĐỊNH suy từ ngữ cảnh (doubledot = ":", dotdotdot = "..."), hãy chỉnh nếu cần.
EMO_MAP = {
    "colonsmile": ":)", "colonsmilesmile": ":))", "colonsmallsmile": ":)",
    "colonbigsmile": ":D", "colonhihi": ":D",
    "colonsad": ":(", "colonsadcolon": ":(",
    "coloncontemn": ":/",
    "colonlove": "<3",
    "colonsurprise": ":O", "colondoublesurprise": ":O",
    "coloncolon": ":",
    "doubledot": ":", "dotdotdot": "...",
}
# Emoticon mang cảm xúc: giữ lại trong chuỗi token của BiLSTM
KEEP_SYMBOLS = {"!", "?"} | {v for v in EMO_MAP.values() if v not in {":", "..."}}

# EDA bước 9: token ẩn danh tên giảng viên (wzjwz + số) có tần suất rất thấp -> gộp thành 1 token
NAME_RE = re.compile(r"^wzjwz\d+$")
NAME_TOKEN = "A"

_ZW_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")


# ----------------------------------------------------------------------------
# 1. LÀM SẠCH MỨC CHUỖI
# ----------------------------------------------------------------------------
def clean_text(s) -> str:
    """NFC, bỏ zero-width/ký tự điều khiển, NBSP -> space, lowercase, gộp khoảng trắng.
    EDA bước 3: chỉ có lỗi khoảng trắng thừa (5 câu); không có HTML/URL/mojibake."""
    s = "" if pd.isna(s) else str(s)
    s = unicodedata.normalize("NFC", s)
    s = _ZW_RE.sub("", s).replace("\u00a0", " ")
    s = "".join(" " if unicodedata.category(c) == "Cc" else c for c in s)
    return " ".join(s.lower().split())


def dedup_key(clean: str) -> str:
    """Khóa so khớp trùng lặp: bỏ dấu câu, giữ chữ/số (kể cả placeholder emoticon).
    EDA bước 5: cos = 1.0 phần lớn là các câu chỉ khác dấu câu."""
    return " ".join(re.sub(r"[^\w\s]", " ", clean).split())


# ----------------------------------------------------------------------------
# 2. KHỬ TRÙNG LẶP (CHỈ TRÊN TRAIN)
# ----------------------------------------------------------------------------
def dedup_train(train: pd.DataFrame, others, drop_leak: bool = True):
    """- Bỏ cả nhóm câu trùng mà nhãn mâu thuẫn (sentiment hoặc topic khác nhau).
       - Câu trùng cùng nhãn: giữ 1 bản.
       - drop_leak: bỏ khỏi train các câu trùng với val/test (val/test giữ nguyên).
       - Near-duplicate (cosine >= 0,9) KHÔNG xử lý: phần lớn là cụm ngắn hợp lệ như 'dạy dễ hiểu'."""
    df = train.copy()
    df["_key"] = df["clean"].map(dedup_key)
    stats = {"train_before": len(df)}

    g = df.groupby("_key").agg(n=("sentiment", "size"), ns=("sentiment", "nunique"), nt=("topic", "nunique"))
    conflict = set(g[(g.n > 1) & ((g.ns > 1) | (g.nt > 1))].index)
    stats["conflict_groups"] = len(conflict)
    df = df[~df["_key"].isin(conflict)]
    stats["rows_removed_conflict"] = stats["train_before"] - len(df)

    n0 = len(df)
    df = df.drop_duplicates("_key", keep="first")
    stats["rows_removed_duplicate"] = n0 - len(df)

    if drop_leak:
        leak = set()
        for o in others:
            leak |= set(o["clean"].map(dedup_key))
        n1 = len(df)
        df = df[~df["_key"].isin(leak)]
        stats["rows_removed_leak"] = n1 - len(df)
    stats["train_after"] = len(df)
    return df.drop(columns="_key").reset_index(drop=True), stats


# ----------------------------------------------------------------------------
# 3. TÁCH TỪ + CHUẨN HÓA TOKEN
# ----------------------------------------------------------------------------
def underthesea_segmenter():
    from underthesea import word_tokenize
    return lambda s: word_tokenize(s, format="text").split()


def normalize_token(tok: str):
    """Trả về list token. Underthesea có thể dính placeholder vào từ khác
    (vd 'kỳ_doubledot', 'thầy_wzjwz208') nên tách theo '_' rồi ánh xạ từng phần."""
    parts = tok.split("_")
    if not any(p in EMO_MAP or NAME_RE.match(p) for p in parts):
        return [tok]
    out, buf = [], []
    for p in parts:
        if p in EMO_MAP or NAME_RE.match(p):
            if buf:
                out.append("_".join(buf)); buf = []
            out.append(EMO_MAP.get(p, NAME_TOKEN))
        else:
            buf.append(p)
    if buf:
        out.append("_".join(buf))
    return out


def to_text_seg(clean: str, segmenter) -> str:
    toks = []
    for t in segmenter(clean):
        toks.extend(normalize_token(t))
    return " ".join(toks)


def seg_to_plain(text_seg: str) -> str:
    return text_seg.replace("_", " ")


def bilstm_tokens(text_seg: str):
    """Token cho BiLSTM: giữ từ, '!', '?', emoticon; bỏ dấu câu thuần (',', '.', '\"', ':'...)."""
    return [t for t in text_seg.split() if re.search(r"\w", t) or t in KEEP_SYMBOLS]


# ----------------------------------------------------------------------------
# 4. TỪ VỰNG & MÃ HÓA CHO BiLSTM
# ----------------------------------------------------------------------------
def build_vocab(token_lists, min_freq: int = MIN_FREQ):
    cnt = Counter(t for ts in token_lists for t in ts)
    words = [w for w, c in sorted(cnt.items(), key=lambda x: (-x[1], x[0])) if c >= min_freq]
    return {w: i for i, w in enumerate([PAD, UNK] + words)}


def pick_max_len(lengths, candidates=BILSTM_LEN_CANDIDATES, target=COVERAGE_TARGET):
    lengths = np.asarray(lengths)
    for L in candidates:
        if (lengths <= L).mean() * 100 >= target:
            return L
    return candidates[-1]


def encode_bilstm(tokens, vocab, max_len):
    ids = [vocab.get(t, vocab[UNK]) for t in tokens[:max_len]]
    n = len(ids)
    return ids + [vocab[PAD]] * (max_len - n), n


def class_weights(y):
    classes = np.unique(y)
    w = compute_class_weight("balanced", classes=classes, y=y)
    return {int(c): float(x) for c, x in zip(classes, w)}


# ----------------------------------------------------------------------------
# 5. PIPELINE TỔNG
# ----------------------------------------------------------------------------
def run_pipeline(data_dir="data/raw", out_dir="data/processed", segmenter=None,
                 drop_leak=True, min_freq=MIN_FREQ, verbose=True):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    segmenter = segmenter or underthesea_segmenter()

    dfs = {n: pd.read_csv(data_dir / f"{n}.csv") for n in ("train", "validation", "test")}
    for d in dfs.values():
        d["clean"] = d["sentence"].map(clean_text)

    # Câu rỗng sau làm sạch (EDA: không có, vẫn kiểm tra để an toàn)
    for n, d in dfs.items():
        empty = d["clean"] == ""
        if empty.any():
            dfs[n] = d[~empty].reset_index(drop=True)

    dfs["train"], dd_stats = dedup_train(dfs["train"], [dfs["validation"], dfs["test"]], drop_leak)

    for n, d in dfs.items():
        d["text_seg"] = [to_text_seg(s, segmenter) for s in d["clean"]]
        d["sentence_clean"] = d["text_seg"].map(seg_to_plain)
        d["bilstm_tokens"] = d["text_seg"].map(bilstm_tokens)
        d["n_tokens"] = d["bilstm_tokens"].map(len)

    vocab = build_vocab(dfs["train"]["bilstm_tokens"], min_freq)
    max_len_bilstm = pick_max_len(dfs["train"]["n_tokens"])

    config = {
        "min_freq": min_freq, "vocab_size": len(vocab),
        "max_len_bilstm": max_len_bilstm, "max_len_phobert": PHOBERT_MAX_LEN,
        "class_weight_sentiment": class_weights(dfs["train"]["sentiment"]),
        "class_weight_topic": class_weights(dfs["train"]["topic"]),
        "dedup": dd_stats, "segmenter": "underthesea.word_tokenize",
        "n_rows": {n: len(d) for n, d in dfs.items()},
    }

    # Lưu file
    for n, d in dfs.items():
        d[["sentence_clean", "text_seg", "sentiment", "topic"]].to_csv(out_dir / f"{n}.csv", index=False)
        X, L = zip(*[encode_bilstm(ts, vocab, max_len_bilstm) for ts in d["bilstm_tokens"]])
        np.savez_compressed(out_dir / f"{n}_bilstm.npz", X=np.array(X, dtype=np.int32),
                            lengths=np.array(L, dtype=np.int32),
                            sentiment=d["sentiment"].values, topic=d["topic"].values)
    (out_dir / "vocab_bilstm.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (out_dir / "preprocess_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print("Dedup train:", dd_stats)
        print("Số dòng:", config["n_rows"])
        print(f"Vocab BiLSTM: {len(vocab):,} (min_freq={min_freq}) | max_len BiLSTM = {max_len_bilstm} | max_len PhoBERT = {PHOBERT_MAX_LEN}")
        print("Class weight sentiment:", config["class_weight_sentiment"])
    return dfs, vocab, config
    # ----------------------------------------------------------------------------
# 6. XUẤT ĐẦU VÀO CHO PHOBERT
# ----------------------------------------------------------------------------
def export_phobert(dfs, out_dir, tokenizer, max_len: int = PHOBERT_MAX_LEN):
    """Mã hóa cột text_seg bằng tokenizer PhoBERT, cắt/đệm về max_len, lưu {split}_phobert.npz.
    Khi cắt ngắn vẫn giữ </s> ở cuối. Trả về báo cáo độ phủ / UNK từng tập."""
    out_dir = Path(out_dir)
    report = {}
    for n, d in dfs.items():
        full = tokenizer(d["text_seg"].tolist(), add_special_tokens=True)["input_ids"]
        lens = np.array([len(x) for x in full])
        ids, mask = [], []
        for x in full:
            if len(x) > max_len:
                x = x[: max_len - 1] + [tokenizer.sep_token_id]
            pad = max_len - len(x)
            mask.append([1] * len(x) + [0] * pad)
            ids.append(x + [tokenizer.pad_token_id] * pad)
        np.savez_compressed(out_dir / f"{n}_phobert.npz",
                            input_ids=np.array(ids, dtype=np.int32),
                            attention_mask=np.array(mask, dtype=np.int8),
                            sentiment=d["sentiment"].values, topic=d["topic"].values)
        report[n] = {
            "n": len(d),
            "coverage_%": round(float((lens <= max_len).mean() * 100), 2),
            "truncated_sentences": int((lens > max_len).sum()),
            "unk_sentence_%": round(float(np.mean([tokenizer.unk_token_id in x for x in full]) * 100), 2),
            "mean_len": round(float(lens.mean()), 2),
        }
    return report

# ----------------------------------------------------------------------------
# 7. KIỂM ĐỊNH ĐẦU RA
# ----------------------------------------------------------------------------
def validate_outputs(dfs, vocab, config, out_dir):
    """Dừng ngay (AssertionError) nếu đầu ra không hợp lệ; in từng mục đã qua."""
    out_dir = Path(out_dir)
    ok = lambda msg: print("  [OK]", msg)

    for n, d in dfs.items():
        assert d[["sentence_clean", "text_seg", "sentiment", "topic"]].notna().all().all(), f"{n}: có NaN"
        assert (d["sentence_clean"].str.strip() != "").all(), f"{n}: có câu rỗng"
        assert d["sentiment"].isin([0, 1, 2]).all(), f"{n}: sentiment ngoài {{0,1,2}}"
        assert d["topic"].isin([0, 1, 2, 3]).all(), f"{n}: topic ngoài {{0..3}}"
    ok("không NaN, không câu rỗng, nhãn hợp lệ ở cả 3 tập")

    keys = {n: d["clean"].map(dedup_key) for n, d in dfs.items()}
    assert not keys["train"].duplicated().any(), "train còn câu trùng"
    assert not (set(keys["train"]) & set(keys["validation"])), "train trùng validation"
    assert not (set(keys["train"]) & set(keys["test"])), "train trùng test"
    ok("train không trùng nội bộ, không trùng val/test")

    assert not any(NAME_RE.search(t) for d in dfs.values() for t in d["text_seg"].str.split().explode().dropna())
    assert not any(t in EMO_MAP for d in dfs.values() for t in d["text_seg"].str.split().explode().dropna())
    ok("không còn token wzjwz*, colon*, doubledot, dotdotdot")

    L, V = config["max_len_bilstm"], len(vocab)
    for n, d in dfs.items():
        z = np.load(out_dir / f"{n}_bilstm.npz")
        assert z["X"].shape == (len(d), L), f"{n}_bilstm: sai shape"
        assert z["X"].min() >= 0 and z["X"].max() < V, f"{n}_bilstm: id ngoài vocab"
        assert z["lengths"].max() <= L and (z["lengths"] >= 0).all()
        assert (z["sentiment"] == d["sentiment"].values).all()
    ok(f"file *_bilstm.npz khớp (max_len={L}, vocab={V})")

    for n, d in dfs.items():
        csv = pd.read_csv(out_dir / f"{n}.csv")
        assert len(csv) == len(d), f"{n}.csv: lệch số dòng"
    ok("file *.csv khớp số dòng")

    p = out_dir / "train_phobert.npz"
    if p.exists():
        M = config["max_len_phobert"]
        for n, d in dfs.items():
            z = np.load(out_dir / f"{n}_phobert.npz")
            assert z["input_ids"].shape == (len(d), M) and z["attention_mask"].shape == (len(d), M)
            assert (z["attention_mask"].sum(1) >= 3).all(), f"{n}_phobert: có câu quá ngắn bất thường"
        ok(f"file *_phobert.npz khớp (max_len={M})")
    else:
        print("  [--] chưa có *_phobert.npz (chạy export_phobert để tạo)")
    print("TẤT CẢ KIỂM TRA ĐÃ QUA")