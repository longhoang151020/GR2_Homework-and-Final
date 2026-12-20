import json
import re
import unicodedata
from collections import Counter

TONE_MAP = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
TONE_RE = re.compile(r"(?<!q)(" + "|".join(TONE_MAP) + r")(?=\W|$)")


def clean_text(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = re.sub(r"<[^>]+>|https?://\S+|www\.\S+", " ", s)
    s = TONE_RE.sub(lambda m: TONE_MAP[m.group(1)], s)
    s = re.sub(r"wzjwz\d+", "wzjwz", s)
    s = re.sub(r"([!?.,])\1+", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def dup_key(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def segment(s):
    from underthesea import word_tokenize
    return word_tokenize(s, format="text")


def drop_conflicts_and_duplicates(train, key_col="key", label_col="sentiment"):
    n_label = train.groupby(key_col)[label_col].nunique().gt(1)
    conflict = set(n_label[n_label].index)
    train = train[~train[key_col].isin(conflict)]
    train = train.drop_duplicates([key_col, label_col]).reset_index(drop=True)
    return train


def drop_leakage(train, validation, test, key_col="key"):
    eval_keys = set(validation[key_col]) | set(test[key_col])
    return train[~train[key_col].isin(eval_keys)].reset_index(drop=True)


def build_vocab(texts, min_freq=2):
    counter = Counter(t for s in texts for t in s.split())
    itos = ["<pad>", "<unk>"] + sorted([w for w, c in counter.items() if c >= min_freq], key=lambda w: (-counter[w], w))
    return {w: i for i, w in enumerate(itos)}


def save_vocab(vocab, path):
    path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
