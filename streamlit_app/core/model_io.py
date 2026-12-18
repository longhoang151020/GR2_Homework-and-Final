# Tiền xử lý và load mô hình (chép từ app/app.py)
import json
import re
import time
import unicodedata

import streamlit as st
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from core.theme import ROOT, canon_label

MODELS = ROOT / "models"
MAX_LEN = 64

# Tiền xử lý (app/app.py)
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


def segment(s):
    from underthesea import word_tokenize
    return word_tokenize(s, format="text")


# Mô hình BiLSTM (app/app.py)
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden, layers, dropout, num_classes, pad_idx=0, **_):
        super().__init__()
        self.pad_idx = pad_idx
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 4, num_classes)

    def forward(self, x, lengths):
        e = self.drop(self.emb(x))
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != self.pad_idx).unsqueeze(-1)
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = out.masked_fill(~mask, -1e4).max(1).values
        return self.fc(self.drop(torch.cat([mean, mx], dim=1)))


@st.cache_resource(show_spinner=False)
def load_bilstm():
    d = MODELS / "bilstm"
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    model = BiLSTMClassifier(len(vocab), **{k: v for k, v in cfg.items() if k != "vocab_size"})
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    model.eval()
    unk = vocab["<unk>"]
    labels = [str(x).capitalize() for x in cfg.get("labels", ["tiêu cực", "tích cực"])]

    def predict(segs):
        ids = [([vocab.get(t, unk) for t in s.split()][:MAX_LEN] or [unk]) for s in segs]
        lengths = torch.tensor([len(i) for i in ids])
        x = torch.full((len(ids), int(lengths.max())), cfg["pad_idx"], dtype=torch.long)
        for i, s in enumerate(ids):
            x[i, :len(s)] = torch.tensor(s)
        with torch.no_grad():
            return torch.softmax(model(x, lengths), -1).tolist()
    return predict, labels


# Mô hình PhoBERT (app/app.py)
@st.cache_resource(show_spinner=False)
def load_phobert():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    d = MODELS / "phobert"
    tok = AutoTokenizer.from_pretrained(d, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(d)
    model.eval()
    labels = [str(model.config.id2label[i]).capitalize() for i in range(model.config.num_labels)]
    tc = d / "train_config.json"
    max_len = json.loads(tc.read_text(encoding="utf-8")).get("max_len", MAX_LEN) if tc.exists() else MAX_LEN

    def predict(segs):
        probs = []
        for i in range(0, len(segs), 32):
            enc = tok(segs[i:i + 32], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            with torch.no_grad():
                probs += torch.softmax(model(**enc).logits, -1).tolist()
        return probs
    return predict, labels


# Kiểm tra checkpoint
CHECKPOINTS = {
    "BiLSTM": {"dir": MODELS / "bilstm", "need": [["model.pt"], ["config.json"], ["vocab.json"]], "loader": load_bilstm},
    "PhoBERT": {"dir": MODELS / "phobert",
                "need": [["config.json"], ["model.safetensors", "pytorch_model.bin"], ["vocab.txt"], ["bpe.codes"]],
                "loader": load_phobert},
}
MODEL_NAMES = list(CHECKPOINTS)


def has_checkpoint(name):
    c = CHECKPOINTS[name]
    return all(any((c["dir"] / f).exists() for f in alts) for alts in c["need"])


def available_models():
    return [m for m in MODEL_NAMES if has_checkpoint(m)]


def checkpoint_path(name):
    return str(CHECKPOINTS[name]["dir"].relative_to(ROOT)).replace("\\", "/") + "/"


def checkpoint_signature(name):
    c = CHECKPOINTS[name]
    parts = []
    for alts in c["need"]:
        for f in alts:
            p = c["dir"] / f
            if p.exists():
                s = p.stat()
                parts.append(f"{f}:{s.st_size}:{int(s.st_mtime)}")
    return "|".join(parts)


def get_model(name):
    predict, labels = CHECKPOINTS[name]["loader"]()
    return predict, [canon_label(l) for l in labels]


# Dự đoán
def preprocess(sentences):
    return [segment(clean_text(s)) for s in sentences]


def predict_segs(name, segs):
    predict, labels = get_model(name)
    probs = predict(segs)
    return [dict(zip(labels, p)) for p in probs]


@st.cache_resource(show_spinner=False)
def warm_segmenter():
    segment("khởi động")
    return True


def predict_one(name, sentence):
    get_model(name)
    warm_segmenter()
    t0 = time.perf_counter()
    seg = preprocess([sentence])[0]
    probs = predict_segs(name, [seg])[0]
    ms = (time.perf_counter() - t0) * 1000
    return seg, probs, ms
