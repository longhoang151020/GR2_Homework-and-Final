import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing_utils import build_vocab

LABEL_NAMES = ["tiêu cực", "trung tính", "tích cực"]

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--data", default="full", choices=["full", "nonorm", "nodedup"])
p.add_argument("--col", default="seg", choices=["seg", "clean"])
p.add_argument("--bidir", type=int, default=1)
p.add_argument("--pool", default="meanmax", choices=["meanmax", "mean", "max", "last"])
p.add_argument("--dropout", type=float, default=0.4)
p.add_argument("--weight", default="sqrt", choices=["sqrt", "balanced", "none"])
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

CFG = dict(max_len=64, emb_dim=200, hidden=128, layers=2, dropout=args.dropout, batch_size=64,
           lr=1e-3, weight_decay=1e-5, epochs=15, patience=3, seed=args.seed, num_classes=3)
DATA = ROOT / "data" / "ablation" / args.data
OUT = ROOT / "results" / "ablation"
OUT.mkdir(parents=True, exist_ok=True)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


set_seed(CFG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train = pd.read_csv(DATA / "train.csv", keep_default_na=False)
val = pd.read_csv(DATA / "validation.csv", keep_default_na=False)
test = pd.read_csv(DATA / "test.csv", keep_default_na=False)
vocab = build_vocab(train[args.col])
PAD, UNK = vocab["<pad>"], vocab["<unk>"]

cnt = np.bincount(train["label"], minlength=CFG["num_classes"])
if args.weight == "sqrt":
    CLASS_WEIGHT = torch.tensor(np.sqrt(len(train) / (CFG["num_classes"] * cnt)), dtype=torch.float32)
elif args.weight == "balanced":
    CLASS_WEIGHT = torch.tensor(len(train) / (CFG["num_classes"] * cnt), dtype=torch.float32)
else:
    CLASS_WEIGHT = torch.ones(CFG["num_classes"])


def encode(text, max_len=CFG["max_len"]):
    ids = [vocab.get(t, UNK) for t in text.split()][:max_len]
    return ids or [UNK]


class TextDataset(Dataset):
    def __init__(self, df):
        self.x = [encode(s) for s in df[args.col]]
        self.y = df["label"].tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def collate(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    x = torch.full((len(xs), lengths.max()), PAD, dtype=torch.long)
    for i, s in enumerate(xs):
        x[i, :len(s)] = torch.tensor(s)
    return x, lengths, torch.tensor(ys)


loaders = {
    "train": DataLoader(TextDataset(train), batch_size=CFG["batch_size"], shuffle=True, collate_fn=collate),
    "val": DataLoader(TextDataset(val), batch_size=256, collate_fn=collate),
    "test": DataLoader(TextDataset(test), batch_size=256, collate_fn=collate),
}


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden, layers, dropout, num_classes, pad_idx=0,
                 bidirectional=True, pool="meanmax", **_):
        super().__init__()
        self.pad_idx, self.pool = pad_idx, pool
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        out_dim = hidden * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim * (2 if pool == "meanmax" else 1), num_classes)

    def forward(self, x, lengths):
        e = self.drop(self.emb(x))
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, _) = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != self.pad_idx).unsqueeze(-1)
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = out.masked_fill(~mask, -1e4).max(1).values
        if self.pool == "meanmax":
            z = torch.cat([mean, mx], dim=1)
        elif self.pool == "mean":
            z = mean
        elif self.pool == "max":
            z = mx
        else:
            z = torch.cat([h[-2], h[-1]], dim=1) if self.lstm.bidirectional else h[-1]
        return self.fc(self.drop(z))


model = BiLSTMClassifier(len(vocab), pad_idx=PAD, bidirectional=bool(args.bidir), pool=args.pool, **CFG).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())

criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHT.to(DEVICE))
optimizer = torch.optim.Adam(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)


def run_epoch(loader, train_mode):
    model.train(train_mode)
    total, preds, gold = 0.0, [], []
    with torch.set_grad_enabled(train_mode):
        for x, lengths, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x, lengths)
            loss = criterion(logits, y)
            if train_mode:
                optimizer.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(y)
            preds += logits.argmax(1).tolist(); gold += y.tolist()
    return total / len(gold), accuracy_score(gold, preds), f1_score(gold, preds, average="macro"), preds, gold


history, best_f1, best_epoch, bad, best_state = [], -1, 0, 0, None
t_start = time.time()
for epoch in range(1, CFG["epochs"] + 1):
    t0 = time.time()
    tr_loss, tr_acc, tr_f1, *_ = run_epoch(loaders["train"], True)
    va_loss, va_acc, va_f1, *_ = run_epoch(loaders["val"], False)
    scheduler.step(va_f1)
    history.append(dict(epoch=epoch, train_loss=tr_loss, train_f1=tr_f1, val_loss=va_loss, val_acc=va_acc, val_f1=va_f1))
    print(f"[{args.name}] epoch {epoch:02d} | train loss {tr_loss:.4f} f1 {tr_f1:.4f} | val loss {va_loss:.4f} acc {va_acc:.4f} f1 {va_f1:.4f} | {time.time() - t0:.0f}s", flush=True)
    if va_f1 > best_f1:
        best_f1, best_epoch, bad = va_f1, epoch, 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= CFG["patience"]:
            break

model.load_state_dict(best_state)
_, va_acc, va_f1, _, _ = run_epoch(loaders["val"], False)
_, te_acc, te_f1, te_pred, te_gold = run_epoch(loaders["test"], False)
report = classification_report(te_gold, te_pred, target_names=LABEL_NAMES, output_dict=True, zero_division=0)
cm = confusion_matrix(te_gold, te_pred).tolist()
test_oov = sum(t not in vocab for s in test[args.col] for t in s.split()) / sum(len(s.split()) for s in test[args.col])

result = dict(
    name=args.name, data=args.data, col=args.col, bidir=args.bidir, pool=args.pool, dropout=args.dropout,
    weight=args.weight, seed=args.seed, vocab_size=len(vocab), params=n_params, class_weight=CLASS_WEIGHT.tolist(),
    best_epoch=best_epoch, epochs_trained=len(history), val_acc=va_acc, val_macro_f1=va_f1,
    test_acc=te_acc, test_macro_f1=te_f1,
    test_f1_neg=report["tiêu cực"]["f1-score"], test_f1_neu=report["trung tính"]["f1-score"], test_f1_pos=report["tích cực"]["f1-score"],
    test_p_neu=report["trung tính"]["precision"], test_r_neu=report["trung tính"]["recall"],
    n_pred_neu=int(sum(p == 1 for p in te_pred)), test_oov=test_oov,
    confusion_matrix=cm, history=history, seconds=round(time.time() - t_start),
)
(OUT / f"{args.name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[{args.name}] DONE best epoch {best_epoch} | val F1 {va_f1:.4f} | test acc {te_acc:.4f} F1 {te_f1:.4f} | F1 neu {result['test_f1_neu']:.4f} | params {n_params} | vocab {len(vocab)}", flush=True)
