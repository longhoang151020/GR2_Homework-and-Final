import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_DIR = ROOT / "models" / "phobert"
PROCESSED = ROOT / "data" / "processed"
NONORM = ROOT / "data" / "ablation" / "nonorm"
OUT = ROOT / "results" / "ablation"
OUT.mkdir(parents=True, exist_ok=True)
LABEL_NAMES = ["tiêu cực", "trung tính", "tích cực"]

torch.set_num_threads(os.cpu_count())
DEVICE = torch.device("cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=False)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE).eval()

read = lambda p: pd.read_csv(p, keep_default_na=False)
val = read(PROCESSED / "validation.csv")
test = read(PROCESSED / "test.csv")
if not (NONORM / "test.csv").exists():
    sys.exit("Chưa có data/ablation/nonorm, chạy python scripts/prepare_ablation_data.py trước")
test_nonorm = read(NONORM / "test.csv")
assert (test_nonorm["label"].values == test["label"].values).all()


def predict(texts, max_len, batch_size=64):
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
            preds += model(**enc).logits.argmax(-1).tolist()
    return preds


def token_stats(texts):
    lens = np.array([len(tokenizer(t)["input_ids"]) for t in texts])
    unk_id = tokenizer.unk_token_id
    ids = [i for t in texts for i in tokenizer(t, add_special_tokens=False)["input_ids"]]
    return dict(mean_tokens=float(lens.mean()), over_48=int((lens > 48).sum()), over_48_pct=float((lens > 48).mean()),
                p99_tokens=float(np.percentile(lens, 99)), unk_rate=float(np.mean([i == unk_id for i in ids])))


def evaluate(name, texts, gold, max_len):
    t0 = time.time()
    pred = predict(texts, max_len)
    rep = classification_report(gold, pred, target_names=LABEL_NAMES, output_dict=True, zero_division=0)
    r = dict(name=name, max_len=max_len, acc=accuracy_score(gold, pred), macro_f1=f1_score(gold, pred, average="macro"),
             f1_neg=rep["tiêu cực"]["f1-score"], f1_neu=rep["trung tính"]["f1-score"], f1_pos=rep["tích cực"]["f1-score"],
             neu_correct=int(sum(p == g == 1 for p, g in zip(pred, gold))), n_correct=int(sum(p == g for p, g in zip(pred, gold))),
             seconds=round(time.time() - t0))
    print(f"{name:<22} acc {r['acc']:.4f} | macro-F1 {r['macro_f1']:.4f} | F1 trung tính {r['f1_neu']:.4f} | {r['seconds']}s", flush=True)
    return r, pred


gold = test["label"].tolist()
val_result, _ = evaluate("validation (seg, 48)", val["seg"].tolist(), val["label"].tolist(), 48)

results, preds = [], {}
for name, texts, max_len in [
    ("seg_48", test["seg"].tolist(), 48),
    ("clean_48", test["clean"].tolist(), 48),
    ("nonorm_seg_48", test_nonorm["seg"].tolist(), 48),
    ("seg_32", test["seg"].tolist(), 32),
    ("seg_128", test["seg"].tolist(), 128),
]:
    r, preds[name] = evaluate(name, texts, gold, max_len)
    results.append(r)

base = results[0]["macro_f1"]
for r in results:
    r["delta_macro_f1"] = r["macro_f1"] - base
    r["changed_vs_base"] = int(sum(a != b for a, b in zip(preds[r["name"]], preds["seg_48"])))

stats = {"seg": token_stats(test["seg"].tolist()), "clean": token_stats(test["clean"].tolist()),
         "nonorm_changed_sentences": int((test_nonorm["seg"] != test["seg"]).sum())}

pd.DataFrame(results).to_csv(OUT / "phobert_inference_ablation.csv", index=False, encoding="utf-8-sig")
(OUT / "phobert_inference_ablation.json").write_text(json.dumps(
    {"validation": val_result, "test": results, "token_stats": stats}, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(stats, ensure_ascii=False, indent=2))
