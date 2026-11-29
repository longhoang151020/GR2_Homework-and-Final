"""BTL02 - Nhận diện cảm xúc khuôn mặt trên FER2013 (môn Học sâu, ĐH Sài Gòn)

File: src/evaluation.py
Người phụ trách: Đường Minh Đức (3123580010)
Nội dung: Nạp checkpoint đã chọn và đánh giá một lần trên PrivateTest, lưu dự đoán từng ảnh.
"""
from pathlib import Path
import numpy as np
import torch
from common import LABELS, ROOT, SELECTION, now, read_json, save_json, sha256, write_csv
from src.data import preprocess, split
from src.metrics import confusion, scores
from src.models import build
from src.training import setup


# Nạp best.pt đã chọn trong selection.json, kiểm tra SHA-256 và epoch trước khi dùng.
def load_selected():
    selection = read_json(SELECTION)
    chosen = selection["winner"]
    checkpoint = ROOT / chosen["checkpoint"]
    if sha256(checkpoint) != chosen["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum differs from selection.json")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key in ("epoch", "val_macro_f1", "val_acc", "run_id"):
        if payload[key] != chosen[key]:
            raise ValueError(f"Mismatch between selection and checkpoint: {key}")
    model = build(payload["config"], initial=False)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval(), payload["config"], selection


@torch.inference_mode()
def evaluate(output=None):
    start = now()
    output = Path(output or ROOT / "results/private")
    output.mkdir(parents=True, exist_ok=True)
    model, cfg, selection = load_selected()
    if read_json(ROOT/"results/data_audit.json")["sha256"] != selection["dataset_sha256"]:
        raise ValueError("Dataset differs from the selected experiment")
    device = setup(cfg["seed"])
    model.to(device)
    images, labels, row_ids = split("PrivateTest")
    rows, loss_sum = [], 0.0
    for batch in torch.arange(len(labels)).split(cfg["batch_size"]):
        target = labels[batch].to(device)
        logits = model(preprocess(images[batch].to(device), cfg["architecture"]))
        loss_sum += torch.nn.functional.cross_entropy(logits, target, reduction="sum").item()
        confidence, predicted = logits.softmax(1).max(1)
        for idx, guess, prob in zip(batch.tolist(), predicted.tolist(), confidence.tolist()):
            truth = int(labels[idx])
            rows.append(dict(private_index=idx, csv_row=int(row_ids[idx]), true_id=truth, true_label=LABELS[truth],
                             pred_id=guess, pred_label=LABELS[guess], confidence=prob, correct=int(truth==guess)))
    cm = confusion(labels.numpy(), [r["pred_id"] for r in rows])
    acc, macro, per_class = scores(cm)
    if cm.sum() != len(images) or not np.array_equal(cm.sum(1), np.bincount(labels.numpy(), minlength=7)):
        raise AssertionError("Invalid confusion total or support")
    write_csv(output/"predictions.csv", rows)
    write_csv(output/"per_class.csv", per_class)
    write_csv(output/"confusion.csv", [dict(true_label=v, **{p:int(cm[i,j]) for j,p in enumerate(LABELS)})
                                      for i,v in enumerate(LABELS)])
    chosen = selection["winner"]
    result = dict(code=chosen["code"], run_id=chosen["run_id"], epoch=chosen["epoch"], split="PrivateTest",
                  labels=LABELS, checkpoint=chosen["checkpoint"], checkpoint_sha256=chosen["checkpoint_sha256"],
                  start_utc=start, end_utc=now(), device=str(device), dataset_sha256=selection["dataset_sha256"],
                  n=len(rows), correct=int(cm.diagonal().sum()), loss=loss_sum/len(rows),
                  accuracy=acc, macro_f1=macro, macro_precision=float(np.mean([p["precision"] for p in per_class])),
                  macro_recall=float(np.mean([p["recall"] for p in per_class])))
    save_json(output/"metrics.json", result)
    print(f"PrivateTest {chosen['code']} | {result['correct']}/{result['n']} | accuracy {acc:.6f} | macro-F1 {macro:.6f}")
