"""BTL02 - Nhận diện cảm xúc khuôn mặt trên FER2013 (môn Học sâu, ĐH Sài Gòn)

File: src/training.py
Người phụ trách: Nguyễn Hoàng Long (3123580022) - pilot, vòng lặp huấn luyện
                 Hà Tuấn Duy (3123580006) - chạy TN03, TN04, chọn checkpoint
Nội dung: Kiểm tra batch, huấn luyện từng cấu hình, ghi log theo epoch, lưu best.pt
          và chọn checkpoint theo macro-F1 trên PublicTest.
"""
import csv
import os
import platform
import random
import time
from datetime import datetime, timezone
import numpy as np
import torch
import torchvision
from common import CONFIG_IDS, ROOT, RUNS, SELECTION, TABLES, now, read_csv, read_json, relative, save_json, sha256, write_csv
from src.data import preprocess, split
from src.metrics import confusion, scores
from src.models import build

RULE = "PublicTest: macro-F1 (highest first), then accuracy (highest), loss (lowest), epoch (earliest), configuration ID (ascending)."
FIELDS = ["epoch", "ended_utc", "seconds", "train_n", "train_loss", "train_acc", "train_macro_f1",
          "val_n", "val_loss", "val_acc", "val_macro_f1", "new_best"]


def device_info():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup(seed):
    torch.set_num_threads(int(os.getenv("FER_THREADS", "4")))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return device_info()


def new_record(code, cfg, kind):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = RUNS / f"{code}_{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    info = dict(run_id=path.name, code=code, kind=kind, status="running", start_utc=now(),
                device=str(device_info()), machine=platform.machine(), platform=platform.platform(),
                python=platform.python_version(), torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                numpy=np.__version__, threads=torch.get_num_threads(), mps=torch.backends.mps.is_available(),
                cuda=torch.cuda.is_available(), dataset_sha256=read_json(ROOT / "results/data_audit.json")["sha256"],
                config=cfg, selection_rule=RULE)
    save_json(path / "config.json", cfg)
    save_json(path / "run.json", info)
    return path, info


# Khóa sắp xếp: macro-F1 cao, rồi accuracy cao, loss thấp, epoch sớm.
def criterion(row):
    return (-float(row["val_macro_f1"]), -float(row["val_acc"]), float(row["val_loss"]), int(row["epoch"]))


def train_step(model, optimizer, images, labels):
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()
    return logits.detach(), loss.detach()


# ---- Nguyễn Hoàng Long: chạy thử 4 batch mỗi mạng để đo thời gian và kiểm tra shape, loss ----
def pilot():
    seed = 2026
    d = setup(seed)
    x, y, _ = split("Training")
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    cfg = dict(seed=seed, timings=[["cnn",128],["vgg16",32]], steps=4, lr=0.0003)
    path, info = new_record("KT", cfg, "pilot")
    rows = []
    try:
        for arch, batch in cfg["timings"]:
            model = build(dict(architecture=arch, initialization="random")).to(d)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
            last = model.classifier[-1].weight
            for step in range(cfg["steps"]):
                before = last.detach().clone()
                idx = perm[step*batch:(step+1)*batch]
                t = time.perf_counter()
                images = preprocess(x[idx].to(d), arch)
                labels = y[idx].to(d)
                logits, loss = train_step(model, optimizer, images, labels)
                delta = (last.detach()-before).abs().max().item()
                value = loss.item()
                assert logits.shape == (batch,7) and labels.dtype == torch.long and np.isfinite(value) and delta > 0
                rows.append(dict(architecture=arch, step=step+1, batch=batch, input_shape=str(list(images.shape)),
                                 target_dtype=str(labels.dtype), output_shape=str(list(logits.shape)), loss=value,
                                 max_weight_change=delta, seconds=time.perf_counter()-t))
                write_csv(path / "batches.csv", rows)
                print(arch, step+1, round(rows[-1]["seconds"],3), flush=True)
        info["status"]="complete"
    except BaseException as exc:
        info.update(status="interrupted", reason=repr(exc))
        raise
    finally:
        info["end_utc"] = now()
        save_json(path / "run.json", info)
    return path


# Một lượt qua toàn bộ tập. Có optimizer thì huấn luyện, không có thì chỉ đánh giá.
# Thứ tự xáo và phép lật dùng hai generator riêng theo seed + epoch để chạy lại cho cùng kết quả.
def pass_epoch(model, data, cfg, device, epoch, optimizer=None):
    raw, targets, _ = data
    training = optimizer is not None
    model.train(training)
    gen = torch.Generator().manual_seed(cfg["seed"] + epoch)
    flip_gen = torch.Generator().manual_seed(cfg["seed"] + 100000 + epoch)
    order = torch.randperm(len(targets), generator=gen) if training else torch.arange(len(targets))
    actual, predicted = [], []
    loss_sum = 0.0
    with torch.set_grad_enabled(training):
        for idx in order.split(cfg["batch_size"]):
            flip = None
            if training and cfg["flip_p"]:
                flip = (torch.rand(len(idx), generator=flip_gen) < cfg["flip_p"]).to(device)
            x = preprocess(raw[idx].to(device), cfg["architecture"], flip)
            y = targets[idx].to(device)
            if training:
                logits, loss = train_step(model, optimizer, x, y)
            else:
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, y)
            loss_sum += loss.item()*len(idx)
            actual.append(targets[idx].numpy())
            predicted.append(logits.argmax(1).detach().cpu().numpy())
    cm = confusion(np.concatenate(actual), np.concatenate(predicted))
    acc, f1, _ = scores(cm)
    return len(order), loss_sum/len(order), acc, f1


# Huấn luyện một cấu hình trong configs/, ghi epochs.csv sau mỗi epoch và lưu best.pt khi có epoch tốt hơn.
def train(code):
    cfg = read_json(ROOT / "configs" / f"{code}.json")
    device = setup(cfg["seed"])
    path, info = new_record(code, cfg, "official")
    try:
        model = build(cfg).to(device)
        tr, va = split("Training"), split("PublicTest")
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        info.update(parameter_count=sum(p.numel() for p in model.parameters()),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        save_json(path / "run.json", info)
        best = None
        with (path / "epochs.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            f.flush()
            for epoch in range(1, cfg["epochs"]+1):
                t = time.perf_counter()
                train_vals = pass_epoch(model, tr, cfg, device, epoch, optimizer)
                val_vals = pass_epoch(model, va, cfg, device, epoch)
                row = dict(zip(FIELDS[3:11], train_vals+val_vals))
                row.update(epoch=epoch, ended_utc=now(), seconds=time.perf_counter()-t)
                row["new_best"] = best is None or criterion(row)<criterion(best)
                if row["new_best"]:
                    best = row.copy()
                    tmp = path / "checkpoint.tmp"
                    torch.save(dict(model=model.state_dict(), config=cfg, run_id=path.name,
                                    epoch=epoch, val_macro_f1=row["val_macro_f1"], val_acc=row["val_acc"]), tmp)
                    tmp.replace(path / "best.pt")
                writer.writerow(row)
                f.flush()
                info.update(epochs_done=epoch, best=best, checkpoint=relative(path/"best.pt"))
                save_json(path / "run.json", info)
                print(f"{code} {epoch}/{cfg['epochs']} | {row['seconds']:.1f}s | public acc {row['val_acc']:.4f} F1 {row['val_macro_f1']:.4f}", flush=True)
        info.update(status="complete", checkpoint_sha256=sha256(path/"best.pt"))
    except BaseException as exc:
        info.update(status="interrupted", reason=repr(exc))
        raise
    finally:
        info["end_utc"]=now()
        save_json(path / "run.json", info)
    return path


# ---- Hà Tuấn Duy: chọn checkpoint cuối từ 4 lần chạy, chỉ dựa trên PublicTest ----
def select(run_ids=None):
    if run_ids:
        records = [read_json(RUNS / i / "run.json") for i in run_ids]
    else:
        records=[]
        for code in CONFIG_IDS:
            candidates = [read_json(p) for p in sorted(RUNS.glob(f"{code}_*/run.json"))]
            eligible = [r for r in candidates if r["status"]=="complete"]
            if not eligible:
                raise ValueError(f"No complete {code} run")
            records.append(eligible[-1])
    if sorted(r["code"] for r in records)!=list(CONFIG_IDS) or any(r["status"]!="complete" for r in records):
        raise ValueError("Select exactly one completed run per configuration")
    if len({r["dataset_sha256"] for r in records}) != 1:
        raise ValueError("Dataset checksums differ")
    rows = []
    for r in sorted(records, key=lambda i:i["code"]):
        row = min(read_csv(RUNS/r["run_id"]/"epochs.csv"),key=criterion)
        rows.append(dict(code=r["code"],run_id=r["run_id"],epochs=r["epochs_done"],epoch=int(row["epoch"]),
                         val_loss=float(row["val_loss"]), val_acc=float(row["val_acc"]),
                         val_macro_f1=float(row["val_macro_f1"]), checkpoint=r["checkpoint"],
                         checkpoint_sha256=r["checkpoint_sha256"]))
    winner = min(rows,key=lambda row:(criterion(row),row["code"]))
    write_csv(TABLES / "public.csv", rows)
    decision = dict(rule=RULE, dataset_sha256=records[0]["dataset_sha256"], winner=winner, candidates=rows)
    previous = read_json(SELECTION) if SELECTION.is_file() else {}
    if not all(previous.get(key) == value for key, value in decision.items()):
        save_json(SELECTION, dict(selected_utc=now(), **decision))
    print(winner, flush=True)
