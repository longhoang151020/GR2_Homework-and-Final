"""BTL02 - Nhận diện cảm xúc khuôn mặt trên FER2013 (môn Học sâu, ĐH Sài Gòn)

File: src/data.py
Người phụ trách: Nguyễn Hoàng Long (3123580022)
Nội dung: Đọc và kiểm tra fer2013.csv, tách 3 tập theo cột Usage, lưu cache .npz,
          chuẩn hóa ảnh và lật ngang cho từng batch.
"""
import csv
import re
import numpy as np
import torch
from common import CACHE, LABELS, ROOT, SPLITS, TABLES, now, save_json, sha256, write_csv

PIXELS = re.compile(r"[0-9]{1,3}(?: [0-9]{1,3}){2303}", flags=re.ASCII)


# Đọc từng hàng CSV, kiểm tra nhãn 0-6, cột Usage và đủ 2304 điểm ảnh trong [0, 255].
def prepare(path):
    if not path:
        paths = (ROOT / "data/fer2013.csv", ROOT.parent / "data/fer2013.csv")
        path = next((p for p in paths if p.is_file()), paths[0])
    x = {s: [] for s in SPLITS}
    y = {s: [] for s in SPLITS}
    ids = {s: [] for s in SPLITS}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if set(reader.fieldnames or ()) != {"pixels", "emotion", "Usage"}:
            raise ValueError("Expected emotion, pixels, Usage")
        for row_id, record in enumerate(reader, 1):
            s = record["Usage"]
            if s not in x or record["emotion"] not in tuple(map(str, range(len(LABELS)))):
                raise ValueError(f"Invalid label or Usage at data row {row_id}")
            if not PIXELS.fullmatch(record["pixels"]):
                raise ValueError(f"Invalid 48 × 48 pixels at data row {row_id}")
            pixel = np.fromstring(record["pixels"], dtype=np.int32, sep=" ")
            if pixel.max() > 255:
                raise ValueError(f"Invalid intensity at data row {row_id}")
            x[s].append(pixel.astype(np.uint8).reshape(1, 48, 48))
            y[s].append(int(record["emotion"]))
            ids[s].append(row_id)
    counts = {}
    ranges = {}
    CACHE.mkdir(exist_ok=True)
    for s in SPLITS:
        values = np.stack(x[s])
        targets = np.asarray(y[s], dtype=np.int64)
        counts[s] = np.bincount(targets, minlength=len(LABELS)).tolist()
        if min(counts[s]) == 0:
            raise ValueError(f"Missing class in {s}")
        ranges[s] = [int(values.min()), int(values.max())]
        np.savez(CACHE / f"{s}.npz", images=values, labels=targets, ids=ids[s])
    rows = [dict(id=i, label=name, **{s: counts[s][i] for s in SPLITS}) for i, name in enumerate(LABELS)]
    write_csv(TABLES / "distribution.csv", rows)
    audit = dict(source=path.name, sha256=sha256(path), checked_utc=now(), labels=LABELS,
                 shape=[1,48,48], pixel_range=ranges, counts={s:sum(counts[s]) for s in SPLITS},
                 min_observed=min(v[0] for v in ranges.values()), max_observed=max(v[1] for v in ranges.values()))
    save_json(ROOT / "results/data_audit.json", audit)
    print(audit, flush=True)


def split(name):
    with np.load(CACHE / f"{name}.npz", allow_pickle=False) as data:
        return tuple(torch.from_numpy(data[key]) for key in ("images", "labels", "ids"))


# CNN: (x/255 - 0.5)/0.5 trên 1 kênh. VGG16: lặp thành 3 kênh rồi chuẩn hóa theo mean/std ImageNet.
def preprocess(raw, architecture, flip=None):
    images = raw.float().div_(255)
    if flip is not None:
        images[flip] = images[flip].flip(-1)
    if architecture == "vgg16":
        mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = images.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        images = (images.expand(-1, 3, -1, -1) - mean) / std
    else:
        images = (images - 0.5) / 0.5
    return images.contiguous(memory_format=torch.channels_last)
