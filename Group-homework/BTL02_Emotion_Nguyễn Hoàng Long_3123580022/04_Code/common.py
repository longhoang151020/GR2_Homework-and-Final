"""BTL02 - Nhận diện cảm xúc khuôn mặt trên FER2013 (môn Học sâu, ĐH Sài Gòn)

File: common.py
Người phụ trách: Nguyễn Hoàng Long (3123580022)
Nội dung: Thứ tự 7 nhãn, đường dẫn thư mục, danh sách thành viên và các hàm đọc/ghi JSON, CSV.
"""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ("Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral")
SPLITS = ("Training", "PublicTest", "PrivateTest")
CACHE = ROOT / ".cache"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
RUNS = ROOT / "runs"
SELECTION = ROOT / "results" / "selection.json"
MEMBERS = {
    "long": ("3123580022", "Nguyễn Hoàng Long", "Nhóm trưởng"),
    "duc": ("3123580010", "Đường Minh Đức", "Thành viên"),
    "duy": ("3123580006", "Hà Tuấn Duy", "Thành viên"),
    "thanh": ("3123580045", "Lê Phước Thành", "Thành viên"),
}
CONFIG_IDS = ("TN01", "TN02", "TN03", "TN04")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
