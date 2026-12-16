from pathlib import Path

from .clear_data import fix_dup, fix_missing
from .text_preprocessed import normalized_text

DIR_BASE = Path(__file__).parent.parent.resolve()
ROOT = Path(__file__).parents[4].resolve()
VNCORENLP_PATH = ROOT / "vncorenlp" / "VnCoreNLP-1.2.jar"


def vncorenlp():
    from vncorenlp import VnCoreNLP

    if not VNCORENLP_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy VnCoreNLP tại: {VNCORENLP_PATH}")
    return VnCoreNLP(str(VNCORENLP_PATH), annotators="wseg", max_heap_size="-Xmx2g")


def word_segment(text, segmenter) -> str:
    if not isinstance(text, str):
        raise TypeError(f"Mong đợi str, nhận {type(text)}: {text!r}")
    sentences = segmenter.tokenize(text)
    return " ".join(" ".join(s) for s in sentences)


def preprocessing(train, val, test):
    train = fix_missing(train)
    val = fix_missing(val)
    test = fix_missing(test)

    print("\nKiểm tra và xóa trùng lặp trên 3 tập train-val-test")
    train, val, test = (d.copy() for d in fix_dup(train, val, test))

    print("\nNormalize text trên cả 3 tập")
    for df in (train, val, test):
        df["sentence"] = df["sentence"].apply(normalized_text)

    print("\n====== Đang tách từ trong văn bản ======")
    segmenter = vncorenlp()
    try:
        for df in (train, val, test):
            df["sentence"] = df["sentence"].apply(word_segment, segmenter=segmenter)
    finally:
        segmenter.close()

    for name, df in (("train", train), ("val", val), ("test", test)):
        empty = df["sentence"].str.strip().eq("").sum()
        assert empty == 0, f"{name}: {empty} dòng rỗng sau tiền xử lý"
        print(f"{name}: {len(df)} dòng")

    return train, val, test