"""
Test 2 class Dataset: SentimentPhoBert (src/preprocessing/Phobert_sentiment.py)
                      SentimentBilstm  (src/preprocessing/bilstm_sentiment.py)

Chạy:  python tests/test_sentiment_datasets.py        (hoặc pytest -s tests/test_sentiment_datasets.py)

- Nhóm "logic": dùng tokenizer giả / vocab nhỏ nên chạy nhanh, không cần mạng.
- Nhóm "tokenizer thật": cần tải được vinai/phobert-base-v2, không có thì tự SKIP.
- Nhóm "dữ liệu thật": quét toàn bộ train/validation csv, không có file thì tự SKIP.
"""
import inspect
import sys
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

try:
    import torch
    from torch.utils.data import DataLoader
except ImportError:  # không có torch thì skip toàn bộ
    torch = None

DIR_BASE = Path(__file__).parent.parent.resolve()
if str(DIR_BASE) not in sys.path:
    sys.path.insert(0, str(DIR_BASE))
from src.preprocessing.text_preprocessed import normalized_text

# ======================================================================
# CẤU HÌNH — sửa cho khớp project
# ======================================================================
TEXT_COL = "sentence"
LABEL_COL = None                                       # None = tự dò theo LABEL_CANDIDATES
LABEL_CANDIDATES = ["label", "labels", "sentiment", "Sentiment"]
LABEL_NAMES = ["positive", "neutral", "negative"]      # đúng thứ tự mã hóa nhãn lúc train
TRAIN_CSV = DIR_BASE / "data" / "train" / "train.csv"
VAL_CSV = DIR_BASE / "data" / "validation" / "validation.csv"
EXPECTED_PHOBERT_MAX_LEN = 33
BILSTM_MAX_LEN = 33
MAX_UNK_RATE = 0.30        # tỉ lệ <UNK> tối đa chấp nhận trên validation

require_torch = unittest.skipIf(torch is None, "Chưa cài torch")


def encode_labels(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int).tolist()
    mapping = {n.lower(): i for i, n in enumerate(LABEL_NAMES)}
    return series.astype(str).str.strip().str.lower().map(mapping).tolist()


def find_label_col(df):
    for c in ([LABEL_COL] if LABEL_COL else LABEL_CANDIDATES):
        if c in df.columns:
            return c
    raise unittest.SkipTest(
        f"Không thấy cột nhãn. Các cột hiện có: {list(df.columns)} -> điền LABEL_COL")


def load_texts_labels(path):
    df = pd.read_csv(path)
    texts = [normalized_text(t) for t in df[TEXT_COL].fillna("").astype(str)]
    return texts, encode_labels(df[find_label_col(df)])


# ======================================================================
# Tokenizer giả (mô phỏng HF PhoBERT: <s>=0, <pad>=1, </s>=2)
# ======================================================================
class FakeTokenizer:
    CLS, PAD, SEP = 0, 1, 2
    pad_token_id = 1

    def __call__(self, text, truncation=True, max_length=8,
                 padding="max_length", return_tensors="pt"):
        body = [3 + sum(map(ord, w)) % 1000 for w in text.split()]
        if truncation:
            body = body[: max_length - 2]
        ids = [self.CLS] + body + [self.SEP]
        mask = [1] * len(ids)
        if padding == "max_length":
            pad = max_length - len(ids)
            ids += [self.PAD] * pad
            mask += [0] * pad
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([mask])}


# ======================================================================
# 1) SentimentPhoBert — logic (tokenizer giả)
# ======================================================================
@require_torch
class TestSentimentPhoBertLogic(unittest.TestCase):
    MAXLEN = 8

    @classmethod
    def setUpClass(cls):
        try:
            import src.preprocessing.Phobert_sentimentdataset as mod
        except (ImportError, OSError) as e:
            raise unittest.SkipTest(f"Không import được Phobert_sentiment: {type(e).__name__}: {e}")
        cls.mod = mod
        cls.Dataset = mod.SentimentPhoBert
        cls.params = inspect.signature(cls.Dataset.__init__).parameters
        print(f"\n[SentimentPhoBert] tham số __init__: {list(cls.params)[1:]}")
        if "max_len" not in cls.params:          # max_len cố định theo MAX_LEN của module
            cls.MAXLEN = getattr(mod, "MAX_LEN", cls.MAXLEN)

    def make(self, texts, labels=None, max_len=None):
        labels = labels if labels is not None else [0] * len(texts)
        kwargs = {}
        if "max_len" in self.params:
            kwargs["max_len"] = max_len or self.MAXLEN
        if "tokenizer" in self.params:
            kwargs["tokenizer"] = FakeTokenizer()
            return self.Dataset(texts, labels, **kwargs)
        # Class tự tạo tokenizer trong __init__ -> thay bằng tokenizer giả khi khởi tạo
        import transformers
        with mock.patch.object(transformers.AutoTokenizer, "from_pretrained",
                               return_value=FakeTokenizer()):
            return self.Dataset(texts, labels, **kwargs)

    def test_len(self):
        self.assertEqual(len(self.make(["a", "b", "c"])), 3)

    def test_item_keys(self):
        item = self.make(["xin chào"])[0]
        self.assertEqual(set(item), {"input_ids", "attention_mask", "labels"})

    def test_shapes_and_dtypes(self):
        item = self.make(["xin chào các bạn"])[0]
        self.assertEqual(item["input_ids"].shape, (self.MAXLEN,))
        self.assertEqual(item["attention_mask"].shape, (self.MAXLEN,))
        self.assertEqual(item["input_ids"].dtype, torch.long)
        self.assertEqual(item["attention_mask"].dtype, torch.long)
        self.assertEqual(item["labels"].dtype, torch.long)
        self.assertEqual(item["labels"].dim(), 0)

    def test_padding_and_mask(self):
        item = self.make(["a b c"])[0]               # <s> + 3 từ + </s> = 5 token
        ids, mask = item["input_ids"], item["attention_mask"]
        self.assertEqual(int(mask.sum()), 5)
        self.assertTrue((ids[mask == 0] == FakeTokenizer.PAD).all())
        self.assertEqual(int(ids[0]), FakeTokenizer.CLS)
        self.assertEqual(int(ids[4]), FakeTokenizer.SEP)

    def test_truncation_keeps_sep_at_end(self):
        item = self.make([" ".join(["từ"] * 50)])[0]
        self.assertEqual(item["input_ids"].shape, (self.MAXLEN,))
        self.assertEqual(int(item["attention_mask"].sum()), self.MAXLEN)
        self.assertEqual(int(item["input_ids"][-1]), FakeTokenizer.SEP)

    def test_empty_text(self):
        item = self.make([""])[0]
        self.assertEqual(int(item["attention_mask"].sum()), 2)   # chỉ <s> và </s>

    def test_labels_preserved(self):
        ds = self.make(["a", "b", "c"], labels=[2, 0, 1])
        self.assertEqual([int(ds[i]["labels"]) for i in range(3)], [2, 0, 1])

    def test_index_out_of_range(self):
        with self.assertRaises(IndexError):
            self.make(["a", "b"])[5]

    def test_dataloader_batching(self):
        ds = self.make(["a b", "c d e", "f", "g h i j"], labels=[0, 1, 2, 0])
        batch = next(iter(DataLoader(ds, batch_size=4)))
        self.assertEqual(batch["input_ids"].shape, (4, self.MAXLEN))
        self.assertEqual(batch["attention_mask"].shape, (4, self.MAXLEN))
        self.assertEqual(batch["labels"].shape, (4,))


# ======================================================================
# 2) SentimentPhoBert — tokenizer thật (vinai/phobert-base-v2)
# ======================================================================
@require_torch
class TestSentimentPhoBertRealTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import src.preprocessing.Phobert_sentimentdataset as mod
            probe = mod.SentimentPhoBert(["xin chào"], [0])
        except (ImportError, OSError) as e:
            raise unittest.SkipTest(
                f"Không load được tokenizer thật (cần mạng/cache HF): {type(e).__name__}: {e}")
        except TypeError as e:
            raise unittest.SkipTest(f"Không tạo được Dataset chỉ với (texts, labels): {e}")
        cls.mod = mod
        cls.tok = getattr(probe, "tokenizer", None) or getattr(mod, "tokenizer", None)
        cls.max_len = getattr(probe, "max_len", None) or getattr(mod, "MAX_LEN", None)
        if cls.tok is None or cls.max_len is None:
            raise unittest.SkipTest("Không tìm thấy tokenizer/max_len trên class hoặc module")

    def make(self, texts, labels=None):
        return self.mod.SentimentPhoBert(texts, labels or [0] * len(texts))

    def test_default_max_len(self):
        self.assertEqual(self.max_len, EXPECTED_PHOBERT_MAX_LEN)

    def test_mask_matches_padding(self):
        ds = self.make(["Hà_Nội rất đẹp", "tệ"], [0, 2])
        for i in range(len(ds)):
            ids, mask = ds[i]["input_ids"], ds[i]["attention_mask"]
            self.assertEqual(ids.shape, (self.max_len,))
            self.assertTrue(((ids != self.tok.pad_token_id).long() == mask).all())
            self.assertEqual(int(ids[0]), self.tok.cls_token_id)

    def test_long_text_truncated_with_sep(self):
        ids = self.make(["rất_tốt " * 200])[0]["input_ids"]
        self.assertEqual(ids.shape, (self.max_len,))
        self.assertEqual(int(ids[-1]), self.tok.sep_token_id)


# ======================================================================
# 3) SentimentBilstm — logic (vocab nhỏ)
# ======================================================================
VOCAB = {"<PAD>": 0, "<UNK>": 1, "tôi": 2, "yêu": 3, "việt_nam": 4}


@require_torch
class TestSentimentBilstmLogic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from src.preprocessing.bilstm_sentiment import SentimentBilstm
        except (ImportError, OSError) as e:
            raise unittest.SkipTest(f"Không import được SentimentBilstm: {type(e).__name__}: {e}")
        cls.Dataset = SentimentBilstm

    def make(self, texts, labels=None, max_len=5, vocab=VOCAB):
        labels = labels if labels is not None else [0] * len(texts)
        return self.Dataset(texts, labels, vocab, max_len)

    def ids(self, text, max_len=5):
        return self.make([text], max_len=max_len)[0]["input_ids"].tolist()

    def test_len(self):
        self.assertEqual(len(self.make(["a", "b"])), 2)

    def test_item_keys_and_dtypes(self):
        item = self.make(["tôi yêu việt_nam"])[0]
        self.assertEqual(set(item), {"input_ids", "labels"})
        self.assertEqual(item["input_ids"].dtype, torch.long)
        self.assertEqual(item["input_ids"].shape, (5,))
        self.assertEqual(item["labels"].dtype, torch.long)

    def test_known_tokens_and_padding(self):
        self.assertEqual(self.ids("tôi yêu việt_nam"), [2, 3, 4, 0, 0])

    def test_unknown_token_maps_to_unk(self):
        self.assertEqual(self.ids("tôi ghét"), [2, 1, 0, 0, 0])

    def test_truncation(self):
        self.assertEqual(self.ids("tôi yêu việt_nam tôi yêu", max_len=2), [2, 3])

    def test_exact_length_no_padding(self):
        self.assertEqual(self.ids("tôi yêu tôi yêu tôi", max_len=5), [2, 3, 2, 3, 2])

    def test_empty_text_is_all_pad(self):
        self.assertEqual(self.ids(""), [0, 0, 0, 0, 0])
        self.assertEqual(self.ids("   "), [0, 0, 0, 0, 0])

    def test_multiple_spaces_same_as_single(self):
        self.assertEqual(self.ids("tôi    yêu"), self.ids("tôi yêu"))

    def test_ids_within_vocab_range(self):
        ids = self.ids("tôi yêu abc xyz việt_nam")
        self.assertTrue(all(0 <= i < len(VOCAB) for i in ids))

    def test_labels_preserved(self):
        ds = self.make(["a", "b", "c"], labels=[2, 0, 1])
        self.assertEqual([int(ds[i]["labels"]) for i in range(3)], [2, 0, 1])

    def test_index_out_of_range(self):
        with self.assertRaises(IndexError):
            self.make(["a"])[3]

    def test_dataloader_batching(self):
        ds = self.make(["tôi", "tôi yêu", "xyz"], labels=[0, 1, 2])
        batch = next(iter(DataLoader(ds, batch_size=3)))
        self.assertEqual(batch["input_ids"].shape, (3, 5))
        self.assertEqual(batch["labels"].shape, (3,))

    # --- Ghi nhận hành vi hiện tại của class (không phải lỗi, nhưng cần biết) ---
    def test_case_sensitive(self):
        # Dataset KHÔNG lowercase: "Tôi" khác "tôi" -> UNK. Phải lowercase ở bước tiền xử lý.
        self.assertEqual(self.ids("Tôi yêu"), [1, 3, 0, 0, 0])

    def test_punctuation_attached_becomes_unk(self):
        # Dùng split() nên "tôi," không khớp "tôi" -> UNK. Dấu câu phải được tách/loại trước.
        self.assertEqual(self.ids("tôi, yêu"), [1, 3, 0, 0, 0])

    def test_unicode_needs_normalization(self):
        nfd = unicodedata.normalize("NFD", "tôi yêu")
        self.assertEqual(self.ids(nfd), [1, 1, 0, 0, 0])             # chưa chuẩn hóa -> toàn UNK
        self.assertEqual(self.ids(normalized_text(nfd)), [2, 3, 0, 0, 0])


# ======================================================================
# 4) Dữ liệu thật
# ======================================================================
@require_torch
class TestRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (TRAIN_CSV.exists() and VAL_CSV.exists()):
            raise unittest.SkipTest(f"Thiếu {TRAIN_CSV} hoặc {VAL_CSV}")
        cls.train_texts, cls.train_labels = load_texts_labels(TRAIN_CSV)
        cls.val_texts, cls.val_labels = load_texts_labels(VAL_CSV)

    def test_labels_valid(self):
        for name, labels in (("train", self.train_labels), ("val", self.val_labels)):
            with self.subTest(split=name):
                self.assertFalse(any(pd.isna(x) for x in labels), "Có nhãn không map được")
                self.assertTrue(all(0 <= int(x) < len(LABEL_NAMES) for x in labels))

    def test_bilstm_all_items_valid(self):
        try:
            from src.preprocessing.bilstm_sentiment import SentimentBilstm
        except (ImportError, OSError) as e:
            self.skipTest(f"Không import được SentimentBilstm: {e}")
        vocab = {"<PAD>": 0, "<UNK>": 1}
        for s in self.train_texts:
            for tok in s.split():
                vocab.setdefault(tok, len(vocab))
        ds = SentimentBilstm(self.val_texts, self.val_labels, vocab, BILSTM_MAX_LEN)
        unk = nonpad = truncated = 0
        for i in range(len(ds)):
            ids = ds[i]["input_ids"]
            self.assertEqual(ids.shape, (BILSTM_MAX_LEN,))
            self.assertTrue(int(ids.max()) < len(vocab))
            unk += int((ids == 1).sum())
            nonpad += int((ids != 0).sum())
            truncated += len(self.val_texts[i].split()) > BILSTM_MAX_LEN
        rate = unk / max(nonpad, 1)
        print(f"\n[BiLSTM] UNK rate (val): {rate:.2%} | câu bị cắt: {truncated}/{len(ds)}")
        self.assertLess(rate, MAX_UNK_RATE)

    def test_phobert_all_items_valid(self):
        try:
            import src.preprocessing.Phobert_sentimentdataset as mod
            ds = mod.SentimentPhoBert(self.val_texts, self.val_labels)
        except (ImportError, OSError, TypeError) as e:
            self.skipTest(f"Không tạo được SentimentPhoBert: {type(e).__name__}: {e}")
        max_len = getattr(ds, "max_len", None) or getattr(mod, "MAX_LEN")
        full = 0
        for i in range(len(ds)):
            item = ds[i]
            self.assertEqual(item["input_ids"].shape, (max_len,))
            self.assertEqual(item["attention_mask"].shape, (max_len,))
            full += int(item["attention_mask"].sum()) == max_len
        print(f"\n[PhoBERT] câu dùng hết/bị cắt ở MAX_LEN={max_len}: {full}/{len(ds)} "
              f"({full / len(ds):.1%})")


if __name__ == "__main__":
    unittest.main(verbosity=2)