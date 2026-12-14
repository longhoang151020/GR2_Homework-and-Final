from pathlib import Path
import pandas as pd 
import sys
DIR_BASE = Path(__file__).parent.parent.resolve()
if str(DIR_BASE) not in sys.path:
    sys.path.insert(0, str(DIR_BASE))
from src.preprocessing.text_preprocessed import normalized_text, normalized_whitespace, normalized_unicode, suspicious_tokens

import unicodedata
import unittest



# Cùng một chuỗi hiển thị giống hệt nhau, nhưng khác dạng mã hóa
NFC_TEXT = unicodedata.normalize("NFC", "Tiếng Việt: Nguyễn Thị Hằng, đường Lê Lợi, Phước Ổn")
NFD_TEXT = unicodedata.normalize("NFD", NFC_TEXT)


class TestNormalizedUnicode(unittest.TestCase):
    def test_nfd_to_nfc(self):
        # Đảm bảo dữ liệu test thực sự khác nhau ở mức byte
        self.assertNotEqual(NFC_TEXT, NFD_TEXT)
        self.assertEqual(normalized_unicode(NFD_TEXT), NFC_TEXT)

    def test_nfc_unchanged(self):
        self.assertEqual(normalized_unicode(NFC_TEXT), NFC_TEXT)

    def test_result_is_nfc(self):
        result = normalized_unicode(NFD_TEXT)
        self.assertTrue(unicodedata.is_normalized("NFC", result))

    def test_combining_mark_manual(self):
        # "ế" = "e" + dấu mũ (U+0302) + dấu sắc (U+0301)
        decomposed = "e\u0302\u0301"
        self.assertEqual(normalized_unicode(decomposed), "\u1ebf")

    def test_d_stroke_unchanged(self):
        # "đ" không có dạng phân rã nên không đổi
        self.assertEqual(normalized_unicode("đĐ"), "đĐ")

    def test_ascii_unchanged(self):
        self.assertEqual(normalized_unicode("hello world"), "hello world")

    def test_suspiciuos_tokens(self):
        self.assertEqual(suspicious_tokens("tôilà"), " tôi là")

class TestNormalizedWhitespace(unittest.TestCase):
    def test_multiple_spaces(self):
        self.assertEqual(normalized_whitespace("xin   chào    bạn"), "xin chào bạn")

    def test_tabs_and_newlines(self):
        self.assertEqual(normalized_whitespace("a\tb\nc\r\nd"), "a b c d")

    def test_strip_both_ends(self):
        self.assertEqual(normalized_whitespace("   xin chào   "), "xin chào")

    def test_nbsp_and_fullwidth_space(self):
        # \s trong Python 3 (str) khớp cả NBSP và khoảng trắng full-width
        self.assertEqual(normalized_whitespace("a\u00a0b\u3000c"), "a b c")

    def test_only_whitespace(self):
        self.assertEqual(normalized_whitespace(" \t\n "), "")

    def test_empty(self):
        self.assertEqual(normalized_whitespace(""), "")

    def test_zero_width_space_not_removed(self):
        # Ghi nhận hành vi hiện tại: \u200b KHÔNG được coi là whitespace
        self.assertEqual(normalized_whitespace("a\u200bb"), "a\u200bb")


class TestNormalizedText(unittest.TestCase):
    def test_combined(self):
        raw = "  " + NFD_TEXT.replace(" ", "   ") + " \n\t"
        self.assertEqual(normalized_text(raw), NFC_TEXT)

    def test_non_string_returns_empty(self):
        for value in (None, 123, 1.5, [], {}, b"bytes", ("a",), True):
            with self.subTest(value=value):
                self.assertEqual(normalized_text(value), "")

    def test_empty_string(self):
        self.assertEqual(normalized_text(""), "")

    def test_idempotent(self):
        once = normalized_text("  Việt   Nam  ")
        self.assertEqual(normalized_text(once), once)

    def test_nfc_and_nfd_inputs_give_same_output(self):
        self.assertEqual(normalized_text(NFC_TEXT), normalized_text(NFD_TEXT))

    def test_equality_after_normalization(self):
        # Use case thực tế: so khớp chuỗi sau khi chuẩn hóa
        a = "Hà  Nội"
        b = unicodedata.normalize("NFD", "Hà Nội")
        self.assertNotEqual(a, b)
        self.assertEqual(normalized_text(a), normalized_text(b))

    def test_other_languages_and_emoji(self):
        self.assertEqual(normalized_text("  Hello   世界  :))) "), "Hello 世界 :)))")

#  kiểm trên tập train thiệt 
# 🙂

class TestRealTrainData(unittest.TestCase):
    """Kiểm tra trên tập train thật. Tự skip nếu không có file csv."""

    @classmethod
    def setUpClass(cls):
        path = DIR_BASE / "data" / "train" / "train.csv"
        if not path.exists():
            raise unittest.SkipTest(f"Không tìm thấy {path}")
        cls.df = pd.read_csv(path)
        cls.df["processed"] = cls.df["sentence"].apply(normalized_text)

    def test_report_empty_and_nan(self):
        # Tách NaN (dữ liệu thiếu) khỏi chuỗi rỗng thật để biết nguồn gốc
        n_nan = self.df["sentence"].isna().sum()
        n_empty = (self.df["processed"] == "").sum()
        print(f"\nNaN: {n_nan} | Empty sau xử lý: {n_empty} (gồm cả NaN)")

    def test_all_nfc(self):
        ok = self.df["processed"].apply(lambda s: unicodedata.is_normalized("NFC", s))
        self.assertTrue(ok.all(), f"{(~ok).sum()} dòng chưa là NFC")

    def test_no_extra_whitespace(self):
        s = self.df["processed"]
        self.assertFalse(s.str.contains(r"\s{2,}").any(), "Còn khoảng trắng liên tiếp")
        self.assertFalse((s != s.str.strip()).any(), "Còn khoảng trắng hai đầu")
        self.assertFalse(s.str.contains(r"[\t\n\r]").any(), "Còn tab/xuống dòng")

    def test_idempotent(self):
        again = self.df["processed"].apply(normalized_text)
        self.assertTrue(again.equals(self.df["processed"]))

    def test_show_changed_samples(self):
        # In 10 dòng THỰC SỰ bị thay đổi, thay vì 10 dòng đầu (có thể không đổi gì)
        changed = self.df[self.df["sentence"] != self.df["processed"]]
        print(f"\nSố dòng bị thay đổi: {len(changed)}/{len(self.df)}")
        for _, row in changed.head(10).iterrows():
            print("Original :", repr(row["sentence"]))
            print("Processed:", repr(row["processed"]))
            print("-" * 50)


if __name__ == "__main__":
    unittest.main(verbosity=2)