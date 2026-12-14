import unicodedata
import re 

def normalized_unicode(text):
    """chuẩn hóa unicode tiếng việt về NFC"""

    return unicodedata.normalize("NFC", text)

def suspicious_tokens(text):
    out = []
    for t in re.findall(r"[^\W\d_]+", str(text)):   # chuỗi chữ cái liên tiếp
        if len(t) > 7 or any(a.islower() and b.isupper() for a, b in zip(t, t[1:])):
            out.append(t)
    return out

def normalized_whitespace(text): 
    """chuẩn hóa khoảng trắng"""
    text = re.sub(r"\s+", " ", text)

    return text.strip()

def normalized_text(text): 

    if not isinstance(text,str): 
        return ""
    text = normalized_unicode(text)
    text = normalized_whitespace(text)

    return text 
