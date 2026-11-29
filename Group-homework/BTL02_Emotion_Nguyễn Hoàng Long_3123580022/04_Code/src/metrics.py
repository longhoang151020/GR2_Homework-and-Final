"""BTL02 - Nhận diện cảm xúc khuôn mặt trên FER2013 (môn Học sâu, ĐH Sài Gòn)

File: src/metrics.py
Người phụ trách: Lê Phước Thành (3123580045)
Nội dung: Ma trận nhầm lẫn (hàng = nhãn thật, cột = nhãn dự đoán), accuracy, precision,
          recall, F1 từng lớp và macro-F1.
"""
import numpy as np
from common import LABELS


def confusion(true, pred):
    n = len(LABELS)
    return np.bincount(np.asarray(true)*n + np.asarray(pred), minlength=n*n).reshape(n,n)


def scores(cm):
    tp = cm.diagonal()
    support, positive = cm.sum(axis=1), cm.sum(axis=0)
    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b!=0)
    p, r, f = ratio(tp, positive), ratio(tp, support), ratio(2*tp,support+positive)
    return (float(tp.sum()/cm.sum()), float(f.mean()),
            [dict(id=i, label=v, precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(support[i]))
             for i,v in enumerate(LABELS)])
