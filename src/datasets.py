"""
Dataset classes cho BiLSTM và PhoBERT.
Cả hai đều kế thừa torch.utils.data.Dataset.
"""

import torch
import numpy as np
from torch.utils.data import Dataset
import pandas as pd

from .preprocessing.vn_tokenize import tokenize_bilstm, tokenize_phobert


class BiLSTMDataset(Dataset):
    """
    Dataset cho BiLSTM.
    Input: DataFrame có cột ['sentence', 'sentiment', 'topic'] + word2idx dict.
    Output mỗi sample: (input_ids, sentiment, topic) — cả 3 là LongTensor.
    Không padding/truncation — trả về sequence độ dài tự nhiên.
    """

    def __init__(self, df: pd.DataFrame, word2idx: dict):
        """
        Args:
            df: DataFrame chứa cột 'sentence', 'sentiment', 'topic'.
            word2idx: Vocabulary dict (word -> index), đã có <PAD>=0, <UNK>=1.
        Raises:
            TypeError: Nếu df không phải DataFrame hoặc word2idx không phải dict.
            ValueError: Nếu thiếu cột, có giá trị thiếu, hoặc label ngoài miền cho phép.
        """
        # --- Input validation ---
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"df must be pd.DataFrame, got {type(df).__name__}")
        
        if not isinstance(word2idx, dict):
            raise TypeError(f"word2idx must be dict, got {type(word2idx).__name__}")
        
        required_cols = ["sentence", "sentiment", "topic"]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Kiểm tra missing values trong sentence
        if df["sentence"].isna().any():
            n_missing = df["sentence"].isna().sum()
            raise ValueError(f"Column 'sentence' contains {n_missing} missing values")
        
        # Kiểm tra missing values trong labels
        for label_col in ["sentiment", "topic"]:
            if df[label_col].isna().any():
                n_missing = df[label_col].isna().sum()
                raise ValueError(f"Column '{label_col}' contains {n_missing} missing values")
        
        # Kiểm tra giá trị sentiment thuộc {0, 1, 2}
        invalid_sentiment = df[~df["sentiment"].isin([0, 1, 2])]
        if len(invalid_sentiment) > 0:
            raise ValueError(f"sentiment must be in {{0, 1, 2}}, found invalid values: {invalid_sentiment['sentiment'].unique()}")
        
        # Kiểm tra giá trị topic thuộc {0, 1, 2, 3}
        invalid_topic = df[~df["topic"].isin([0, 1, 2, 3])]
        if len(invalid_topic) > 0:
            raise ValueError(f"topic must be in {{0, 1, 2, 3}}, found invalid values: {invalid_topic['topic'].unique()}")
        
        # Kiểm tra labels là integer type
        for label_col in ["sentiment", "topic"]:
            if not pd.api.types.is_integer_dtype(df[label_col]):
                raise TypeError(f"Column '{label_col}' must be integer dtype, got {df[label_col].dtype}")
        
        self.df = df.reset_index(drop=True)
        self.word2idx = word2idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Validate index: hỗ trợ int, numpy.integer, loại bool
        if isinstance(idx, bool):
            raise TypeError(f"Index must be int, got bool")
        if not isinstance(idx, (int, np.integer)):
            raise TypeError(f"Index must be int or numpy.integer, got {type(idx).__name__}")
        idx = int(idx)  # Chuyển numpy.integer về int
        if idx < 0 or idx >= len(self.df):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self.df)}")
        
        row = self.df.iloc[idx]

        # Tokenize câu văn bản thành list[int] bằng word2idx
        # tokenize_bilstm: segment_text -> map qua word2idx, fallback <UNK>
        input_ids = tokenize_bilstm(row["sentence"], self.word2idx)

        # Labels đã là integer index (0,1,2 cho sentiment; 0,1,2,3 cho topic)
        sentiment = row["sentiment"]
        topic = row["topic"]

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(sentiment, dtype=torch.long),
            torch.tensor(topic, dtype=torch.long),
        )


class PhoBERTDataset(Dataset):
    """
    Dataset cho PhoBERT (vinai/phobert-base).
    Input: DataFrame có cột ['sentence', 'sentiment', 'topic'] + PhoBERT tokenizer.
    Output mỗi sample: (input_ids, attention_mask, sentiment, topic) — cả 4 là LongTensor.
    Không padding/truncation — trả về sequence độ dài tự nhiên.
    """

    def __init__(self, df: pd.DataFrame, tokenizer):
        """
        Args:
            df: DataFrame chứa cột 'sentence', 'sentiment', 'topic'.
            tokenizer: PhoBERT tokenizer (AutoTokenizer.from_pretrained("vinai/phobert-base", use_fast=False)).
        Raises:
            TypeError: Nếu df không phải DataFrame hoặc tokenizer không callable.
            ValueError: Nếu thiếu cột, có giá trị thiếu, hoặc label ngoài miền cho phép.
        """
        # --- Input validation ---
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"df must be pd.DataFrame, got {type(df).__name__}")
        
        if not callable(tokenizer):
            raise TypeError("tokenizer must be callable (HuggingFace tokenizer)")
        
        required_cols = ["sentence", "sentiment", "topic"]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Kiểm tra missing values trong sentence
        if df["sentence"].isna().any():
            n_missing = df["sentence"].isna().sum()
            raise ValueError(f"Column 'sentence' contains {n_missing} missing values")
        
        # Kiểm tra missing values trong labels
        for label_col in ["sentiment", "topic"]:
            if df[label_col].isna().any():
                n_missing = df[label_col].isna().sum()
                raise ValueError(f"Column '{label_col}' contains {n_missing} missing values")
        
        # Kiểm tra giá trị sentiment thuộc {0, 1, 2}
        invalid_sentiment = df[~df["sentiment"].isin([0, 1, 2])]
        if len(invalid_sentiment) > 0:
            raise ValueError(f"sentiment must be in {{0, 1, 2}}, found invalid values: {invalid_sentiment['sentiment'].unique()}")
        
        # Kiểm tra giá trị topic thuộc {0, 1, 2, 3}
        invalid_topic = df[~df["topic"].isin([0, 1, 2, 3])]
        if len(invalid_topic) > 0:
            raise ValueError(f"topic must be in {{0, 1, 2, 3}}, found invalid values: {invalid_topic['topic'].unique()}")
        
        # Kiểm tra labels là integer type
        for label_col in ["sentiment", "topic"]:
            if not pd.api.types.is_integer_dtype(df[label_col]):
                raise TypeError(f"Column '{label_col}' must be integer dtype, got {df[label_col].dtype}")
        
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Validate index: hỗ trợ int, numpy.integer, loại bool
        if isinstance(idx, bool):
            raise TypeError(f"Index must be int, got bool")
        if not isinstance(idx, (int, np.integer)):
            raise TypeError(f"Index must be int or numpy.integer, got {type(idx).__name__}")
        idx = int(idx)  # Chuyển numpy.integer về int
        if idx < 0 or idx >= len(self.df):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self.df)}")
        
        row = self.df.iloc[idx]

        # Tokenize bằng PhoBERT tokenizer
        # tokenize_phobert trả về dict: {"input_ids": [...], "attention_mask": [...]}
        encoded = tokenize_phobert(row["sentence"], self.tokenizer)

        sentiment = row["sentiment"]
        topic = row["topic"]

        return (
            torch.tensor(encoded["input_ids"], dtype=torch.long),
            torch.tensor(encoded["attention_mask"], dtype=torch.long),
            torch.tensor(sentiment, dtype=torch.long),
            torch.tensor(topic, dtype=torch.long),
        )