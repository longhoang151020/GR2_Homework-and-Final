import torch
from torch.utils.data import Dataset

class SentimentBilstm(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        # Chuyển từ thành ID
        tokens = text.split()

        input_ids = [
            self.vocab.get(token, self.vocab["<UNK>"])
            for token in tokens
        ]

        # Truncation
        input_ids = input_ids[:self.max_len]

        # Padding
        input_ids += [self.vocab["<PAD>"]] * (
            self.max_len - len(input_ids)
        )

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long)
        }