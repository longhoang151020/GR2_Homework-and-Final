from transformers import AutoTokenizer
from torch.utils.data import Dataset
import torch

MODEL_NAME  = "vinai/phobert-base-v2"
MAX_LEN = 33 


class SentimentPhoBert(Dataset):
    def __init__(self,texts,labels, max_len = MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self,idx):
        text = self.texts[idx]
        label = self.labels[idx]


        encoding = self.tokenizer(
            text,
            truncation = True,
            max_length = self.max_len,
            padding = "max_length",
            return_tensors = 'pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }