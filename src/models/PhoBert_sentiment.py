import torch.nn as nn
from transformers import AutoModel
import sys
from pathlib import Path
DIR_BASE = Path(__file__).parent.resolve()
if str(DIR_BASE) not in sys.path:
    sys.path.insert(0, str(DIR_BASE))
MODEL_PATH = DIR_BASE / "pretrained" / "phobert-base-v2"

class SentimentPhoBert(nn.Module):
    def __init__(self, num_classes=3, dropout = 0.0):
        super().__init__()

        self.phobert = AutoModel.from_pretrained(
            MODEL_PATH
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(768, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.phobert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls_output = outputs.last_hidden_state[:, 0, :]

        cls_output = self.dropout(cls_output)

        logits = self.classifier(cls_output)

        return logits