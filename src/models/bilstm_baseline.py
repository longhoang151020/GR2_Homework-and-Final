import torch
import torch.nn as nn 
import wandb
import tqdm 
import pandas as pd 
from collections import Counter
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, f1_score 


DEVICE  =  torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"ĐANG DÙNG {DEVICE} ĐỂ CHẠY")

wandb.init(
    project = "sentiment_predict",
    name = "chạy baseline với dữ liệu gốc ko đổi slide và code",
    config= {"learning_rate":2e-3, "epochs": 10, "batch_size": 64,"architecture": "LSTM"},
)

df = pd.read_csv("/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/data/train/train.csv")
val = pd.read_csv("/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/data/validation/validation.csv")


PAD,UNK = 0,1

counter = Counter()

for text in df["sentence"]:
    for w in str(text).lower().split():
        counter[w] += 1

vocab = {"<pad>": PAD, "<unk>": UNK}

for w in counter:
    vocab[w] = len(vocab)

MAX_LEN = 30



def encode(text):
    ids = [vocab.get(w, UNK) for w in str(text).lower().split()][:MAX_LEN]
    length = max(len(ids), 1)   # tránh độ dài 0 làm pack_padded_sequence báo lỗi
    ids += [PAD] * (MAX_LEN - len(ids))
    return ids, length


def to_tensors(dataframe, text_col="sentence", label_col="sentiment"):
    ids, lengths = zip(*[encode(t) for t in dataframe[text_col]])
    labels = dataframe[label_col].tolist()
    return (torch.tensor(ids), torch.tensor(lengths), torch.tensor(labels))


train_loader = DataLoader(TensorDataset(*to_tensors(df)), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(*to_tensors(val)), batch_size=256)



class TextLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_size=64, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embed_dim, hidden_size, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x, lengths):
        emb = self.embedding(x)
        # pack để LSTM bỏ qua phần padding
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        h = torch.cat([h[-2], h[-1]], dim=1)  # nối hidden cuối của 2 chiều
        return self.fc(self.dropout(h))


model = TextLSTM(len(vocab),num_classes=3).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
def evaluate(loader):
    model.eval()
    val_pre, val_target = [],[]
    correct = total = 0
    total_loss = 0
    with torch.no_grad():
        for x, lengths, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x, lengths).argmax(dim=1)
            val_pre.extend(pred.cpu().numpy())
            val_target.extend(y.cpu().numpy())
            correct += (pred == y).sum().item()
            total += len(y)
            logits = model(x,lengths)
            loss = criterion(logits,y)
            total_loss += loss.item() * len(y)

            accuracy = correct / total
            macro_f1 = f1_score(val_target, val_pre, average='macro')
        avg_val_loss = total_loss / len(y)
    return accuracy, macro_f1,val_pre,val_target,avg_val_loss


for epoch in range(0, 10):
    model.train()
    total_loss = 0.0
    for x, lengths, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x, lengths), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
    acc, macro_f1,val_pre,val_target, avg_val_loss= evaluate(test_loader)
    avg_train_loss = round(total_loss / len(df),3)
    avg_val_loss =round(avg_val_loss,3)
    print(f"Epoch {epoch + 1} / 10 | loss {avg_train_loss} "
        f"| test acc {acc:.4f}"
        f"| macro-F1 {macro_f1:.4f}"
        f"| avg_train_loss {avg_train_loss}"
        f"| avg_val_loss {avg_val_loss}")
    wandb.log({"epoch": epoch,"avg_train_loss": avg_train_loss  , "avg_val_loss": avg_val_loss, "val_macro_F1": macro_f1})
report = classification_report(val_target, val_pre, digits=4, output_dict= True) 
report_df = pd.DataFrame(report).transpose()
wandb.log({"classification_report": report_df})
wandb.finish()
print("\n=== BÁO CÁO ĐÁNH GIÁ CHI TIẾT ===")
print(classification_report(val_target, val_pre, digits=4))