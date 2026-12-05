# # DATA PREPROCESSING — BiLSTM và PhoBERT
# Môn Deep Learning | Phân loại cảm xúc phản hồi sinh viên
# 
# Dựa trên `EDA.ipynb`: Train 11.426, Validation 1.583; nhãn sentiment 0/1/2; topic chỉ dùng phân tích. Giữ cách NFC + khoảng trắng + Underthesea, không bỏ stopwords, dấu câu, tiếng Anh. EDA đề xuất min_freq=2 (2.077 từ, OOV Validation 2,0525%) và max_length=64 cho cả hai mô hình. Các số liệu này sẽ được tính lại sau làm sạch.
# 
# Chính sách: giữ nguyên file nguồn; loại mẫu Train lỗi và nhóm Train xung đột sentiment chưa xác minh (không tự sửa nhãn); giữ Validation/Test nguyên vẹn, dừng nếu có mẫu lỗi hoặc trùng xuyên tập để nhóm quyết định. Near-duplicate chỉ xuất danh sách kiểm tra; không tự xóa. Không tự sửa dấu thanh theo regex vì EDA có nhiều trường hợp khớp nhưng hợp lệ. Chạy lần lượt các cell.

# ## 0. Cài đặt và cấu hình
# Bỏ dấu # nếu môi trường thiếu thư viện. Lần đầu tải tokenizer cần Internet.

# %pip install pandas numpy underthesea transformers torch scikit-learn
from pathlib import Path
import re, unicodedata, json, random, hashlib
from collections import Counter
from importlib.metadata import version
import pandas as pd
import numpy as np
import torch
from underthesea import word_tokenize
from transformers import AutoTokenizer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import TensorDataset, DataLoader
def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)

ROOT = Path(__file__).resolve().parent.parent
PATHS = {s: ROOT / 'data' / s / f'{s}.csv' for s in ['train','validation','test']}
OUT = ROOT / 'data' / 'processed'
MIN_FREQ = 2
BILSTM_MAX_LEN = 64
PHOBERT_MAX_LEN = 64
MODEL_NAME = 'vinai/phobert-base'
SEED = 42
CLASSES = [0,1,2]
BATCH_SIZE = 32
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
for p in PATHS.values():
    if not p.is_file():
        raise FileNotFoundError(f'Kiểm tra đường dẫn: {p}')
assert all(OUT.resolve() not in p.resolve().parents for p in PATHS.values())
source_hashes = {s: hashlib.sha256(p.read_bytes()).hexdigest() for s,p in PATHS.items()}
for folder in ['common','bilstm','phobert','audit']:
    (OUT / folder).mkdir(parents=True, exist_ok=True)

# ## 1. Đọc dữ liệu và kiểm tra schema

raw = {}
for split, path in PATHS.items():
    frame = pd.read_csv(path, encoding='utf-8')
    required = {'sentence','sentiment','topic'}
    if not required.issubset(frame.columns):
        raise ValueError(f'{split}: thiếu cột {required-set(frame.columns)}')
    raw[split] = frame[['sentence','sentiment','topic']].copy()
    raw[split]['source_row'] = np.arange(len(frame))
    print(split, frame.shape)
    display(frame.isna().sum())

# ## 2. Làm sạch chung
# Giữ nguyên hoa/thường như EDA phần 4. Chỉ thay đổi NFC và khoảng trắng; các thay thế chính tả/dấu thanh chỉ dùng bảng từ đã kiểm chứng (mặc định rỗng). Không bỏ emoji, URL, HTML tự động; nếu xuất hiện ở tập khác, ghi vào audit để kiểm tra.

APPROVED_REPLACEMENTS = {}  # ví dụ chỉ thêm sau khi nhóm xác minh

def normalize_for_model(text):
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'\s+', ' ', text).strip()
    for old, new in APPROVED_REPLACEMENTS.items():
        text = re.sub(r'(?<!\w)' + re.escape(old) + r'(?!\w)', lambda _: new, text)
    return unicodedata.normalize('NFC', text)

def duplicate_key(text):
    return normalize_for_model(text).lower()

clean = {}
removed = []
for split, frame in raw.items():
    f = frame.copy()
    f['normalized_text'] = f['sentence'].fillna('').astype(str).apply(normalize_for_model)
    y = pd.to_numeric(f['sentiment'], errors='coerce')
    invalid = f['normalized_text'].eq('') | ~y.isin(CLASSES)
    bad = f.loc[invalid].assign(split=split, reason='empty_text_or_invalid_sentiment')
    bad.to_csv(OUT/'audit'/f'{split}_invalid.csv', index=False)
    if split != 'train' and invalid.any():
        raise ValueError(f'{split}: có {invalid.sum()} mẫu lỗi, xem audit; không tự xóa tập đánh giá')
    removed.append(bad)
    f = f.loc[~invalid].copy()
    f['sentiment'] = y.loc[~invalid].astype(int)
    f['duplicate_key'] = f['normalized_text'].apply(duplicate_key)
    clean[split] = f
    print(split, 'changed:', (f['sentence'] != f['normalized_text']).sum(), 'invalid:', invalid.sum())

# ## 3. Kiểm tra trùng lặp và nhãn
# Chỉ loại ở Train: các câu cùng khóa và cùng sentiment giữ một bản ghi; nhóm xung đột sentiment được cách ly toàn bộ, không đoán nhãn. Topic không phải nhãn dự đoán. Validation/Test không tự xóa.

train = clean['train'].copy()
conflict_keys = train.groupby('duplicate_key')['sentiment'].nunique()
conflict_keys = set(conflict_keys[conflict_keys > 1].index)
mask = train['duplicate_key'].isin(conflict_keys)
conflicts = train.loc[mask].copy()
conflicts.to_csv(OUT/'audit'/'train_conflicts.csv', index=False)
removed.append(conflicts.assign(split='train', reason='conflicting_sentiment'))
train = train.loc[~mask].copy()
dup = train.duplicated(subset=['duplicate_key','sentiment'], keep='first')
removed.append(train.loc[dup].assign(split='train', reason='duplicate_same_sentiment'))
clean['train'] = train.loc[~dup].copy()
pd.concat(removed, ignore_index=True).to_csv(OUT/'audit'/'removed_rows.csv', index=False)
print('Nhóm xung đột:', len(conflict_keys), '| Mẫu cách ly:', len(conflicts), '| Trùng cùng nhãn:', dup.sum())
display(conflicts[['source_row','sentence','sentiment','topic']])

# Kiểm tra trùng xuyên tập trên khóa chuẩn hóa, không dùng nhãn Test để chỉnh mô hình.
from itertools import combinations
cross = []
for a,b in combinations(clean,2):
    keys = set(clean[a]['duplicate_key']) & set(clean[b]['duplicate_key'])
    for key in sorted(keys):
        cross.append({'split_a':a,'split_b':b,'duplicate_key':key})
    print(a,b,'overlap:',len(keys))
cross_df = pd.DataFrame(cross, columns=['split_a','split_b','duplicate_key'])
cross_df.to_csv(OUT/'audit'/'cross_split_duplicates.csv', index=False)
# Nếu có trùng, nhóm phải quyết định cách sửa split trước khi so sánh mô hình.
if len(cross_df):
    raise ValueError('Có trùng xuyên tập. Xem audit/cross_split_duplicates.csv và xử lý split trước khi chạy tiếp.')

# ### 3.1. Near-duplicate (tùy chọn)
# Giống EDA: TF-IDF ký tự 2–4, cosine ≥ 0,90, tối đa 5 hàng xóm. Không xóa tự động vì câu gần giống có thể khác từ phủ định. Chỉ khảo sát Train và xuất danh sách. Có thể chạy lâu.

RUN_NEAR_DUPLICATE = False
if RUN_NEAR_DUPLICATE:
    f = clean['train'].reset_index(drop=True)
    if len(f) >= 2:
        vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2,4))
        X = vectorizer.fit_transform(f['duplicate_key'])
        nn = NearestNeighbors(n_neighbors=min(5,len(f)), metric='cosine', algorithm='brute').fit(X)
        distances, indices = nn.kneighbors(X)
        seen, pairs = set(), []
        for i in range(len(f)):
            for d,j in zip(distances[i],indices[i]):
                a,b = sorted((i,int(j)))
                if a == b or (a,b) in seen or 1-d < .90:
                    continue
                seen.add((a,b))
                pairs.append(dict(row_a=int(f.iloc[a].source_row),row_b=int(f.iloc[b].source_row),sentence_a=f.iloc[a].sentence,sentence_b=f.iloc[b].sentence,sentiment_a=int(f.iloc[a].sentiment),sentiment_b=int(f.iloc[b].sentiment),similarity=float(1-d)))
        pd.DataFrame(pairs).to_csv(OUT/'audit'/'train_near_duplicates.csv',index=False)
        print('Cặp nghi ngờ:',len(pairs))

# ## 4. Tách từ và lưu dữ liệu dùng chung
# Dùng Underthesea đúng như notebook EDA. Nếu đổi sang VnCoreNLP thì phải tính lại OOV, độ phủ và max_length.

def segment(text):
    return [word.replace(' ','_') for word in word_tokenize(text)] if text else []

for split,f in clean.items():
    f = f.reset_index(drop=True)
    f['model_tokens'] = f['normalized_text'].apply(segment)
    if f['model_tokens'].apply(len).eq(0).any():
        raise ValueError(f'{split}: có câu không sinh token')
    f['segmented_text'] = f['model_tokens'].apply(' '.join)
    clean[split] = f
    export = f.drop(columns=['duplicate_key','model_tokens'])
    export.to_csv(OUT/'common'/f'{split}_clean.csv',index=False,encoding='utf-8')
    print(split, len(f))
    display(export.head(3))

# ## 5. BiLSTM: Vocabulary, Integer Encoding, Padding
# Vocabulary chỉ học từ Train. PAD=0, UNK=1. Padding bên phải, lưu lengths để dùng pack_padded_sequence khi huấn luyện BiLSTM.

PAD_ID, UNK_ID = 0, 1
train_freq = Counter(t for seq in clean['train']['model_tokens'] for t in seq)
vocabulary = {'<PAD>':PAD_ID,'<UNK>':UNK_ID}
for word,count in sorted(train_freq.items(), key=lambda x:(-x[1],x[0])):
    if count >= MIN_FREQ and word not in vocabulary:
        vocabulary[word] = len(vocabulary)
with open(OUT/'bilstm'/'vocabulary.json','w',encoding='utf-8') as file:
    json.dump(vocabulary,file,ensure_ascii=False,indent=2)
print('Vocabulary (gồm PAD, UNK):',len(vocabulary))

def encode_bilstm(tokens):
    ids = [vocabulary.get(t,UNK_ID) for t in tokens][:BILSTM_MAX_LEN]
    length = len(ids)
    return ids + [PAD_ID]*(BILSTM_MAX_LEN-length),length

bilstm = {}
for split,f in clean.items():
    encoded = [encode_bilstm(seq) for seq in f['model_tokens']]
    if not encoded: raise ValueError(f'{split} rỗng')
    ids,lengths = zip(*encoded)
    bundle = {'input_ids':torch.tensor(ids,dtype=torch.long),
              'lengths':torch.tensor(lengths,dtype=torch.long),
              'labels':torch.tensor(f['sentiment'].tolist(),dtype=torch.long),
              'source_row':torch.tensor(f['source_row'].tolist(),dtype=torch.long)}
    bilstm[split] = bundle
    torch.save(bundle, OUT/'bilstm'/f'{split}.pt')
    print(split,bundle['input_ids'].shape)

# ## 6. PhoBERT: pretrained tokenizer
# Sử dụng vinai/phobert-base như EDA, không xây từ điển mới. Max length gồm token đặc biệt. Tokenizer tự tạo attention mask và padding đúng ID của mô hình.

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME,use_fast=False)
tokenizer.save_pretrained(OUT/'phobert'/'tokenizer')
phobert = {}
for split,f in clean.items():
    chunks = []
    for start in range(0,len(f),256):
        batch = f['segmented_text'].iloc[start:start+256].tolist()
        chunks.append(tokenizer(batch, padding='max_length', truncation=True,
                                max_length=PHOBERT_MAX_LEN, return_tensors='pt',
                                return_attention_mask=True))
    bundle = {'input_ids':torch.cat([x['input_ids'] for x in chunks]),
              'attention_mask':torch.cat([x['attention_mask'] for x in chunks]),
              'labels':torch.tensor(f['sentiment'].tolist(),dtype=torch.long),
              'source_row':torch.tensor(f['source_row'].tolist(),dtype=torch.long)}
    phobert[split] = bundle
    torch.save(bundle,OUT/'phobert'/f'{split}.pt')
    print(split,bundle['input_ids'].shape)

# ## 7. Class Weight
# Tính lại chỉ từ Train đã làm sạch. Dùng thử Weighted CrossEntropyLoss ở giai đoạn huấn luyện, so sánh với CrossEntropyLoss thường qua Macro F1 trên Validation.

y_train = clean['train']['sentiment'].to_numpy()
if set(y_train) != set(CLASSES):
    raise ValueError('Train thiếu lớp cảm xúc sau khi làm sạch')
weights = compute_class_weight(class_weight='balanced',classes=np.array(CLASSES),y=y_train)
class_weights = torch.tensor(weights,dtype=torch.float32)
torch.save(class_weights,OUT/'class_weights.pt')
display(pd.DataFrame({'sentiment':CLASSES,'count':[int((y_train==i).sum()) for i in CLASSES],'weight':weights}))
# Khi huấn luyện: criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))

# ## 8. Kiểm tra đầu ra và thống kê sau tiền xử lý
# Chỉ dùng Train/Validation để khảo sát OOV, UNK và độ phủ nhằm lựa chọn tham số. Test chỉ kiểm tra cấu trúc, không dùng để điều chỉnh mô hình.

summary = []
for split,f in clean.items():
    b,p = bilstm[split],phobert[split]
    assert b['input_ids'].shape == (len(f),BILSTM_MAX_LEN)
    assert p['input_ids'].shape == (len(f),PHOBERT_MAX_LEN)
    assert torch.equal(b['labels'],p['labels'])
    assert torch.equal(b['source_row'],p['source_row'])
    assert torch.equal(b['lengths'],(b['input_ids']!=PAD_ID).sum(dim=1))
    assert (p['attention_mask'].sum(dim=1)>0).all()
    assert b['input_ids'].min()>=0 and b['input_ids'].max()<len(vocabulary)
    assert p['input_ids'].min()>=0 and p['input_ids'].max()<len(tokenizer)
    row = {'split':split,'before':len(raw[split]),'after':len(f),'removed':len(raw[split])-len(f)}
    if split != 'test':
        words = [w for seq in f['model_tokens'] for w in seq]
        subwords = [tokenizer.convert_tokens_to_ids(tokenizer.tokenize(s)) for s in f['segmented_text']]
        sub_count = sum(map(len,subwords))
        special = tokenizer.num_special_tokens_to_add(pair=False)
        row.update({'bilstm_oov_pct':100*sum(w not in vocabulary for w in words)/len(words),
                    'bilstm_coverage_pct':100*f['model_tokens'].apply(len).le(BILSTM_MAX_LEN).mean(),
                    'phobert_unk_pct':100*sum(ids.count(tokenizer.unk_token_id) for ids in subwords)/sub_count if sub_count else np.nan,
                    'phobert_coverage_pct':100*np.mean([len(ids)+special<=PHOBERT_MAX_LEN for ids in subwords])})
    summary.append(row)
summary_df = pd.DataFrame(summary)
display(summary_df.round(4))
summary_df.to_csv(OUT/'audit'/'preprocessing_summary.csv',index=False)

# ## 9. Lưu cấu hình tái lập thực nghiệm và tạo DataLoader
# DataLoader mẫu để nối sang notebook training. BiLSTM nhận (input_ids, lengths, labels); PhoBERT nhận (input_ids, attention_mask, labels). Chỉ shuffle Train.

config = {'min_freq':MIN_FREQ,'bilstm_max_length':BILSTM_MAX_LEN,'phobert_max_length':PHOBERT_MAX_LEN,
          'vocab_size':len(vocabulary),'pad_id':PAD_ID,'unk_id':UNK_ID,'phobert_model':MODEL_NAME,
          'label_mapping':{'0':'negative','1':'neutral','2':'positive'},'seed':SEED,
          'normalization':'NFC + whitespace; preserve case, punctuation, stopwords, English',
          'approved_replacements':APPROVED_REPLACEMENTS,'segmentation':'underthesea',
          'versions':{p:version(p) for p in ['pandas','numpy','underthesea','transformers','torch','scikit-learn']}}
with open(OUT/'config.json','w',encoding='utf-8') as file:
    json.dump(config,file,ensure_ascii=False,indent=2)

def make_loader(bundle,model,split):
    middle = 'lengths' if model=='bilstm' else 'attention_mask'
    dataset = TensorDataset(bundle['input_ids'],bundle[middle],bundle['labels'])
    return DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=(split=='train'),
                      generator=torch.Generator().manual_seed(SEED),num_workers=0)
bilstm_loaders = {s:make_loader(b,'bilstm',s) for s,b in bilstm.items()}
phobert_loaders = {s:make_loader(b,'phobert',s) for s,b in phobert.items()}
for name,loaders in [('BiLSTM',bilstm_loaders),('PhoBERT',phobert_loaders)]:
    print(name,[tuple(t.shape) for t in next(iter(loaders['train']))])
print('Đã lưu:',OUT)

# ## 10. Kết luận
# Sau khi chạy thành công, dùng `data/processed/audit/preprocessing_summary.csv` để ghi số liệu nhật ký. Không ghi các số liệu EDA cũ như kết quả preprocessing mới. Các file `.pt` sẵn sàng cho training; chưa huấn luyện ở notebook này. Nếu có trùng xuyên tập hoặc mẫu đánh giá lỗi, xử lý theo quyết định của nhóm trước khi chạy tiếp. Near-duplicate xuyên tập chưa được kiểm tra tự động trong phiên bản này.

assert all(hashlib.sha256(p.read_bytes()).hexdigest() == source_hashes[s] for s,p in PATHS.items()), "File nguồn đã thay đổi"
print("Đã xác nhận SHA-256: dữ liệu nguồn không thay đổi.")
