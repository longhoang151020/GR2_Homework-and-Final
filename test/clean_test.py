from pathlib import Path
import pandas as pd 
import sys
DIR_BASE = Path(__file__).parent.parent.resolve()
if str(DIR_BASE) not in sys.path:
    sys.path.insert(0, str(DIR_BASE))
from src.preprocessing.clear_data import fix_dup, fix_missing, check_dup, check_label_conflict, de_dup

train = pd.read_csv(DIR_BASE / "data" / "train" / "train.csv")
val = pd.read_csv(DIR_BASE / "data" / "validation" / "validation.csv")
test = pd.read_csv(DIR_BASE / "data" / "test" / "test.csv")



df_dict = {'train': train
           ,'val':val
           ,'test':test}

for key, value in df_dict.items(): 
    df_dict[key] = fix_missing(value)

train, val,test  = fix_dup(df_dict["train"], df_dict["val"], df_dict["test"])

train_cp = train.copy()
train_cp['key'] =train["sentence"].apply(de_dup) 
for df in (train,val,test):
    print(df.head(5))

check_label_conflict(train_cp)
print("kiểm tra lại trùng lập")
check_dup(train,val,test)