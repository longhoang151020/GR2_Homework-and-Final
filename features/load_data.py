
import pandas as pd
from pathlib import Path


DIR_BASE = Path(__file__).parents[1].resolve()
DATA_DIR = DIR_BASE / "data" / "processed"
print(DATA_DIR)
def load_data():

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    return train, val, test
