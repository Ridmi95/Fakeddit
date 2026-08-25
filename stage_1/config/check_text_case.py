import sys
sys.path.insert(0, "config")
import config as C
import pandas as pd

df = pd.read_parquet(C.FAKEDDIT_CLEAN)
print(df['text'].head(15).tolist())