import json
import pandas as pd
from base_dir import BASE_DIR

with open(BASE_DIR / "dataset/ssa/few_shot.json", "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame.from_dict(data, orient="index")
print(len(df))