import pandas as pd
from base_dir import BASE_DIR

data_path = BASE_DIR / "dataset/csv"

# train2024.csv: 4828 linhas, uma por (texto, aspecto)
# o mesmo texto aparece múltiplas vezes com aspectos diferentes
df = pd.read_csv(data_path.joinpath("train2024.csv"), sep=";")

# few_shot: 5 positivos + 5 negativos, removidos do df principal
few_shot_samples = pd.concat([
    df[df['polarity'] ==  1].sample(n=5, random_state=42),
    df[df['polarity'] == -1].sample(n=5, random_state=42),
])

# remove few_shot e deduplica por texto: 4818 -> 1320 reviews únicas
df = df.drop(index=few_shot_samples.index).drop_duplicates(subset="texto").sample(frac=1, random_state=42)
few_shot_samples = few_shot_samples.sample(frac=1, random_state=42)



