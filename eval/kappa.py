import json
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from base_dir import BASE_DIR

# --- carrega gold ---
df_gold = pd.read_csv(BASE_DIR / "dataset/csv/train2024.csv", sep=";")
# agrupa por texto: {texto -> [(aspect, polarity), ...]}
gold = (
    df_gold.groupby("texto")
    .apply(lambda g: {row["aspect"].lower().strip(): int(row["polarity"]) for _, row in g.iterrows()})
    .to_dict()
)

# --- carrega predições do 32B ---
with open(BASE_DIR / "results/qwen32b/Qwen32B.json", encoding="utf-8") as f:
    pred_data = json.load(f)

# --- alinha por (texto, aspecto) ---
# kappa_intersect: só aspectos que ambos anotaram
# kappa_polarity:  todos os aspectos do gold, pred=0 se não anotou
y_intersect_gold, y_intersect_pred = [], []
y_pol_gold, y_pol_pred = [], []

for entry in pred_data.values():
    if "annotations" not in entry:
        continue
    texto = entry["texto"]
    if texto not in gold:
        continue

    gold_aspects = gold[texto]
    pred_aspects = {
        ann["aspect"].lower().strip(): int(ann["polarity"])
        for ann in entry["annotations"]
    }

    all_aspects = set(gold_aspects) | set(pred_aspects)

    for aspect in all_aspects:
        g = gold_aspects.get(aspect)   # None se gold não anotou
        p = pred_aspects.get(aspect)   # None se pred não anotou

        if g is not None and p is not None:
            y_intersect_gold.append(g)
            y_intersect_pred.append(p)

        if g is not None:              # kappa de polaridade: base = gold
            y_pol_gold.append(g)
            y_pol_pred.append(p if p is not None else 0)

# --- kappa intersecção (polaridade nos aspectos alinhados) ---
kappa_i = cohen_kappa_score(y_intersect_gold, y_intersect_pred)
n_i = len(y_intersect_gold)
match_i = sum(g == p for g, p in zip(y_intersect_gold, y_intersect_pred))

# --- kappa polaridade (gold completo, pred=0 se ausente) ---
kappa_p = cohen_kappa_score(y_pol_gold, y_pol_pred)
n_p = len(y_pol_gold)
match_p = sum(g == p for g, p in zip(y_pol_gold, y_pol_pred))

print("=== Kappa por intersecção (gold ∩ pred) ===")
print(f"  Aspectos alinhados:   {n_i}")
print(f"  Concordância exata:   {match_i} ({match_i/n_i:.1%})")
print(f"  Cohen's Kappa:        {kappa_i:.4f}")

print()
print("=== Kappa de polaridade (todos os gold, pred=0 se ausente) ===")
print(f"  Total aspectos gold:  {n_p}")
print(f"  Concordância exata:   {match_p} ({match_p/n_p:.1%})")
print(f"  Cohen's Kappa:        {kappa_p:.4f}")
