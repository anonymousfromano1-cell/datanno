"""
Avalia os 5 modelos K-Fold do melhor trial ABSA sobre o conjunto de teste.

Estratégia: média dos logits de todos os folds (ensemble) → argmax → BIO decode.

Métricas reportadas (span-level, aspect term string):
    Precision, Recall, F1 — considerando apenas os termos do aspecto
    (sem polaridade, pois o test set não tem labels de polaridade).

Uso:
    python -m bertimbau.eval_absa
    python -m bertimbau.eval_absa --checkpoint-dir bertimbau/checkpoints/trial_3
                                  --test-csv dataset/csv/task1_full_test.csv
"""

import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

import sys
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_HERE))

from base_dir import BASE_DIR
from bertimbau.bio import ABSA_ID2LABEL

MODEL_NAME     = "neuralmind/bert-base-portuguese-cased"
CHECKPOINT_DIR = BASE_DIR / "bertimbau" / "checkpoints" / "trial_3"
TEST_CSV       = BASE_DIR / "dataset" / "csv" / "task1_full_test.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _split_words(text: str):
    tokens, spans = [], []
    for m in re.finditer(r'\S+', text):
        tokens.append(m.group())
        spans.append((m.start(), m.end()))
    return tokens, spans


def _decode_bio_to_spans(tokens: list[str], label_ids: list[int]) -> list[str]:
    """
    Extrai spans a partir de sequência BIO word-level.
    Retorna lista de strings (lowercase, sem duplicatas dentro do mesmo texto).
    """
    spans, current = [], []
    for tok, lid in zip(tokens, label_ids):
        label = ABSA_ID2LABEL.get(lid, "O")
        if label.startswith("B-"):
            if current:
                spans.append(" ".join(current).lower().strip())
            current = [tok]
        elif label.startswith("I-") and current:
            current.append(tok)
        else:
            if current:
                spans.append(" ".join(current).lower().strip())
            current = []
    if current:
        spans.append(" ".join(current).lower().strip())

    # Remove duplicatas preservando ordem
    seen = set()
    unique = []
    for s in spans:
        if s and s not in seen:
            seen.add(s)
            unique.append(s)
    return unique


def _load_fold_models(checkpoint_dir: Path, device: torch.device) -> list:
    models = []
    for fold_dir in sorted(checkpoint_dir.glob("fold_*")):
        ckpts = sorted(fold_dir.glob("checkpoint-*"))
        if not ckpts:
            continue
        ckpt = ckpts[-1]
        m = AutoModelForTokenClassification.from_pretrained(str(ckpt))
        m.to(device)
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def _predict_ensemble(text: str, tokens: list[str], models: list, tokenizer, device: torch.device) -> list[int]:
    """Retorna label_ids word-level pela média dos logits do ensemble."""
    enc = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)

    word_ids = enc.word_ids()
    logits_sum = None

    for model in models:
        out = model(**{k: v for k, v in enc.items() if k != "word_ids"})
        logits = out.logits[0].cpu().float().numpy()  # (seq_len, num_labels)
        logits_sum = logits if logits_sum is None else logits_sum + logits

    avg_logits = logits_sum / len(models)
    pred_ids   = np.argmax(avg_logits, axis=-1)

    # Alinha de volta para word-level (primeiro subword por palavra)
    word_labels = {}
    for i, wid in enumerate(word_ids):
        if wid is not None and wid not in word_labels:
            word_labels[wid] = int(pred_ids[i])

    # Words truncated beyond 512 subwords get label O
    return [word_labels.get(i, 0) for i in range(len(tokens))]


# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------

def evaluate(checkpoint_dir: Path, test_csv: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)
    print(f"Loading models from {checkpoint_dir} …")
    models = _load_fold_models(checkpoint_dir, device)
    print(f"  {len(models)} fold models loaded")

    df = pd.read_csv(test_csv, sep=";", encoding="utf-8")
    df = df.drop_duplicates(subset="texto").reset_index(drop=True)
    df["gold"] = df["aspectos"].apply(
        lambda x: [t.lower().strip() for t in ast.literal_eval(x)]
    )

    tp_total = fp_total = fn_total = 0
    rows = []

    for _, row in df.iterrows():
        tokens, _ = _split_words(row["texto"])
        pred_ids  = _predict_ensemble(row["texto"], tokens, models, tokenizer, device)
        pred_spans = _decode_bio_to_spans(tokens, pred_ids)
        gold_spans = row["gold"]

        tp = len(set(pred_spans) & set(gold_spans))
        fp = len(set(pred_spans) - set(gold_spans))
        fn = len(set(gold_spans) - set(pred_spans))

        tp_total += tp
        fp_total += fp
        fn_total += fn

        rows.append({
            "id":        row["id"],
            "gold":      gold_spans,
            "predicted": pred_spans,
            "tp": tp, "fp": fp, "fn": fn,
        })

    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall    = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    report = {
        "n_texts":   len(df),
        "n_models":  len(models),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "tp": tp_total, "fp": fp_total, "fn": fn_total,
        "per_text":  rows,
    }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR))
    parser.add_argument("--test-csv",       default=str(TEST_CSV))
    parser.add_argument("--output",         default=str(BASE_DIR / "bertimbau" / "eval_absa_results.json"))
    args = parser.parse_args()

    report = evaluate(Path(args.checkpoint_dir), Path(args.test_csv))

    print(f"\n{'='*45}")
    print(f"  ABSA Test Evaluation  ({report['n_texts']} texts, {report['n_models']}-fold ensemble)")
    print(f"{'='*45}")
    print(f"  Precision : {report['precision']:.4f}")
    print(f"  Recall    : {report['recall']:.4f}")
    print(f"  F1        : {report['f1']:.4f}")
    print(f"  TP={report['tp']}  FP={report['fp']}  FN={report['fn']}")
    print(f"{'='*45}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Full report saved to {out}")


if __name__ == "__main__":
    main()
