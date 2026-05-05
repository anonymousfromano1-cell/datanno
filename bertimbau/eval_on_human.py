"""
Avalia modelos treinados em dados LLM sobre o held-out humano.

Reconstrói o MESMO split usado no treino humano (seed=42, test_size=0.15)
a partir dos dados originais, garantindo avaliação no mesmo conjunto.

Uso:
    python -m bertimbau.eval_on_human absa
    python -m bertimbau.eval_on_human ssa
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from seqeval.metrics import classification_report as seqeval_report
from sklearn.model_selection import train_test_split
from transformers import AutoModelForTokenClassification, AutoTokenizer

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_HERE))

from base_dir import BASE_DIR
from bertimbau.bio import ABSA_ID2LABEL, SSA_ID2LABEL
from bertimbau.handle_data import load_raw_examples, load_original_ssa_dataset
from bertimbau.utils import tokenize_and_align_labels, get_stratify_label

MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
TEST_SIZE  = 0.15
SEED       = 42


def _stratify_keys(examples, tokenizer, min_count=2):
    from collections import Counter
    raw      = [get_stratify_label(tokenize_and_align_labels(ex, tokenizer)["labels"]) for ex in examples]
    counts   = Counter(raw)
    fallback = counts.most_common(1)[0][0]
    return [k if counts[k] >= min_count else fallback for k in raw]


def _human_test_split(task: str, tokenizer):
    """Reconstrói o held-out humano idêntico ao usado no treino original."""
    if task == "absa":
        examples = load_raw_examples("original", original_path=BASE_DIR / "dataset/csv/train2024.csv")
    else:
        examples = load_original_ssa_dataset(BASE_DIR / "dataset/ssa/orig.json")

    keys = _stratify_keys(examples, tokenizer)
    idx  = np.arange(len(examples))
    _, idx_test = train_test_split(idx, test_size=TEST_SIZE, stratify=keys, random_state=SEED)
    test_ex = [examples[i] for i in idx_test]
    print(f"  Human {task.upper()} held-out: {len(test_ex)} examples (from {len(examples)} total)")
    return test_ex


@torch.no_grad()
def _ensemble_predict(examples, tokenizer, models, device, id2label):
    true_seqs, pred_seqs = [], []
    for ex in examples:
        enc = tokenizer(
            ex["tokens"], is_split_into_words=True,
            truncation=True, max_length=512, return_tensors="pt",
        ).to(device)
        word_ids = enc.word_ids()

        logits_sum = None
        for m in models:
            out = m(**{k: v for k, v in enc.items()})
            lg  = out.logits[0].cpu().float().numpy()
            logits_sum = lg if logits_sum is None else logits_sum + lg

        pred_ids  = np.argmax(logits_sum / len(models), axis=-1)
        word_pred = {}
        for i, wid in enumerate(word_ids):
            if wid is not None and wid not in word_pred:
                word_pred[wid] = int(pred_ids[i])

        true_seq, pred_seq = [], []
        for i, gold in enumerate(ex["tags"]):
            true_seq.append(id2label[gold])
            pred_seq.append(id2label[word_pred.get(i, 0)])
        true_seqs.append(true_seq)
        pred_seqs.append(pred_seq)

    return true_seqs, pred_seqs


def evaluate(task: str, checkpoint_dir: Path):
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    id2label  = ABSA_ID2LABEL if task == "absa" else SSA_ID2LABEL
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)

    test_ex = _human_test_split(task, tokenizer)

    # Load ensemble from best surviving trial dir
    trial_dirs = sorted(checkpoint_dir.glob("trial_*"))
    if not trial_dirs:
        raise FileNotFoundError(f"No trial dirs found in {checkpoint_dir}")
    best_dir = trial_dirs[0]
    print(f"  Loading models from {best_dir.name} …")

    models = []
    for fold_dir in sorted(best_dir.glob("fold_*")):
        ckpts = sorted(fold_dir.glob("checkpoint-*"))
        if not ckpts:
            continue
        m = AutoModelForTokenClassification.from_pretrained(str(ckpts[-1]))
        m.to(device).eval()
        models.append(m)
    print(f"  Ensemble: {len(models)} fold models")

    true_seqs, pred_seqs = _ensemble_predict(test_ex, tokenizer, models, device, id2label)
    report = seqeval_report(true_seqs, pred_seqs, output_dict=True, zero_division=0)

    label = "ABSA" if task == "absa" else "SSA"
    width = 55
    print(f"\n{'='*width}")
    print(f"  {label} — LLM model evaluated on HUMAN held-out ({len(test_ex)} examples)")
    print(f"{'='*width}")
    for etype, vals in report.items():
        if isinstance(vals, dict):
            print(f"  {etype:<25} P={vals['precision']:.4f}  R={vals['recall']:.4f}  F1={vals['f1-score']:.4f}")
    print(f"{'='*width}")

    for m in models:
        del m
    torch.cuda.empty_cache()

    class _NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer): return int(obj)
            if isinstance(obj, np.floating): return float(obj)
            if isinstance(obj, np.ndarray):  return obj.tolist()
            return super().default(obj)

    out = checkpoint_dir / "results_on_human_held_out.json"
    with open(out, "w") as f:
        json.dump({"task": task, "n_test": len(test_ex), "test_report": report}, f,
                  indent=2, cls=_NpEncoder)
    print(f"Saved to {out}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["absa", "ssa"])
    parser.add_argument("--checkpoint-dir", default=None,
                        help="Override default checkpoint dir")
    args = parser.parse_args()

    defaults = {
        "absa": BASE_DIR / "bertimbau" / "checkpoints_absa_qwen9b_t0",
        "ssa":  BASE_DIR / "bertimbau" / "checkpoints_ssa_qwen9b_t0",
    }
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else defaults[args.task]
    evaluate(args.task, ckpt_dir)


if __name__ == "__main__":
    main()
