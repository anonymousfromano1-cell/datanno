"""
python -m bertimbau.train_ssa --orig dataset/ssa/orig.json
python -m bertimbau.train_ssa --dataset llm --llm results/ssa/t00/qwen9b/Qwen9B.json
"""
import argparse, json, shutil, sys
from collections import Counter
from pathlib import Path

import numpy as np
import optuna
import torch
from seqeval.metrics import classification_report as seqeval_report
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Dataset
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification, Trainer, TrainingArguments)

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

from base_dir import BASE_DIR
from bertimbau.bio import SSA_ID2LABEL, SSA_LABEL2ID
from bertimbau.handle_data import load_original_ssa_dataset, load_llm_dataset
from bertimbau.utils import tokenize_and_align_labels, get_stratify_label

MODEL_NAME   = "neuralmind/bert-base-portuguese-cased"
N_SPLITS     = 5
N_TRIALS     = 10
OUTPUT_DIR   = BASE_DIR / "bertimbau" / "checkpoints_ssa"
SSA_ENTITIES = ["ASPECT", "HOLDER", "EXPRESSION-POS", "EXPRESSION-NEG", "EXPRESSION-NEU"]


class TokenTagDataset(Dataset):
    def __init__(self, data): self.data = data
    def __len__(self):        return len(self.data)
    def __getitem__(self, i): return {k: torch.tensor(v) for k, v in self.data[i].items() if k != "stratify_label"}


def _encode(examples, tokenizer):
    rows = []
    for ex in examples:
        enc = tokenize_and_align_labels(ex, tokenizer)
        row = {k: enc[k] for k in ("input_ids", "attention_mask", "labels")}
        if "token_type_ids" in enc:
            row["token_type_ids"] = enc["token_type_ids"]
        row["stratify_label"] = get_stratify_label(enc["labels"])
        rows.append(row)
    return rows


_SSA_PRIORITY = [
    {9, 10},   # EXPRESSION-NEU  (mais raro)
    {3, 4},    # HOLDER
    {7, 8},    # EXPRESSION-NEG
    {5, 6},    # EXPRESSION-POS
    {1, 2},    # ASPECT
]

def _ssa_stratum(labels: list[int]) -> str:
    label_set = set(labels)
    for ids in _SSA_PRIORITY:
        if label_set & ids:
            return SSA_ID2LABEL[min(ids)]
    return "O"

def _stratify_keys(examples, tokenizer, min_count=2):
    raw    = [_ssa_stratum(tokenize_and_align_labels(ex, tokenizer)["labels"]) for ex in examples]
    counts = Counter(raw)
    fb     = counts.most_common(1)[0][0]
    return [k if counts[k] >= min_count else fb for k in raw]


def _compute_metrics(p):
    preds = np.argmax(p.predictions, axis=2)
    true_seqs, pred_seqs = [], []
    for pred_row, label_row in zip(preds, p.label_ids):
        ts, ps = [], []
        for pid, lid in zip(pred_row, label_row):
            if lid != -100:
                ts.append(SSA_ID2LABEL[lid]); ps.append(SSA_ID2LABEL[pid])
        true_seqs.append(ts); pred_seqs.append(ps)
    report   = seqeval_report(true_seqs, pred_seqs, output_dict=True, zero_division=0)
    per_type = {e: report.get(e, {}).get("f1-score", 0.0) for e in SSA_ENTITIES}
    return {"macro_f1": float(np.mean(list(per_type.values()))),
            **{f"f1_{e.lower().replace('-','_')}": f for e, f in per_type.items()}}


def run_kfold(trainval, tokenizer, lr, batch, epochs, wd, trial_idx):
    keys = _stratify_keys(trainval, tokenizer, min_count=N_SPLITS)
    f1s  = []
    for fold, (tr, va) in enumerate(StratifiedKFold(N_SPLITS, shuffle=True, random_state=42).split(trainval, keys)):
        model = AutoModelForTokenClassification.from_pretrained(
            MODEL_NAME, num_labels=len(SSA_ID2LABEL),
            id2label=SSA_ID2LABEL, label2id=SSA_LABEL2ID, ignore_mismatched_sizes=True)
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(OUTPUT_DIR / f"trial_{trial_idx}" / f"fold_{fold}"),
                learning_rate=lr, per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
                num_train_epochs=epochs, weight_decay=wd, warmup_steps=100,
                eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                metric_for_best_model="macro_f1", greater_is_better=True,
                fp16=torch.cuda.is_available(), report_to="none", save_total_limit=1, logging_steps=50,
            ),
            train_dataset=TokenTagDataset(_encode([trainval[i] for i in tr], tokenizer)),
            eval_dataset=TokenTagDataset(_encode([trainval[i] for i in va], tokenizer)),
            data_collator=DataCollatorForTokenClassification(tokenizer),
            compute_metrics=_compute_metrics,
            processing_class=tokenizer,
        )
        trainer.train()
        f1s.append(trainer.evaluate()["eval_macro_f1"])
        del model, trainer; torch.cuda.empty_cache()
    return float(np.mean(f1s))


def _prune_bad_trials(study, _trial):
    if len(study.trials) < 2:
        return
    best = study.best_trial.number
    for t in study.trials:
        if t.number != best and t.state == optuna.trial.TrialState.COMPLETE:
            shutil.rmtree(OUTPUT_DIR / f"trial_{t.number}", ignore_errors=True)


@torch.no_grad()
def evaluate_on_test(test_ex, tokenizer, best_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for fold_dir in sorted(best_dir.glob("fold_*")):
        ckpts = sorted(fold_dir.glob("checkpoint-*"))
        if ckpts:
            models.append(AutoModelForTokenClassification.from_pretrained(str(ckpts[-1])).to(device).eval())
    print(f"  Ensemble: {len(models)} models")

    true_seqs, pred_seqs = [], []
    for ex in test_ex:
        enc      = tokenizer(ex["tokens"], is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        word_ids = enc.word_ids()
        lg_sum   = sum(m(**dict(enc.items())).logits[0].cpu().float().numpy() for m in models)
        pred_ids = np.argmax(lg_sum / len(models), axis=-1)
        wp = {}
        for i, wid in enumerate(word_ids):
            if wid is not None and wid not in wp:
                wp[wid] = int(pred_ids[i])
        true_seqs.append([SSA_ID2LABEL[g]          for g in ex["tags"]])
        pred_seqs.append([SSA_ID2LABEL[wp.get(i,0)] for i in range(len(ex["tags"]))])

    for m in models: del m
    torch.cuda.empty_cache()
    return seqeval_report(true_seqs, pred_seqs, output_dict=True, zero_division=0)


def main():
    global N_SPLITS, N_TRIALS, OUTPUT_DIR

    p = argparse.ArgumentParser()
    p.add_argument("--dataset",    choices=["original", "llm", "combined"], default="original")
    p.add_argument("--orig",       default=str(BASE_DIR / "dataset/ssa/orig.json"))
    p.add_argument("--llm",        nargs="*", default=None)
    p.add_argument("--test-orig",  default=None, help="path to human orig.json used as held-out test")
    p.add_argument("--trials",     type=int, default=N_TRIALS)
    p.add_argument("--folds",      type=int, default=N_SPLITS)
    p.add_argument("--test-size",  type=float, default=0.15)
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = p.parse_args()

    N_SPLITS = args.folds; N_TRIALS = args.trials; OUTPUT_DIR = Path(args.output_dir)

    examples = []
    if args.dataset in ("original", "combined"):
        examples += load_original_ssa_dataset(args.orig)
    if args.dataset in ("llm", "combined"):
        for path in (args.llm or []):
            examples += load_llm_dataset(path)
    print(f"{len(examples)} examples loaded")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)

    if args.test_orig:
        trainval = examples
        test_ex  = load_original_ssa_dataset(args.test_orig)
        print(f"  trainval={len(trainval)}  test={len(test_ex)} (humano externo)")
    else:
        keys              = _stratify_keys(examples, tokenizer)
        idx_tv, idx_te    = train_test_split(np.arange(len(examples)), test_size=args.test_size, stratify=keys, random_state=42)
        trainval, test_ex = [examples[i] for i in idx_tv], [examples[i] for i in idx_te]
        print(f"  trainval={len(trainval)}  test={len(test_ex)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="maximize", study_name="ssa-bertimbau",
                                storage=f"sqlite:///{OUTPUT_DIR}/optuna.db", load_if_exists=True)
    study.optimize(lambda trial: run_kfold(trainval, tokenizer,
                                           lr=trial.suggest_float("lr", 1e-5, 5e-5, log=True),
                                           batch=trial.suggest_categorical("batch", [8, 16]),
                                           epochs=trial.suggest_int("epochs", 3, 6),
                                           wd=trial.suggest_float("wd", 0.0, 0.1),
                                           trial_idx=trial.number),
                   n_trials=N_TRIALS, callbacks=[_prune_bad_trials])

    best     = study.best_trial
    best_dir = OUTPUT_DIR / f"trial_{best.number}"
    print(f"\nBest trial: Macro-F1={best.value:.4f}  {best.params}")

    report = evaluate_on_test(test_ex, tokenizer, best_dir)
    print(f"\n{'='*55}\n  SSA Test ({len(test_ex)} examples)\n{'='*55}")
    for k, v in report.items():
        if isinstance(v, dict):
            print(f"  {k:<25} P={v['precision']:.4f}  R={v['recall']:.4f}  F1={v['f1-score']:.4f}")
    print("=" * 55)

    out = OUTPUT_DIR / "results.json"
    json.dump({"best_val_macro_f1": best.value, "best_params": best.params,
               "n_trainval": len(trainval), "n_test": len(test_ex), "test_report": report},
              open(out, "w"), indent=2,
              default=lambda o: int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else o.tolist())
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
