"""
Nested 3×3-fold CV com 5 Optuna trials para dados LLM com few-shots neutros.
Dados: results/absa/t00_neu_shots/qwen9b/Qwen9B.json
Saída: bertimbau/checkpoints/llm_neu_shots/results.json

Uso:
    python -m bertimbau.train_neu_shots
"""
import json, shutil
import numpy as np
import optuna
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from datasets import Dataset

from base_dir import BASE_DIR
from teste.data import load_llm_data, load_test_data
from teste.bertimbau import train_bertimbau
from teste.utils import preprocess_function

optuna.logging.set_verbosity(optuna.logging.WARNING)

N_OUTER  = 3
N_INNER  = 3
N_TRIALS = 5

NEW_JSON = BASE_DIR / "results/absa/t00_neu_shots/qwen9b/Qwen9B.json"
OUT_DIR  = BASE_DIR / "bertimbau/checkpoints/llm_neu_shots"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def tok(df):
    ds = Dataset.from_pandas(df.reset_index(drop=True))
    return ds.map(preprocess_function, batched=True, remove_columns=ds.column_names)


def inner_cv(tr_df, params, tmp_dir):
    skf = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=0)
    f1s = []
    for i, (tr, val) in enumerate(skf.split(tr_df, tr_df["strat_label"])):
        f1 = train_bertimbau(
            params, tok(tr_df.iloc[tr]), tok(tr_df.iloc[val]),
            output_dir=str(tmp_dir / f"inner_{i}"),
        )
        shutil.rmtree(tmp_dir / f"inner_{i}", ignore_errors=True)
        f1s.append(f1)
    return float(np.mean(f1s))


def main():
    print(f"Loading LLM neu-shots data from {NEW_JSON}...")
    train_df = load_llm_data(json_path=NEW_JSON)
    test_df  = load_test_data()
    print(f"  train={len(train_df)}, test={len(test_df)}")

    outer        = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=42)
    fold_results = []
    best_params_per_fold = []

    for fold_i, (tr_idx, val_idx) in enumerate(outer.split(train_df, train_df["strat_label"])):
        print(f"\n--- Outer fold {fold_i+1}/{N_OUTER} ---")
        tr_df  = train_df.iloc[tr_idx].reset_index(drop=True)
        val_df = train_df.iloc[val_idx].reset_index(drop=True)
        tmp    = OUT_DIR / f"fold_{fold_i}"

        def objective(trial):
            params = {
                "epoch": trial.suggest_int("epoch", 3, 10),
                "lr":    trial.suggest_float("lr", 1e-5, 5e-5, log=True),
                "wd":    trial.suggest_float("wd", 0.0, 0.2),
                "wr":    trial.suggest_float("wr", 0.0, 0.15),
                "bz":    trial.suggest_categorical("bz", [8, 16]),
            }
            return inner_cv(tr_df, params, tmp / "inner")

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=N_TRIALS)
        best = study.best_params
        best_params_per_fold.append(best)
        print(f"  Best params: {best}  inner-CV={study.best_value:.4f}")

        metrics = train_bertimbau(
            best, tok(tr_df), tok(val_df),
            output_dir=str(tmp / "model"),
            return_full=True,
        )
        shutil.rmtree(tmp, ignore_errors=True)

        fold_results.append({"fold": fold_i, "best_params": best,
                             "inner_cv_f1": study.best_value, "val_metrics": metrics})
        print(f"  Val ASPECT-avg: {metrics['ASPECT-avg']:.4f}")

    avgs = [r["val_metrics"]["ASPECT-avg"] for r in fold_results]
    print(f"\nNested CV: {np.mean(avgs):.4f} ± {np.std(avgs):.4f}")

    best_fold    = int(np.argmax(avgs))
    final_params = best_params_per_fold[best_fold]
    print(f"Training final model (params from fold {best_fold})...")
    final_metrics = train_bertimbau(
        final_params, tok(train_df), tok(test_df),
        output_dir=str(OUT_DIR / "final"),
        return_full=True,
    )
    shutil.rmtree(OUT_DIR / "final", ignore_errors=True)

    result = {
        "source": "llm_neu_shots",
        "json_path": str(NEW_JSON),
        "n_train": len(train_df), "n_test": len(test_df),
        "n_outer": N_OUTER, "n_inner": N_INNER, "n_trials": N_TRIALS,
        "fold_results": fold_results,
        "nested_cv_mean": float(np.mean(avgs)),
        "nested_cv_std":  float(np.std(avgs)),
        "final_params": final_params,
        "held_out_metrics": final_metrics,
    }
    path = OUT_DIR / "results.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\nSaved → {path}")
    for k in ["ASPECT-NEU", "ASPECT-POS", "ASPECT-NEG", "ASPECT-avg"]:
        print(f"  {k}: {final_metrics[k]:.4f}")


if __name__ == "__main__":
    main()
