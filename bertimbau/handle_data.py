"""
Carregamento e preparação dos datasets para treinamento do BERTimbau.

Lógica de BIO tagging (aspecto vira EXP com polaridade):
    polarity =  1  →  B-EXP-POS / I-EXP-POS
    polarity = -1  →  B-EXP-NEG / I-EXP-NEG
    polarity =  0  →  B-ASPECT  / I-ASPECT

Dois modos de dados:
  - 'original': train2024.csv  (id, texto, aspect, polarity, start_position, end_position)
  - 'llm'     : JSON de anotações geradas por LLM
                {"ex_id": {"annotations": [...], "tags": {"0": "word", ...}}}
"""

import ast
import re
import json
from collections import Counter
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from bio import ABSA_LABEL2ID, ABSA_POLARITY_TO_TAGS, SSA_LABEL2ID, SSA_POLARITY_TO_TAGS, SSA_TERM_TO_TAGS
from utils import tokenize_and_align_labels, get_stratify_label


# ---------------------------------------------------------------------------
# Utilitário: tokenização word-level preservando offsets de caractere
# ---------------------------------------------------------------------------

def _split_words(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Divide texto em palavras e retorna (tokens, [(char_start, char_end), ...])."""
    tokens, spans = [], []
    for m in re.finditer(r'\S+', text):
        tokens.append(m.group())
        spans.append((m.start(), m.end()))
    return tokens, spans


def _char_span_to_token_indices(
    char_start: int,
    char_end: int,
    word_spans: list[tuple[int, int]],
) -> list[int]:
    """Retorna índices das palavras que se sobrepõem ao intervalo de caracteres."""
    indices = []
    for i, (ws, we) in enumerate(word_spans):
        if not (we <= char_start or ws >= char_end):
            indices.append(i)
    return indices


# ---------------------------------------------------------------------------
# Conversão de uma review em exemplo BIO
# ---------------------------------------------------------------------------

def _review_to_example(text: str, aspects: list[dict]) -> dict:
    """
    Converte texto + lista de anotações de aspecto em exemplo BIO word-level.
        aspects = [{"start": int, "end": int, "polarity": int}, ...]
    Retorna {"tokens": [...], "tags": [int, ...]}.
    """
    tokens, word_spans = _split_words(text)
    bio = [ABSA_LABEL2ID["O"]] * len(tokens)

    for ann in aspects:
        b_tag, i_tag = ABSA_POLARITY_TO_TAGS[ann["polarity"]]
        indices = _char_span_to_token_indices(ann["start"], ann["end"], word_spans)
        for j, idx in enumerate(indices):
            bio[idx] = ABSA_LABEL2ID[b_tag] if j == 0 else ABSA_LABEL2ID[i_tag]

    return {"tokens": tokens, "tags": bio}


# ---------------------------------------------------------------------------
# Chave de estratificação a partir de tags word-level (antes da tokenização)
# ---------------------------------------------------------------------------

def _stratify_key(tags: list[int]) -> int:
    """
    Retorna o label não-O mais raro presente no exemplo,
    para preservar classes minoritárias no split estratificado.
    Se não houver nenhum label anotado, retorna 0 (O).
    """
    non_o = [t for t in tags if t != 0]
    if not non_o:
        return 0
    counts = Counter(non_o)
    return min(counts, key=counts.get)


# ---------------------------------------------------------------------------
# Split estratificado por exemplo (sem vazamento)
# ---------------------------------------------------------------------------

def split_examples(
    examples: list[dict],
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Divide a lista de exemplos (um por review) em treino/validação/teste
    de forma estratificada pela classe minoritária de cada exemplo.

    Cada exemplo é uma review inteira — nenhuma review aparece em mais de
    um split, evitando vazamento de dados.

    Retorna (train_examples, val_examples, test_examples).
    """
    keys = [_stratify_key(ex["tags"]) for ex in examples]

    # 1ª divisão: separa teste
    idx = np.arange(len(examples))
    idx_trainval, idx_test = train_test_split(
        idx, test_size=test_size, stratify=keys, random_state=seed
    )

    # 2ª divisão: separa validação do restante
    keys_trainval = [keys[i] for i in idx_trainval]
    val_ratio = val_size / (1.0 - test_size)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=val_ratio, stratify=keys_trainval, random_state=seed
    )

    train_ex = [examples[i] for i in idx_train]
    val_ex   = [examples[i] for i in idx_val]
    test_ex  = [examples[i] for i in idx_test]

    return train_ex, val_ex, test_ex


# ---------------------------------------------------------------------------
# Dataset original: train2024.csv
# ---------------------------------------------------------------------------

def load_original_dataset(csv_path: Union[str, Path]) -> list[dict]:
    """
    Carrega train2024.csv e agrupa as anotações por review.
    Cada elemento da lista retornada é UMA review completa.
    Retorna lista de {"tokens": [...], "tags": [int, ...]}.
    """
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8")

    grouped = (
        df.groupby("texto", sort=False)
        .apply(
            lambda g: [
                {"start": row.start_position, "end": row.end_position, "polarity": row.polarity}
                for _, row in g.iterrows()
            ],
            include_groups=False,
        )
        .reset_index()
    )
    grouped.columns = ["texto", "aspects"]

    return [
        _review_to_example(row["texto"], row["aspects"])
        for _, row in grouped.iterrows()
    ]


# ---------------------------------------------------------------------------
# Dataset gerado pelo Qwen/LLM no formato t0
# (tags como string Python-dict, annotations com start_tag/end_tag inteiros)
# ---------------------------------------------------------------------------

def load_llm_t0_dataset(json_path: Union[str, Path]) -> list[dict]:
    """
    Carrega JSON no formato t0 (e.g. results/t0/qwen9b/Qwen9B.json).

    Formato:
        {
          "id": {
            "texto": "...",
            "tags":  "{0: 'word', 1: 'word', ...}",   ← string Python dict
            "annotations": [
              {"aspect": "...", "polarity": 1|-1|0,
               "start_tag": int, "end_tag": int}       ← range inclusivo
            ]
          }
        }

    Items com chave 'error' (LLM falhou) são silenciosamente ignorados.
    Retorna lista de {"tokens": [...], "tags": [int, ...]}.
    """
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)

    examples = []
    for item in raw.values():
        if "error" in item or "annotations" not in item:
            continue

        if "tags" in item:
            tags_dict = ast.literal_eval(item["tags"])
        else:
            text = item.get("text", item.get("texto", ""))
            tags_dict = {i: m.group() for i, m in enumerate(re.finditer(r'\S+', text))}
        n      = len(tags_dict)
        tokens = [tags_dict[i] for i in range(n)]
        bio    = [ABSA_LABEL2ID["O"]] * n

        for ann in item["annotations"]:
            polarity = ann.get("polarity", 0)
            if polarity not in ABSA_POLARITY_TO_TAGS:
                continue
            start = ann.get("start_tag")
            end   = ann.get("end_tag")
            if start is None or end is None:
                continue

            b_tag, i_tag = ABSA_POLARITY_TO_TAGS[polarity]

            for j, pos in enumerate(range(start, end + 1)):
                if 0 <= pos < n:
                    bio[pos] = ABSA_LABEL2ID[b_tag] if j == 0 else ABSA_LABEL2ID[i_tag]

        examples.append({"tokens": tokens, "tags": bio})

    return examples


# ---------------------------------------------------------------------------
# Dataset gerado por LLM
# ---------------------------------------------------------------------------

def load_llm_dataset(json_path: Union[str, Path]) -> list[dict]:
    """
    Carrega JSON de anotações SSA geradas por LLM.

    Formato esperado:
        {
          "ex_id": {
            "annotations": [
              {
                "holder":    {"term": "...", "tags": [idx, ...]},
                "aspect":    {"term": "...", "tags": [idx, ...]},
                "sentiment": {"term": "...", "tags": [idx, ...]},
                "polarity":  "POS" | "NEG" | "NEU"
              }
            ],
            "tags": {"0": "palavra", "1": "palavra", ...}
          }
        }

    Retorna lista de {"tokens": [...], "tags": [int, ...]}.
    """
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)

    examples = []
    for item in raw.values():
        if "error" in item or "annotations" not in item:
            continue

        tags_dict = item.get("tags", {})
        n      = len(tags_dict)
        tokens = [tags_dict[str(i)] for i in range(n)]
        bio    = [SSA_LABEL2ID["O"]] * n

        for ann in item.get("annotations", []):
            polarity = ann.get("polarity", "")
            if polarity not in SSA_POLARITY_TO_TAGS:
                continue

            def _apply_term(field: str, b_tag: str, i_tag: str) -> None:
                field_val = ann.get(field, {})
                if isinstance(field_val, str):
                    return
                positions = field_val.get("tags", [])
                if isinstance(positions, int):
                    positions = [positions]
                for j, pos in enumerate(sorted(positions)):
                    if 0 <= pos < n:
                        bio[pos] = SSA_LABEL2ID[b_tag] if j == 0 else SSA_LABEL2ID[i_tag]

            _apply_term("holder",    *SSA_TERM_TO_TAGS["holder"])
            _apply_term("aspect",    *SSA_TERM_TO_TAGS["aspect"])
            _apply_term("sentiment", *SSA_POLARITY_TO_TAGS[polarity])

        examples.append({"tokens": tokens, "tags": bio})

    return examples


# ---------------------------------------------------------------------------
# Dataset original SSA: orig.json  (char-level spans)
# ---------------------------------------------------------------------------

def _ssa_review_to_example(text: str, annotations: list[dict]) -> dict:
    """
    Converte texto + lista de anotações SSA (char-level) em exemplo BIO word-level.

    Cada anotação tem:
        holder    → {"term": ..., "location": [char_start, char_end]}  (ou [] se null)
        aspect    → {"term": ..., "location": [char_start, char_end]}
        sentiment → {"term": ..., "location": [char_start, char_end]}
        polarity  → "POS" | "NEG" | "NEU"
    """
    tokens, word_spans = _split_words(text)
    bio = [SSA_LABEL2ID["O"]] * len(tokens)

    for ann in annotations:
        polarity = ann.get("polarity", "")
        if polarity not in SSA_POLARITY_TO_TAGS:
            continue

        def _apply(field: str, b_tag: str, i_tag: str) -> None:
            loc = ann.get(field, {}).get("location", [])
            if not loc or len(loc) < 2:
                return
            char_start, char_end = loc[0], loc[1]
            indices = _char_span_to_token_indices(char_start, char_end, word_spans)
            for j, idx in enumerate(indices):
                bio[idx] = SSA_LABEL2ID[b_tag] if j == 0 else SSA_LABEL2ID[i_tag]

        _apply("holder",    *SSA_TERM_TO_TAGS["holder"])
        _apply("aspect",    *SSA_TERM_TO_TAGS["aspect"])
        _apply("sentiment", *SSA_POLARITY_TO_TAGS[polarity])

    return {"tokens": tokens, "tags": bio}


def load_original_ssa_dataset(json_path: Union[str, Path]) -> list[dict]:
    """
    Carrega orig.json (anotações humanas SSA com spans de caractere).

    Formato:
        {
          "ex_id": {
            "text": "...",
            "annotations": [
              {
                "holder":    {"term": "...", "location": [int, int]},
                "aspect":    {"term": "...", "location": [int, int]},
                "sentiment": {"term": "...", "location": [int, int], "type": "explicit"},
                "polarity":  "POS" | "NEG" | "NEU"
              }
            ]
          }
        }

    Retorna lista de {"tokens": [...], "tags": [int, ...]}.
    """
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)

    return [
        _ssa_review_to_example(item["text"], item.get("annotations", []))
        for item in raw.values()
        if "text" in item
    ]


# ---------------------------------------------------------------------------
# Conversão de exemplos word-level em DataFrame subword (pronto para Trainer)
# ---------------------------------------------------------------------------

def make_dataframe(examples: list[dict], tokenizer) -> pd.DataFrame:
    """
    Tokeniza exemplos, alinha labels word→subword e retorna DataFrame com:
        input_ids, attention_mask, [token_type_ids], labels, stratify_label
    """
    rows = []
    for ex in examples:
        tokenized = tokenize_and_align_labels(ex, tokenizer)
        row = {
            "input_ids":      tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "labels":         tokenized["labels"],
        }
        if "token_type_ids" in tokenized:
            row["token_type_ids"] = tokenized["token_type_ids"]
        row["stratify_label"] = get_stratify_label(tokenized["labels"])
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ponto de entrada: carrega exemplos brutos (sem tokenização)
# ---------------------------------------------------------------------------

LLM_LOADERS = {
    "t0":    load_llm_t0_dataset,   # formato start_tag/end_tag com tags como string Python
    "annotations": load_llm_dataset, # formato tags:{str_idx: word} + annotations com .tags=[idx]
}


def load_raw_examples(
    dataset_type: str,
    original_path: Union[str, Path, None] = None,
    llm_paths: Union[list, None] = None,
    llm_format: str = "t0",
) -> list[dict]:
    """
    Carrega exemplos word-level (sem tokenização BERT) conforme o tipo:
        'original'  → train2024.csv
        'llm'       → JSON(s) gerados por LLM
        'combined'  → original + LLM concatenados

    llm_format: 't0' (padrão) ou 'annotations'

    Retorna lista de {"tokens": [...], "tags": [int, ...]}.
    Cada elemento é UMA review — use split_examples() antes de tokenizar.
    """
    loader = LLM_LOADERS.get(llm_format)
    if loader is None:
        raise ValueError(f"llm_format desconhecido: {llm_format!r}. Use: {list(LLM_LOADERS)}")

    examples = []

    if dataset_type in ("original", "combined"):
        if original_path is None:
            raise ValueError("original_path necessário para 'original'/'combined'")
        examples += load_original_dataset(original_path)

    if dataset_type in ("llm", "combined"):
        if not llm_paths:
            raise ValueError("llm_paths necessário para 'llm'/'combined'")
        for p in llm_paths:
            examples += loader(p)

    if not examples:
        raise ValueError(f"Nenhum exemplo carregado para dataset_type='{dataset_type}'")

    return examples
