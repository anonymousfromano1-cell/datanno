from typing import Any


def tokenize_and_align_labels(example: dict, tokenizer) -> dict:
    """
    Tokeniza um exemplo word-level e alinha os labels word→subword.

    - Subwords que não são o primeiro token de uma palavra recebem label -100 (ignorado pela loss).
    - Tokens especiais [CLS] e [SEP] recebem label -100.
    """
    tokenized = tokenizer(
        example["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=512,
    )

    word_ids = tokenized.word_ids()
    labels = []
    prev_word_id = None
    for wid in word_ids:
        if wid is None:
            labels.append(-100)
        elif wid != prev_word_id:
            labels.append(example["tags"][wid])
        else:
            labels.append(-100)
        prev_word_id = wid

    tokenized["labels"] = labels
    return tokenized


def get_stratify_label(labels: list[int]) -> int:
    """Retorna o label não-especial mais frequente para estratificação."""
    valid = [l for l in labels if l >= 0]
    non_o = [l for l in valid if l != 0]
    if not non_o:
        return 0
    from collections import Counter
    return Counter(non_o).most_common(1)[0][0]
