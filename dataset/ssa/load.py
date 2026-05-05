import json
from base_dir import BASE_DIR

ssa_path = BASE_DIR / "dataset/ssa/tagged_dataset.json"

with open(ssa_path) as f:
    raw = json.load(f)


def split_by_periods(tags: dict) -> list[dict]:
    """
    Recebe o dict de tags {str_idx: token} e retorna uma lista de sentenças.
    Cada sentença é um dict {str_idx: token} com os tokens até o ponto (inclusive).
    """
    sentences = []
    current = {}

    for idx, token in tags.items():
        current[idx] = token
        if token == ".":
            sentences.append(current)
            current = {}

    if current:
        sentences.append(current)

    return sentences


dataset = []
for ex_id, entry in raw.items():
    sentences = split_by_periods(entry["tags"])
    dataset.append({
        "id":        ex_id,
        "text":      entry["text"],
        "tags":      entry["tags"],
        "sentences": sentences,
    })
