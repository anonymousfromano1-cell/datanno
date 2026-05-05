"""
Anota o dataset ABSA com Qwen9B T=0.0, usando few-shots com exemplos neutros
(definidos em dataset/file.py: 5 POS + 5 NEG + 5 NEU).

Saída: results/absa/t00_neu_shots/qwen9b/Qwen9B.json

Uso:
    python -m models.annotate_absa_with_neu
"""
import re
import json
from functools import partial
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from base_dir import BASE_DIR
from models.utils import models_dict, tag_texto
from models.tuple_schema import schema
from prompt.absa.prompt import CONTEXT, GUIDELINE, FEW_SHOT_EXAMPLES
import pandas as pd

OUT_DIR = BASE_DIR / "results" / "absa" / "t00_neu_shots" / "qwen9b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

client  = OpenAI(base_url="http://localhost:8000/v1", api_key="token")
model_id = models_dict["qwen9B"]["id"]

_dataset = pd.read_csv(BASE_DIR / "dataset/csv/train2024.csv", sep=";")
_unique  = _dataset.drop_duplicates(subset="texto")

pending = [
    (str(row["id"]), {"text": row["texto"], "tagged": tag_texto(row["texto"])})
    for _, row in _unique.iterrows()
]

print(f"Texts to annotate: {len(pending)}  |  Few-shot pairs: {len(FEW_SHOT_EXAMPLES)}")


def annotate_text(user_input):
    idx, entry = user_input
    content = None
    try:
        few_shot_messages = []
        for ex in FEW_SHOT_EXAMPLES:
            few_shot_messages.append({"role": "user",      "content": ex["input"]})
            few_shot_messages.append({"role": "assistant", "content": ex["output"]})

        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": f"{CONTEXT}{GUIDELINE}"},
                *few_shot_messages,
                {"role": "user", "content": entry["tagged"]},
            ],
            max_completion_tokens=2048,
            temperature=0.0,
            presence_penalty=1.5,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                "guided_json": schema,
            },
        )
        content = response.choices[0].message.content
        stripped = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        if stripped.startswith("```"):
            stripped = stripped.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        parsed = json.loads(stripped)
        return idx, {"text": entry["text"], "annotations": parsed["annotations"]}
    except Exception as e:
        return idx, {"error": str(e), "raw_content": content}


out_file = OUT_DIR / "Qwen9B.json"
results  = {}

with ThreadPoolExecutor(max_workers=100) as executor:
    for idx, ann in executor.map(annotate_text, pending):
        results[idx] = ann
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

print(f"Done. Saved → {out_file}")
