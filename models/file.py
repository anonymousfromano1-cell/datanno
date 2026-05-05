import re
import json
import argparse
from openai import OpenAI
from functools import partial
from concurrent.futures import ThreadPoolExecutor
from prompt.absa.prompt import CONTEXT, GUIDELINE, FEW_SHOT_EXAMPLES

from models.utils import models_dict, tag_texto
from models.tuple_schema import schema
from base_dir import BASE_DIR
import pandas as pd

save_path = BASE_DIR / "results"
client = OpenAI(base_url="http://localhost:8000/v1", api_key="token")

# with open(BASE_DIR / "dataset/ssa/tagged_dataset.json", encoding="utf-8") as _f:
#     _dataset = json.load(_f)

_dataset = pd.read_csv(BASE_DIR / "dataset/csv/train2024.csv", sep=";")
_unique = _dataset.drop_duplicates(subset="texto")

pending = [
    (str(row["id"]), {"text": row["texto"], "tagged": tag_texto(row["texto"])})
    for _, row in _unique.iterrows()
]

def annotate_text(user_input, model, t):
    idx = user_input[0]
    entry = user_input[1]
    text = entry["text"]
    tagged = entry["tagged"]
    content = None
    try:
        few_shot_messages = []
        for ex in FEW_SHOT_EXAMPLES:
            few_shot_messages.append({"role": "user", "content": ex["input"]})
            few_shot_messages.append({"role": "assistant", "content": ex["output"]})

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": f"{CONTEXT}{GUIDELINE}"},
                *few_shot_messages,
                {"role": "user", "content": tagged},
            ],
            max_completion_tokens=4096,
            temperature=t,
            presence_penalty=0,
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
        result = {
            "text": text,
            "annotations": parsed["annotations"],
        }
        return idx, result
    except Exception as e:
        return idx, {"error": str(e), "raw_content": content}


parser = argparse.ArgumentParser()
parser.add_argument("model", choices=list(models_dict.keys()))
args = parser.parse_args()

# python -m models.file qwen4b
# python -m models.file qwen9B
# python -m models.file qwen32b

model_id = models_dict[args.model]["id"]
model_name = models_dict[args.model]["name"]

for t in [0.0, 0.4, 0.8]:
    t_str = f"t{int(t * 10):02d}"
    out_dir = save_path / "absa" / t_str / model_name.lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    with ThreadPoolExecutor(max_workers=100) as executor:
        for idx, ann in executor.map(partial(annotate_text, model=model_id, t=t), pending):
            results[idx] = ann
            with open(out_dir / f"{model_name}.json", "w", encoding="UTF-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
