import re

def tag_texto(texto: str) -> str:
    tokens = re.finditer(r'\S+', texto)
    return str({i: m.group() for i, m in enumerate(tokens)})

def char_to_word_idx(texto: str, char_start: int, char_end: int):
    for i, m in enumerate(re.finditer(r'\S+', texto)):
        if m.start() <= char_start and char_end <= m.end():
            return i
    return None

models_dict = {
    "qwen4b": {
        "id": "Qwen/Qwen3-4B-Instruct-2507",
        "name": "Qwen4B"
    },
    "qwen9B": {
        "id": "Qwen/Qwen3.5-9B",
        "name": "Qwen9B"
        },
    "qwen32b": {
        "id": "Qwen/Qwen3-32B-AWQ",
        "name": "Qwen32B"
    }
}