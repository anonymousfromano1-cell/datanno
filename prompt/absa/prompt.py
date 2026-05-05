import json
from dataset.file import few_shot_samples
from models.utils import tag_texto, char_to_word_idx

CONTEXT = """
Tarefa: anotação de aspectos em avaliações de hotéis em português (Aspect-Based Sentiment Analysis).
Dado o texto de uma avaliação, identifique todos os aspectos avaliados e retorne para cada um: o termo exato do aspecto, a polaridade e as posições de início e fim do termo no texto (índices de caracteres).
"""

GUIDELINE = """
Aspectos são os alvos das opiniões. Observe toda a frase.

1. o que anotar como aspecto
Aspectos são entidades ou atributos do hotel que recebem uma avaliação explícita. Categorias ontológicas:

- ACOMODAÇÃO: quarto, cama, colchão, travesseiro, banheiro, chuveiro, ar condicionado, aquecimento, janela, vista, limpeza, tamanho, espaço, privacidade, isolamento acústico, tv, wifi, tomada
- LOCALIZAÇÃO: localização, proximidade, acesso, metrô, transporte, bairro, centro
- SERVIÇO: atendimento, recepção, check-in, check-out, serviço de quarto, limpeza do quarto, concierge, segurança
- PESSOAL: funcionários, recepcionistas, equipe, staff
- ALIMENTAÇÃO: café da manhã, restaurante, bar, refeição, comida, bebida, cardápio
- INSTALAÇÕES: piscina, academia, estacionamento, elevador, lobby, sala de convívio, internet, spa
- CUSTO-BENEFÍCIO: preço, diária, custo, valor, tarifa

2. regras de anotação
- `aspect`: termo exato como aparece no texto (sem alterar)
- `polarity`: 1 para positivo, -1 para negativo, 0 para neutro.
- `start_tag`: índice da tag da primeira palavra do aspecto no texto taggeado
- `end_tag`: índice da tag da última palavra do aspecto no texto taggeado
- Anote apenas o núcleo do aspecto, sem adjetivos de sentimento
- Se o mesmo aspecto aparecer mais de uma vez com polaridades diferentes, anote cada ocorrência separadamente
"""


_grouped = few_shot_samples.groupby("texto", sort=False)

FEW_SHOT_EXAMPLES = []
for texto, group in _grouped:
    annotations = []
    for _, row in group.iterrows():
        start_tag = char_to_word_idx(texto, int(row["start_position"]), int(row["end_position"]))
        end_tag = char_to_word_idx(texto, int(row["start_position"]), int(row["end_position"]))
        annotations.append({
            "aspect": row["aspect"],
            "polarity": int(row["polarity"]),
            "start_tag": start_tag,
            "end_tag": end_tag,
        })
    FEW_SHOT_EXAMPLES.append({
        "input": tag_texto(texto),
        "output": json.dumps({"annotations": annotations}, ensure_ascii=False)
    })
