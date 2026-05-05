CONTEXT = """
tarefa: extração de holder, ou seja, emissor da opinião.

você deve extrair opiniões relevantes sobre aspectos em relação aos serviços prestados
pelo hotel. Opiniões pessoais que não se referem a hoteis e serviços correlatos não devem ser consideradas.
"""

GUIDELINE = """ 
1. objetivo
identificar quem opina (holder) sobre um aspecto específico. 

2. o que anotar como holder
- sujeito explícito: "eu amei o hotel" -> holder: "eu". "meu filho adorou" -> holder: "meu filho".
- sujeito implícito (no verbo): "adorei/achamos o serviço" -> holder: "adorei" ou "achamos".
- pronomes pessoais: "a recepcionista me acusou" -> holder: "me". "nos arrependemos" -> holder: "nos".

3. regras de ouro
- relação direta: se o sujeito estiver em uma frase diferente ou distante, use "null".
  ex: "cheguei na terça. o hotel é bonito." -> holder do hotel é "null".
- omissão: na ausência de sujeito, use o verbo que indica a ação da opinião.

4. atenção: sujeito gramatical ≠ holder
o sujeito gramatical da frase NÃO é necessariamente o holder.
holder = quem ESCREVE ou EXPRESSA a opinião (o autor da review).
se o sujeito da frase é o ALVO da avaliação, o holder é "null".
padrões típicos de holder=null (revisor implícito):
- "[entidade] é/estava/ficou [adjetivo]" → "o quarto é pequeno", "o pessoal é gentil"
- "[entidade] tem/não tem [atributo]" → "o hotel tem piscina", "não tem elevador"
- frases descritivas impessoais → "a localização é ótima"

exemplo contrastivo:
frase: "o pessoal da recepção é até gentil"
❌ errado: holder="pessoal" — pessoal não emite opinião, é o alvo
✅ correto: holder="null", aspecto="pessoal da recepção", sentimento="gentil", polaridade=pos

Lista possíveis holders, mas não exclusivamente: 
[eu, nós, nos, me, meu marido, minha esposa, minha namorada, meu namorado, minha família,
adorei, adoramos, amei, amamos, achei, achamos, gostei, gostamos, detestei, detestamos, odiei, odiamos, 
fiquei, ficamos, tive, tivemos, cheguei, chegamos, encontrei, encontramos, percebi, percebemos, 
vimos, vi, esperava, esperávamos, reservei, reservamos, paguei, pagamos, me senti, nos sentimos].
"""

import json
from base_dir import BASE_DIR

with open(BASE_DIR / "dataset/ssa/few_shot.json", encoding="utf-8") as _f:
    _few_shot_data = json.load(_f)

FEW_SHOT_EXAMPLES = [
    {
        "input": str(entry["tags"]),
        "output": json.dumps({"annotations": entry["annotations"]}, ensure_ascii=False),
    }
    for entry in _few_shot_data.values()
]