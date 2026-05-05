# ── ABSA ────────────────────────────────────────────────────────────────────
# Aspect terms are tagged directly with their sentiment expression label.
# polarity =  1  →  B-EXPRESSION-POS / I-EXPRESSION-POS
# polarity = -1  →  B-EXPRESSION-NEG / I-EXPRESSION-NEG
# polarity =  0  →  B-ASPECT         / I-ASPECT  (neutral / no polarity)

ABSA_ID2LABEL = {
    0: "O",
    1: "B-ASPECT",
    2: "I-ASPECT",
    3: "B-ASPECT-POS",
    4: "I-ASPECT-POS",
    5: "B-ASPECT-NEG",
    6: "I-ASPECT-NEG",
}

ABSA_LABEL2ID = {v: k for k, v in ABSA_ID2LABEL.items()}

ABSA_POLARITY_TO_TAGS = {
     1: ("B-ASPECT-POS", "I-ASPECT-POS"),
    -1: ("B-ASPECT-NEG", "I-ASPECT-NEG"),
     0: ("B-ASPECT",     "I-ASPECT"),
}


# ── SSA ─────────────────────────────────────────────────────────────────────
# Four-field tuple: holder, aspect, sentiment expression, polarity.
# holder    →  B-HOLDER         / I-HOLDER
# aspect    →  B-ASPECT         / I-ASPECT
# sentiment →  B-EXPRESSION-POS / I-EXPRESSION-POS  (polarity = "POS")
#              B-EXPRESSION-NEG / I-EXPRESSION-NEG  (polarity = "NEG")
#              B-EXPRESSION-NEU / I-EXPRESSION-NEU  (polarity = "NEU")

SSA_ID2LABEL = {
    0:  "O",
    1:  "B-ASPECT",
    2:  "I-ASPECT",
    3:  "B-HOLDER",
    4:  "I-HOLDER",
    5:  "B-EXPRESSION-POS",
    6:  "I-EXPRESSION-POS",
    7:  "B-EXPRESSION-NEG",
    8:  "I-EXPRESSION-NEG",
    9:  "B-EXPRESSION-NEU",
    10: "I-EXPRESSION-NEU",
}

SSA_LABEL2ID = {v: k for k, v in SSA_ID2LABEL.items()}

SSA_POLARITY_TO_TAGS = {
    "POS": ("B-EXPRESSION-POS", "I-EXPRESSION-POS"),
    "NEG": ("B-EXPRESSION-NEG", "I-EXPRESSION-NEG"),
    "NEU": ("B-EXPRESSION-NEU", "I-EXPRESSION-NEU"),
}

SSA_TERM_TO_TAGS = {
    "holder": ("B-HOLDER",  "I-HOLDER"),
    "aspect": ("B-ASPECT",  "I-ASPECT"),
}