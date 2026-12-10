
# Valores publicados pelo artigo (Quadros 04 e 05).
# Observação: o Quadro 04 do PDF está deslocado na extração de texto; os
# kappas abaixo seguem a leitura corrigida (ver relatorio.md). Para a árvore
# de decisão há divergência interna no artigo: o Quadro 04 traz 0,6942,
# enquanto o texto e a Figura 06 citam ~74% (0,7407 assumido aqui).
ARTIGO_BASE_COMPLETA = {
    "Naive Bayes": {"acc": 0.6942, "kappa": 0.5095, "ic": (0.6627, 0.7245)},
    "Arvore de Decisao": {"acc": 0.6942, "kappa": 0.5717, "ic": (0.7104, 0.7693)},
    "Random Forest": {"acc": 0.7780, "kappa": 0.6270, "ic": (0.7491, 0.8050)},
    "SVM": {"acc": 0.7730, "kappa": 0.6154, "ic": (0.7495, 0.7953)},
    "Regressao Logistica": {"acc": 0.7670, "kappa": 0.6062, "ic": (0.7433, 0.7895)},
    "Redes Neurais": {"acc": 0.7594, "kappa": 0.5861, "ic": (0.7355, 0.7822)},
}

ARTIGO_SUBCONJUNTOS = {
    "A - Familiares": 0.5155,
    "B - Pessoais": 0.5362,
    "C - Socioeconomicos": 0.6018,
    "D - Academicos": 0.7350,
}

OBSERVACAO_ARVORE = (
    "Artigo: Quadro 04 = 0,6942, mas texto/Figura 06 citam ~0,7407"
)

# Subconjuntos conforme descritos na seção 5.2.2 do artigo.
# A Base C do artigo diz "7 atributos", mas descreve apenas 6; com 6 fecha
# 5 + 6 + 6 + 19 = 36 preditores, exatamente como no repositório UCI.
SUBCONJUNTOS = {
    "A - Familiares": [
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
        "Displaced",
    ],
    "B - Pessoais": [
        "Marital status",
        "Nacionality",
        "Educational special needs",
        "Gender",
        "Age at enrollment",
        "International",
    ],
    "C - Socioeconomicos": [
        "Debtor",
        "Tuition fees up to date",
        "Scholarship holder",
        "Unemployment rate",
        "Inflation rate",
        "GDP",
    ],
    "D - Academicos": [
        "Application mode",
        "Application order",
        "Course",
        "Daytime/evening attendance",
        "Previous qualification",
        "Previous qualification (grade)",
        "Admission grade",
        "Curricular units 1st sem (credited)",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (without evaluations)",
        "Curricular units 2nd sem (credited)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 2nd sem (without evaluations)",
    ],
}
