from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

DPI = 200
COR_ARTIGO = "#2E5E8C"
COR_REPLICA = "#D9822B"
COR_BARRAS = "#3C7A89"

ROTULOS_MODELOS = {
    "Naive Bayes": "Naïve Bayes",
    "Arvore de Decisao": "Árvore de Decisão",
    "Random Forest": "Random Forest",
    "SVM": "SVM",
    "Regressao Logistica": "Regressão Logística",
    "Redes Neurais": "Redes Neurais",
}

ROTULOS_SUBCONJUNTOS = {
    "A - Familiares": "A – Familiares",
    "B - Pessoais": "B – Pessoais",
    "C - Socioeconomicos": "C – Socioeconômicos",
    "D - Academicos": "D – Acadêmicos",
}

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def salvar(fig, caminho):
    fig.savefig(caminho, dpi=DPI, bbox_inches="tight", facecolor="white")


def abreviar(nome: str) -> str:
    # Encurta nomes de atributos para caberem nos eixos
    trocas = [
        ("Curricular units 1st sem", "1º sem:"),
        ("Curricular units 2nd sem", "2º sem:"),
        ("(approved)", "aprovadas"),
        ("(enrolled)", "matriculadas"),
        ("(evaluations)", "avaliações"),
        ("(credited)", "creditadas"),
        ("(without evaluations)", "sem avaliação"),
        ("Previous qualification (grade)", "Qualificação prévia: nota"),
        ("(grade)", "nota"),
        ("Nacionality", "Nacionalidade"),
        ("Gender", "Gênero"),
        ("Displaced", "Deslocado"),
        ("Debtor", "Devedor"),
        ("Mother's qualification", "Mãe: qualificação"),
        ("Father's qualification", "Pai: qualificação"),
        ("Mother's occupation", "Mãe: ocupação"),
        ("Father's occupation", "Pai: ocupação"),
        ("Tuition fees up to date", "Mensalidades em dia"),
        ("Age at enrollment", "Idade na matrícula"),
        ("Scholarship holder", "Bolsista"),
        ("Educational special needs", "Necessidade especial"),
        ("Marital status", "Estado civil"),
        ("Previous qualification", "Qualificação prévia"),
        ("Admission grade", "Nota de admissão"),
        ("Application mode", "Modo de inscrição"),
        ("Application order", "Ordem de inscrição"),
        ("Daytime/evening attendance", "Turno"),
        ("Unemployment rate", "Desemprego"),
        ("Inflation rate", "Inflação"),
        ("GDP", "PIB"),
    ]
    for antigo, novo in trocas:
        nome = nome.replace(antigo, novo)
    return nome
