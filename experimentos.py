
from __future__ import annotations

import pandas as pd

from metricas import avaliar, delta_pontos_percentuais
from modelos import construir_modelos, criar_arvore, criar_random_forest
from referencias import (
    ARTIGO_BASE_COMPLETA,
    ARTIGO_SUBCONJUNTOS,
    OBSERVACAO_ARVORE,
    SUBCONJUNTOS,
)


def executar_base_completa(X_treino, X_teste, y_treino, y_teste):
    """Aplica os seis algoritmos na base completa (Quadro 04 do artigo)."""
    print("\n" + "=" * 78)
    print("BASE COMPLETA - APLICACAO DOS SEIS ALGORITMOS")
    print("=" * 78)

    resultados: dict[str, dict] = {}
    linhas_base_completa = []
    linhas_comparacao = []

    for nome, modelo in construir_modelos().items():
        resultados[nome] = avaliar(modelo, X_treino, X_teste, y_treino, y_teste)
        r = resultados[nome]
        referencia = ARTIGO_BASE_COMPLETA[nome]
        delta = delta_pontos_percentuais(r["acuracia"], referencia["acc"])

        linhas_base_completa.append(
            {
                "Algoritmo": nome,
                "Configuracao": str(modelo),
                "Acuracia": round(r["acuracia"], 4),
                "Kappa": round(r["kappa"], 4),
                "IC_inf": round(r["ic"][0], 4),
                "IC_sup": round(r["ic"][1], 4),
                "TNI": round(r["tni"], 4),
                "Valor_P": f"{r['p_valor']:.3g}",
                "F1_weighted": round(r["f1_weighted"], 4),
            }
        )
        observacao = OBSERVACAO_ARVORE if nome == "Arvore de Decisao" else ""
        linhas_comparacao.append(
            {
                "Algoritmo": nome,
                "Acuracia_artigo": referencia["acc"],
                "Acuracia_replicacao": round(r["acuracia"], 4),
                "Delta_pontos_percentuais": round(delta, 2),
                "Kappa_artigo": referencia["kappa"],
                "Kappa_replicacao": round(r["kappa"], 4),
                "IC_artigo": f"{referencia['ic'][0]:.4f}-{referencia['ic'][1]:.4f}",
                "IC_replicacao": f"{r['ic'][0]:.4f}-{r['ic'][1]:.4f}",
                "Observacao": observacao,
            }
        )
        print(
            f"{nome:<20} acuracia={r['acuracia']:.4f}  kappa={r['kappa']:.4f}  "
            f"IC=({r['ic'][0]:.4f}, {r['ic'][1]:.4f})  delta={delta:+.2f} p.p."
        )

    return resultados, linhas_base_completa, linhas_comparacao


def executar_subconjuntos(X, X_treino, X_teste, y_treino, y_teste):
    """Aplica Random Forest(100) nos quatro subconjuntos (Quadro 05)."""
    print("\n" + "=" * 78)
    print("SUBCONJUNTOS - RANDOM FOREST (ntree = 100)")
    print("=" * 78)

    linhas_subconjuntos = []
    linhas_comparacao_sub = []

    for nome_base, colunas in SUBCONJUNTOS.items():
        colunas_faltantes = [c for c in colunas if c not in X.columns]
        if colunas_faltantes:
            raise ValueError(f"{nome_base}: colunas ausentes {colunas_faltantes}")

        Xs_treino = X_treino[colunas]
        Xs_teste = X_teste[colunas]
        r = avaliar(
            criar_random_forest(), Xs_treino, Xs_teste, y_treino, y_teste
        )

        # Árvore auxiliar para descobrir o atributo mais relevante do subconjunto
        arvore = criar_arvore().fit(Xs_treino, y_treino)
        atributo_raiz = colunas[arvore.tree_.feature[0]]
        delta = delta_pontos_percentuais(
            r["acuracia"], ARTIGO_SUBCONJUNTOS[nome_base]
        )

        linhas_subconjuntos.append(
            {
                "Base": nome_base,
                "Atributos": len(colunas),
                "Acuracia": round(r["acuracia"], 4),
                "Kappa": round(r["kappa"], 4),
                "IC_inf": round(r["ic"][0], 4),
                "IC_sup": round(r["ic"][1], 4),
                "F1_weighted": round(r["f1_weighted"], 4),
                "Atributo_raiz": atributo_raiz,
            }
        )
        linhas_comparacao_sub.append(
            {
                "Base": nome_base,
                "Atributos": len(colunas),
                "Acuracia_artigo": ARTIGO_SUBCONJUNTOS[nome_base],
                "Acuracia_replicacao": round(r["acuracia"], 4),
                "Delta_pontos_percentuais": round(delta, 2),
                "Atributo_raiz_replicacao": atributo_raiz,
            }
        )
        print(
            f"{nome_base:<22} acuracia={r['acuracia']:.4f}  "
            f"delta={delta:+.2f} p.p.  raiz={atributo_raiz}"
        )

    return linhas_subconjuntos, linhas_comparacao_sub
