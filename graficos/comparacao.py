from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from config import SAIDA
from referencias import ARTIGO_BASE_COMPLETA, ARTIGO_SUBCONJUNTOS, SUBCONJUNTOS

from .estilo import (
    COR_ARTIGO,
    COR_REPLICA,
    ROTULOS_MODELOS,
    ROTULOS_SUBCONJUNTOS,
    salvar,
)


def _barras(eixo, rotulos, valores_artigo, valores_replicacao, titulo):
    posicoes = np.arange(len(rotulos))
    eixo.barh(
        posicoes - 0.19, valores_artigo, height=0.36,
        color=COR_ARTIGO, label="Artigo",
    )
    eixo.barh(
        posicoes + 0.19, valores_replicacao, height=0.36,
        color=COR_REPLICA, label="Replicação",
    )
    eixo.set_yticks(posicoes, rotulos)
    eixo.invert_yaxis()
    eixo.set_xlim(0, 1.0)
    eixo.set_xlabel("Acurácia", fontsize=7.5)
    eixo.set_title(titulo, fontsize=8.5)
    eixo.grid(axis="x", alpha=0.3)
    eixo.legend(loc="lower right", fontsize=7)

    for posicao, valor in zip(posicoes - 0.19, valores_artigo):
        eixo.text(valor + 0.004, posicao, f"{valor:.3f}", va="center", fontsize=6.5)
    for posicao, valor in zip(posicoes + 0.19, valores_replicacao):
        eixo.text(valor + 0.004, posicao, f"{valor:.3f}", va="center", fontsize=6.5)


def plotar_comparacao(resultados: dict, df_sub) -> None:
    # Dois painéis: base completa e subconjuntos
    fig, (eixo_base, eixo_sub) = plt.subplots(
        2, 1, figsize=(6.6, 8.2), constrained_layout=True
    )

    nomes = list(ARTIGO_BASE_COMPLETA)
    _barras(
        eixo_base,
        [ROTULOS_MODELOS.get(nome, nome) for nome in nomes],
        [ARTIGO_BASE_COMPLETA[n]["acc"] for n in nomes],
        [resultados[n]["acuracia"] for n in nomes],
        "Base completa – acurácia por algoritmo",
    )

    nomes_sub = list(SUBCONJUNTOS)
    replicacao_sub = [
        float(df_sub.loc[df_sub["Base"] == nome, "Acuracia"].iloc[0])
        for nome in nomes_sub
    ]
    _barras(
        eixo_sub,
        [ROTULOS_SUBCONJUNTOS.get(nome, nome) for nome in nomes_sub],
        [ARTIGO_SUBCONJUNTOS[n] for n in nomes_sub],
        replicacao_sub,
        "Subconjuntos – acurácia do Random Forest",
    )

    fig.suptitle("Artigo × replicação", fontsize=10, fontweight="bold")
    salvar(fig, SAIDA / "comparacao_acuracias.png")
    plt.close(fig)
    print("Figura salva: comparacao_acuracias.png")
