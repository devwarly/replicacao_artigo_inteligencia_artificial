"""Geração das figuras: árvores, matrizes de confusão e comparação."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import plot_tree

from config import LABELS, SAIDA
from modelos import criar_arvore
from referencias import ARTIGO_BASE_COMPLETA, ARTIGO_SUBCONJUNTOS, SUBCONJUNTOS


def plotar_arvore(matriz_x, colunas, alvo, titulo, caminho, profundidade):
    """Plota a árvore de decisão e informa o atributo do nó raiz."""
    arvore = criar_arvore(profundidade).fit(matriz_x, alvo)
    plt.figure(figsize=(16, 9))
    plot_tree(
        arvore,
        feature_names=colunas,
        class_names=LABELS,
        filled=True,
        rounded=True,
        fontsize=8,
    )
    plt.title(titulo, fontsize=13)
    plt.tight_layout()
    plt.savefig(caminho, dpi=130)
    plt.close()
    print(f"\nFigura salva: {caminho.name}")
    print(f"Atributo da raiz: {colunas[arvore.tree_.feature[0]]}")


def plotar_matrizes(resultados):
    """Matrizes de confusão dos seis modelos na base completa."""
    fig, eixos = plt.subplots(2, 3, figsize=(15, 9))
    for eixo, (nome, r) in zip(eixos.flat, resultados.items()):
        imagem = eixo.imshow(r["matriz"], cmap="Blues")
        eixo.set_title(f"{nome}\nacc={r['acuracia']:.3f}", fontsize=10)
        eixo.set_xticks(range(3), LABELS, rotation=30, ha="right")
        eixo.set_yticks(range(3), LABELS)
        for i in range(3):
            for j in range(3):
                eixo.text(
                    j, i, r["matriz"][i, j], ha="center", va="center", fontsize=9
                )
                imagem.set_clim(vmin=0, vmax=r["matriz"].max())
    fig.suptitle("Matrizes de confusao - base completa (teste, 20%)")
    fig.tight_layout()
    fig.savefig(SAIDA / "matrizes_confusao.png", dpi=130)
    plt.close(fig)


def plotar_arvores_subconjuntos(X_treino, y_treino):
    """Árvores auxiliares dos quatro subconjuntos."""
    fig, eixos = plt.subplots(2, 2, figsize=(18, 12))
    for eixo, (nome_base, colunas) in zip(eixos.flat, SUBCONJUNTOS.items()):
        arvore = criar_arvore(3).fit(X_treino[colunas], y_treino)
        plot_tree(
            arvore,
            feature_names=colunas,
            class_names=LABELS,
            filled=True,
            rounded=True,
            fontsize=7,
            ax=eixo,
        )
        eixo.set_title(nome_base, fontsize=11)
    fig.suptitle("Arvores de decisao dos subconjuntos (profundidade 3)")
    fig.tight_layout()
    fig.savefig(SAIDA / "arvores_subconjuntos.png", dpi=130)
    plt.close(fig)


def plotar_comparacao(resultados, df_sub):
    """Gráfico lado a lado: acurácias do artigo x replicação."""
    fig, (eixo1, eixo2) = plt.subplots(1, 2, figsize=(16, 6))

    nomes = list(ARTIGO_BASE_COMPLETA.keys())
    artigo_acc = [ARTIGO_BASE_COMPLETA[n]["acc"] for n in nomes]
    replicacao_acc = [resultados[n]["acuracia"] for n in nomes]
    posicoes = np.arange(len(nomes))
    eixo1.bar(posicoes - 0.2, artigo_acc, 0.4, label="Artigo", color="#4C72B0")
    eixo1.bar(
        posicoes + 0.2, replicacao_acc, 0.4, label="Replicacao", color="#DD8452"
    )
    eixo1.set_xticks(posicoes, [n.replace(" ", "\n") for n in nomes], fontsize=8)
    eixo1.set_ylabel("Acuracia")
    eixo1.set_title("Base completa - artigo x replicacao")
    eixo1.legend()
    eixo1.grid(axis="y", alpha=0.3)

    nomes_sub = list(SUBCONJUNTOS.keys())
    artigo_sub = [ARTIGO_SUBCONJUNTOS[n] for n in nomes_sub]
    replicacao_sub = [
        float(df_sub.loc[df_sub["Base"] == n, "Acuracia"].iloc[0]) for n in nomes_sub
    ]
    posicoes = np.arange(len(nomes_sub))
    eixo2.bar(posicoes - 0.2, artigo_sub, 0.4, label="Artigo", color="#4C72B0")
    eixo2.bar(
        posicoes + 0.2, replicacao_sub, 0.4, label="Replicacao", color="#DD8452"
    )
    eixo2.set_xticks(posicoes, [n.replace(" - ", "\n") for n in nomes_sub], fontsize=9)
    eixo2.set_ylabel("Acuracia")
    eixo2.set_title("Subconjuntos - artigo x replicacao")
    eixo2.legend()
    eixo2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(SAIDA / "comparacao_acuracias.png", dpi=130)
    plt.close(fig)
