from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import plot_tree

from config import LABELS, SAIDA
from modelos import criar_arvore, criar_random_forest
from referencias import SUBCONJUNTOS

from .estilo import COR_BARRAS, ROTULOS_SUBCONJUNTOS, abreviar, salvar


def plotar_arvore_base(X: pd.DataFrame, y: pd.Series) -> None:
    # Árvore podada em cima e top-10 importâncias embaixo
    arvore = criar_arvore(2).fit(X, y)
    floresta = criar_random_forest().fit(X, y)
    importancias = (
        pd.Series(floresta.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
        .head(10)
    )
    raiz = X.columns[arvore.tree_.feature[0]]

    fig, (eixo_arvore, eixo_importancia) = plt.subplots(
        2, 1, figsize=(6.6, 8.6),
        gridspec_kw={"height_ratios": [1.15, 1]},
        constrained_layout=True,
    )

    plot_tree(
        arvore,
        feature_names=[abreviar(coluna) for coluna in X.columns],
        class_names=LABELS,
        filled=True,
        rounded=True,
        impurity=False,
        fontsize=7,
        precision=1,
        ax=eixo_arvore,
    )
    # Remove a linha "value = ..." para os nós não se sobreporem
    for texto in eixo_arvore.texts:
        linhas = [
            linha for linha in texto.get_text().split("\n")
            if not linha.startswith("value = ")
        ]
        texto.set_text("\n".join(linhas))
    eixo_arvore.set_title("Árvore de decisão podada (profundidade 2)", fontsize=8.5)

    posicoes = range(len(importancias))
    eixo_importancia.barh(
        posicoes, importancias.values, color=COR_BARRAS, height=0.65
    )
    eixo_importancia.set_yticks(
        list(posicoes), [abreviar(nome) for nome in importancias.index]
    )
    eixo_importancia.invert_yaxis()
    eixo_importancia.set_xlabel("Importância relativa", fontsize=7.5)
    eixo_importancia.set_title(
        "Atributos mais importantes (Random Forest)", fontsize=8.5
    )
    eixo_importancia.grid(axis="x", alpha=0.3)
    for posicao, valor in zip(posicoes, importancias.values):
        eixo_importancia.text(
            valor + 0.002, posicao, f"{valor:.1%}",
            va="center", fontsize=6.8,
        )

    fig.suptitle(
        f"Base completa – atributo raiz: {abreviar(raiz).replace(':', '')}",
        fontsize=10, fontweight="bold",
    )
    salvar(fig, SAIDA / "arvore_base_completa.png")
    plt.close(fig)
    print(f"Figura salva: arvore_base_completa.png (raiz: {raiz})")


def plotar_arvores_subconjuntos(
    X_treino: pd.DataFrame, y_treino: pd.Series
) -> None:
    # Top-5 atributos de cada subconjunto, com a raiz anotada
    fig, eixos = plt.subplots(2, 2, figsize=(6.6, 8.2), constrained_layout=True)

    for eixo, (nome, colunas) in zip(eixos.flat, SUBCONJUNTOS.items()):
        Xs = X_treino[colunas]
        floresta = criar_random_forest().fit(Xs, y_treino)
        arvore = criar_arvore().fit(Xs, y_treino)
        importancias = (
            pd.Series(floresta.feature_importances_, index=colunas)
            .sort_values(ascending=False)
            .head(5)
        )
        raiz = colunas[arvore.tree_.feature[0]]

        posicoes = range(len(importancias))
        eixo.barh(
            posicoes, importancias.values, color=COR_BARRAS, height=0.65
        )
        eixo.set_yticks(
            list(posicoes), [abreviar(nome) for nome in importancias.index]
        )
        eixo.invert_yaxis()
        eixo.set_xlim(0, importancias.max() * 1.35)
        eixo.set_xlabel("Importância relativa", fontsize=7.5)
        eixo.set_title(
            f"{ROTULOS_SUBCONJUNTOS.get(nome, nome)}\nraiz: {abreviar(raiz)}",
            fontsize=8,
        )
        eixo.grid(axis="x", alpha=0.3)
        for posicao, valor in zip(posicoes, importancias.values):
            eixo.text(
                valor + importancias.max() * 0.02, posicao,
                f"{valor:.1%}", va="center", fontsize=6.5,
            )

    fig.suptitle(
        "Atributos mais relevantes por subconjunto (Random Forest)",
        fontsize=10, fontweight="bold",
    )
    salvar(fig, SAIDA / "arvores_subconjuntos.png")
    plt.close(fig)
    print("Figura salva: arvores_subconjuntos.png")
