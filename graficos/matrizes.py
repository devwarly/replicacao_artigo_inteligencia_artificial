from __future__ import annotations

import matplotlib.pyplot as plt

from config import LABELS, SAIDA

from .estilo import ROTULOS_MODELOS, salvar


def plotar_matrizes(resultados: dict) -> None:
    # Grade 2x3 com contagem e percentual por linha
    fig, eixos = plt.subplots(2, 3, figsize=(6.6, 5.2), constrained_layout=True)
    maximo = max(r["matriz"].max() for r in resultados.values())

    for indice, (eixo, (nome, resultado)) in enumerate(
        zip(eixos.flat, resultados.items())
    ):
        matriz = resultado["matriz"]
        imagem = eixo.imshow(matriz, cmap="Blues", vmin=0, vmax=maximo)
        eixo.set_aspect("auto")
        rotulo = ROTULOS_MODELOS.get(nome, nome)
        eixo.set_title(f"{rotulo}\nacurácia = {resultado['acuracia']:.3f}", fontsize=8)
        eixo.set_xticks(range(3), LABELS, rotation=25, ha="right")
        eixo.set_yticks(range(3), LABELS)
        eixo.tick_params(labelsize=6.8)
        if indice >= 3:
            eixo.set_xlabel("Predito", fontsize=7.5)
        if indice % 3 == 0:
            eixo.set_ylabel("Real", fontsize=7.5)

        totais = matriz.sum(axis=1, keepdims=True)
        for linha in range(3):
            for coluna in range(3):
                valor = matriz[linha, coluna]
                percentual = 100 * valor / totais[linha, 0]
                cor = "white" if valor > 0.55 * maximo else "#1A1A1A"
                eixo.text(
                    coluna, linha, f"{valor}\n{percentual:.0f}%",
                    ha="center", va="center", fontsize=6.8, color=cor,
                )

    barra = fig.colorbar(imagem, ax=eixos, shrink=0.9, pad=0.02)
    barra.set_label("Casos", fontsize=7.5)
    barra.ax.tick_params(labelsize=6.8)
    fig.suptitle(
        "Matrizes de confusão – base completa (teste: 885 alunos)",
        fontsize=10, fontweight="bold",
    )
    salvar(fig, SAIDA / "matrizes_confusao.png")
    plt.close(fig)
    print("Figura salva: matrizes_confusao.png")
