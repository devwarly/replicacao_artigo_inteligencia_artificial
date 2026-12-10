from __future__ import annotations

import pandas as pd

from config import SAIDA
from dados import carregar_base, dividir_base
from experimentos import executar_base_completa, executar_subconjuntos
from visualizacao import (
    plotar_arvore,
    plotar_arvores_subconjuntos,
    plotar_comparacao,
    plotar_matrizes,
)


def main() -> None:
    """Executa o pipeline completo e grava tabelas e figuras."""
    SAIDA.mkdir(exist_ok=True)

    X, y = carregar_base()
    X_treino, X_teste, y_treino, y_teste = dividir_base(X, y)

    # Base completa: seis algoritmos (Quadro 04)
    resultados, linhas_base, linhas_comparacao = executar_base_completa(
        X_treino, X_teste, y_treino, y_teste
    )
    df_base = pd.DataFrame(linhas_base)
    df_comparacao = pd.DataFrame(linhas_comparacao)
    df_base.to_csv(SAIDA / "resultados_base_completa.csv", index=False, sep=";")
    df_comparacao.to_csv(
        SAIDA / "comparacao_artigo_replicacao.csv", index=False, sep=";"
    )

    melhor_nome = max(resultados, key=lambda n: resultados[n]["acuracia"])
    print(f"\nMelhor modelo: {melhor_nome} ({resultados[melhor_nome]['acuracia']:.4f})")

    plotar_matrizes(resultados)
    plotar_arvore(
        X.to_numpy(),
        list(X.columns),
        y,
        "Arvore de decisao - base completa (profundidade 5)",
        SAIDA / "arvore_base_completa.png",
        profundidade=5,
    )

    # Subconjuntos: Random Forest(100) (Quadro 05)
    linhas_sub, linhas_comparacao_sub = executar_subconjuntos(
        X, X_treino, X_teste, y_treino, y_teste
    )
    df_sub = pd.DataFrame(linhas_sub)
    df_comparacao_sub = pd.DataFrame(linhas_comparacao_sub)
    df_sub.to_csv(SAIDA / "resultados_subconjuntos.csv", index=False, sep=";")
    df_comparacao_sub.to_csv(
        SAIDA / "comparacao_subconjuntos.csv", index=False, sep=";"
    )

    plotar_arvores_subconjuntos(X_treino, y_treino)
    plotar_comparacao(resultados, df_sub)

    print("\n" + "=" * 78)
    print("ARQUIVOS GERADOS")
    print("=" * 78)
    for arquivo in sorted(SAIDA.iterdir()):
        print(f"  {arquivo.relative_to(SAIDA.parent)}")
    print("\nConcluido.")


if __name__ == "__main__":
    main()
