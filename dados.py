
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from config import CAMINHO_CSV, LABELS, RANDOM_STATE, ROOT, TEST_SIZE


def carregar_base() -> tuple[pd.DataFrame, pd.Series]:
    """Lê o CSV, normaliza os nomes das colunas e separa preditores do alvo."""
    dados = pd.read_csv(CAMINHO_CSV, sep=";")
    # Uma coluna vem como 'Daytime/evening attendance\t' no cabeçalho original.
    dados.columns = [coluna.strip() for coluna in dados.columns]

    if "Target" not in dados.columns:
        raise ValueError("Coluna 'Target' não encontrada no CSV.")

    alvo = dados["Target"]
    preditores = dados.drop(columns="Target")

    print("=" * 78)
    print("BASE DE DADOS")
    print("=" * 78)
    print(f"Arquivo              : {CAMINHO_CSV.relative_to(ROOT)}")
    print(f"Instâncias           : {len(dados)}")
    print(f"Preditores           : {preditores.shape[1]}")
    print(f"Valores faltantes    : {int(dados.isna().sum().sum())}")
    print("Distribuição da classe alvo:")
    for classe in LABELS:
        quantidade = int((alvo == classe).sum())
        print(f"  {classe:<10}: {quantidade:>5}  ({quantidade / len(alvo):.1%})")
    return preditores, alvo


def dividir_base(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide em 80% treino / 20% teste, estratificando as classes."""
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTreino: {len(X_treino)} | Teste: {len(X_teste)} (80/20 estratificado)")
    return X_treino, X_teste, y_treino, y_teste
