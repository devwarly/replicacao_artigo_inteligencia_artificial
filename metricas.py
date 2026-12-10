from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from config import LABELS


def intervalo_confianca(acuracia: float, n: int) -> tuple[float, float]:
    """Intervalo de confiança de 95% pela aproximação normal (como no artigo)."""
    erro = 1.96 * np.sqrt(acuracia * (1 - acuracia) / n)
    return (max(0.0, acuracia - erro), min(1.0, acuracia + erro))


def avaliar(modelo, X_treino, X_teste, y_treino, y_teste) -> dict:
    """Ajusta o modelo e calcula as métricas usadas no artigo."""
    modelo.fit(X_treino, y_treino)
    previsoes = modelo.predict(X_teste)

    n = len(y_teste)
    acuracia = accuracy_score(y_teste, previsoes)
    kappa = cohen_kappa_score(y_teste, previsoes)
    tni = y_teste.value_counts(normalize=True).max()
    p_valor = binomtest(
        int(round(acuracia * n)), n, p=tni, alternative="greater"
    ).pvalue
    ic = intervalo_confianca(acuracia, n)
    matriz = confusion_matrix(y_teste, previsoes, labels=LABELS)

    return {
        "modelo": modelo,
        "acuracia": acuracia,
        "kappa": kappa,
        "ic": ic,
        "tni": tni,
        "p_valor": p_valor,
        "f1_weighted": f1_score(y_teste, previsoes, average="weighted"),
        "matriz": matriz,
        "previsoes": previsoes,
    }


def delta_pontos_percentuais(
    acuracia_replicacao: float, acuracia_artigo: float
) -> float:
    """Diferença de acurácia em pontos percentuais (replicação - artigo)."""
    return (acuracia_replicacao - acuracia_artigo) * 100
