from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE


def criar_random_forest() -> RandomForestClassifier:
    """Random Forest com 100 árvores (ntree = 100 no artigo)."""
    return RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)


def criar_arvore(profundidade: int | None = None) -> DecisionTreeClassifier:
    """Árvore de decisão; 'profundidade' limita apenas visualizações."""
    if profundidade is None:
        return DecisionTreeClassifier(random_state=RANDOM_STATE)
    return DecisionTreeClassifier(
        max_depth=profundidade, random_state=RANDOM_STATE
    )


def construir_modelos() -> dict:
    """Modelos equivalentes aos seis algoritmos empregados no artigo."""
    return {
        "Naive Bayes": GaussianNB(),
        "Arvore de Decisao": criar_arvore(),
        "Random Forest": criar_random_forest(),
        # scaler interno: SVM, LR e MLP são sensíveis à escala das variáveis
        "SVM": make_pipeline(
            StandardScaler(), SVC(kernel="linear", random_state=RANDOM_STATE)
        ),
        "Regressao Logistica": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        ),
        "Redes Neurais": make_pipeline(
            StandardScaler(),
            # "5 camadas, 1000 épocas" no artigo (R/nnet size=5)
            MLPClassifier(
                hidden_layer_sizes=(5,), max_iter=1000, random_state=RANDOM_STATE
            ),
        ),
    }
