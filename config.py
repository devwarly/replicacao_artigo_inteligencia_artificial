"""Constantes compartilhadas por todos os módulos da replicação."""

from __future__ import annotations

from pathlib import Path

# Configuração experimental (mantida igual à do artigo / execução anterior)
RANDOM_STATE = 42
TEST_SIZE = 0.20
LABELS = ["Dropout", "Enrolled", "Graduate"]

# Caminhos
ROOT = Path(__file__).resolve().parent
CAMINHO_CSV = ROOT / "data" / "data.csv"
SAIDA = ROOT / "resultados"
