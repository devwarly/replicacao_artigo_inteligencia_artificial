"""
Replicação em Python do artigo:

    Silvestri, F.; Souza, V. F. de; Vieira, A. (2025)
    "Mineração de dados educacionais: uma análise sobre os preditores da evasão
     no Ensino Superior", Revista Educar Mais, v. 9, e-ISSN 2237-9185.

Base: Predict Students' Dropout and Academic Success (UCI, dataset 697)
https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

Este arquivo é apenas o ponto de entrada. A lógica está dividida por
responsabilidade em: config, referencias, dados, modelos, metricas,
experimentos, visualizacao e main.
"""

from main import main

if __name__ == "__main__":
    main()
