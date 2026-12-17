"""
modules/apprentissage/evaluation

Code de l'API d'inférence (calculs sur le processeur) pour évaluer un modèle entraîné :

  - seuil.py          : calcul du seuil optimisé (meilleur F1), sans torch
  - metriques.py      : accuracy, F1, AUC et courbes, sans torch
  - figures.py        : figures de l'évaluation (matplotlib)
  - scores.py         : chargement d'un modèle MLflow et calcul des scores d'un CSV
  - mlflow_run.py     : lecture et écriture des résultats dans un run MLflow
  - evaluer_mlflow.py : script lancé par l'API (étape "seuil" ou "test")
  - validation.py     : AUC minimale pour accepter un modèle, sans torch

Ce package n'importe jamais Streamlit ni FastAPI. Les imports lourds (torch,
mlflow, matplotlib) sont faits dans les fonctions : on peut donc importer ces
fichiers (et les tester) sans eux, par exemple dans la CI GitHub.
"""