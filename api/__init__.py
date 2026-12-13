"""
api : API d'inférence (FastAPI).

  - main.py       : création de l'API, documentation OpenAPI, ajout des routes
  - auth.py       : authentification par jeton JWT
  - routers/      : les routes (ce que Streamlit appelle)
  - schemas/      : la forme des demandes
  - crud/         : les opérations sur les modèles (MLflow)
  - inference.py  : le calcul du score d'un patch
  - calculs.py    : le seuil et le test, lancés en arrière-plan sur le processeur
"""
