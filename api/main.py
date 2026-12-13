"""
api/main.py

Point d'entrée de l'API d'inférence HSI : Streamlit envoie une demande (quel
modèle, quel cube) et l'API lance le calcul sur le processeur, puis fournit les
résultats (seuil, métriques, figures, carte des zones anormales).

Les routes sont rangées dans le dossier routers/ :
    GET  /health                   l'API répond-elle ? (sans jeton)
    GET  /evaluation/{run_id}      seuil et métriques du test (jeton)
    POST /evaluation/{run_id}/{etape}          lance le seuil ou le test (jeton)
    POST /evaluation/{run_id}/{etape}/arreter  arrête le calcul (jeton)
    GET  /evaluation/{run_id}/figure/{etape}   figure d'une étape (jeton)
    GET  /inference/cube/{run_id}/cubes    cubes des datasets autorisés (jeton)
    POST /inference/cube/{run_id}          lance l'analyse d'un cube entier (jeton)
    POST /inference/cube/{run_id}/arreter  arrête l'analyse en cours (jeton)
    GET  /inference/cube/{run_id}/carte    carte du dernier cube analysé (jeton)

Un jeton JWT est demandé pour toutes les routes sauf /health (voir auth.py) :
un utilisateur ne peut utiliser que ses propres modèles, et seulement les
datasets qui lui sont autorisés.

L'API tourne sur le processeur (sans GPU). Elle lance elle-même les calculs
du seuil (CSV val), du test (CSV test) et de l'analyse d'un cube entier, en
arrière-plan : leur état est noté dans MongoDB et lu par l'application. Un seul
calcul à la fois.

Lancer en local (depuis la racine du projet) :
    uvicorn api.main:app --reload --port 8000

La documentation interactive est générée automatiquement :
    http://localhost:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from api import calculs
from api.routers import evaluation, inference_cube, sante

# Description des groupes de routes affichés dans la documentation
TAGS = [
    {"name": "Santé", "description": "Vérifier que l'API fonctionne."},
    {"name": "Évaluation", "description": "Lancer le seuil et le test d'un modèle, lire leurs résultats."},
    {"name": "Inférence", "description": "Analyser un cube entier : choisir un cube, lancer le calcul, lire la carte."},
]

DESCRIPTION = """
Cette API expose un modèle de détection d'anomalies entraîné sur des images
hyperspectrales (HSI) et suivi dans MLflow.

**Authentification** : toutes les routes, sauf `/health`, demandent un jeton
JWT dans l'en-tête `Authorization: Bearer <jeton>`. Le jeton contient le nom
de l'utilisateur et expire au bout de 15 minutes. Chaque utilisateur ne peut
utiliser que ses propres modèles, et seulement les datasets qui lui sont
autorisés.

**Erreurs** : 401 (jeton absent, invalide ou expiré), 403 (modèle d'un autre
utilisateur, ou dataset non autorisé), 404 (modèle, dataset, cube ou fichier
introuvable), 409 (un calcul est déjà en cours), 422 (demande incorrecte).
Les messages d'erreur ne donnent aucun détail interne.
"""

@asynccontextmanager
async def demarrage(app):
    """Au démarrage : les calculs restés "en cours" avec l'ancienne API sont notés interrompus."""
    calculs.marquer_calculs_interrompus()
    yield


app = FastAPI(
    title="API d'inférence HSI",
    description=DESCRIPTION,
    version="1.0.0",
    contact={"name": "LabISEN, projet SpectraVision"},
    openapi_tags=TAGS,
    lifespan=demarrage,
)

# Ajout des routes
app.include_router(sante.router)
app.include_router(evaluation.router)
app.include_router(inference_cube.router)


# Route racine, cachée dans la documentation Swagger
@app.get("/", include_in_schema=False)
def racine():
    """Message d'accueil."""
    return {"message": "API d'inférence HSI", "documentation": "/docs"}
