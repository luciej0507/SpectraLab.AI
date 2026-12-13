"""
tests/inference_api/test_api.py : tests de l'API d'inférence (api/).

Aucun modèle n'est chargé, MLflow n'est pas utilisé et aucun GPU n'est
nécessaire : les fonctions qui font le vrai travail sont remplacées par de
faux résultats. On vérifie seulement que l'API répond correctement.
"""

import pytest
from fastapi.testclient import TestClient

from api.auth import creer_token
from api.crud import modeles
from api.main import app
from modules.apprentissage.evaluation import mlflow_run

client = TestClient(app)

@pytest.fixture(autouse=True)
def preparer(monkeypatch):
    """Avant chaque test : une clé secrète, et un modèle qui appartient à "alice"."""
    monkeypatch.setenv("JWT_SECRET", "cle_de_test_assez_longue_pour_hs256_32_octets")
    monkeypatch.setattr(modeles, "verifier_proprietaire", lambda run_id, utilisateur: None)


@pytest.fixture
def entete():
    """L'en-tête d'authentification d'un utilisateur connecté."""
    return {"Authorization": f"Bearer {creer_token('alice')}"}


# ---------------------------------------------------------------------------
# GET / et GET /health
# ---------------------------------------------------------------------------

def test_racine():
    """La route racine répond, mais n'apparaît pas dans la documentation."""
    assert client.get("/").status_code == 200
    assert "/" not in client.get("/openapi.json").json()["paths"]


def test_health():
    """La route /health répond "ok", sans jeton."""
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json()["statut"] == "ok"


# ---------------------------------------------------------------------------
# GET /evaluation/{run_id}
# ---------------------------------------------------------------------------

def test_evaluation_ok(monkeypatch, entete):
    """La route renvoie ce que lit mlflow_run (seuil et test)."""
    resultat = {"run_id": "abc123", "seuil": {"seuil": -0.42}, "test": None}
    monkeypatch.setattr(mlflow_run, "lire_evaluation_stockee", lambda run_id: resultat)

    reponse = client.get("/evaluation/abc123", headers=entete)

    assert reponse.status_code == 200
    assert reponse.json() == resultat


def test_evaluation_run_introuvable(monkeypatch, entete):
    """Un run inconnu donne une erreur 404."""
    def lecture(run_id):
        raise FileNotFoundError("Run MLflow introuvable : inconnu")

    monkeypatch.setattr(mlflow_run, "lire_evaluation_stockee", lecture)

    reponse = client.get("/evaluation/inconnu", headers=entete)

    assert reponse.status_code == 404
    assert "introuvable" in reponse.json()["detail"]
    assert "inconnu" not in reponse.json()["detail"]    # pas de détail interne


def test_les_anciennes_routes_du_seuil_n_existent_plus():
    """Le calcul du seuil se fait dans le worker : l'API n'a plus ces routes."""
    assert client.post("/seuil/run1/calculer").status_code == 404
    assert client.get("/seuil/run1").status_code == 404
