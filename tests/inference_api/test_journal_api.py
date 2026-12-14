"""
tests/inference_api/test_journal_api.py : tests du journal des requêtes de
l'API (modules/journal_api.py).

La collection "journal_api" est factice (voir conftest.py).
"""

import pytest
from fastapi.testclient import TestClient

from api.auth import creer_token
from api.crud import modeles
from api.main import app
from modules import journal_api

client = TestClient(app)


@pytest.fixture(autouse=True)
def preparer(monkeypatch):
    """Avant chaque test : une clé secrète et un faux modèle."""
    monkeypatch.setenv("JWT_SECRET", "cle_de_test_assez_longue_pour_hs256_32_octets")
    monkeypatch.setattr(modeles, "verifier_proprietaire", lambda run_id, utilisateur: None)
    monkeypatch.setattr(modeles, "lire_evaluation", lambda run_id: {"run_id": run_id})


def test_requete_notee(journal_factice):
    """Une requête est notée avec l'utilisateur, le modèle et le code de réponse."""
    jeton = creer_token("alice")
    client.get("/evaluation/abc", headers={"Authorization": f"Bearer {jeton}"})

    ligne = journal_factice.find_one()
    assert ligne["route"] == "/evaluation/{run_id}"
    assert ligne["utilisateur"] == "alice"
    assert ligne["run_id"] == "abc"
    assert ligne["statut"] == 200
    assert ligne["duree_ms"] >= 0
    # Le jeton ne doit jamais être enregistré
    assert jeton not in str(ligne)


def test_requete_refusee_notee(journal_factice):
    """Une requête sans jeton est notée, sans utilisateur."""
    client.get("/evaluation/abc")
    ligne = journal_factice.find_one()
    assert ligne["statut"] == 401
    assert ligne["utilisateur"] is None


def test_health_non_notee(journal_factice):
    """La route /health n'est pas notée."""
    client.get("/health")
    assert journal_factice.count_documents({}) == 0


def test_panne_du_journal_sans_effet(monkeypatch):
    """Si MongoDB ne répond pas, l'API répond quand même."""
    def panne():
        raise RuntimeError("MongoDB arrêté")

    monkeypatch.setattr(journal_api, "get_journal_collection", panne)
    assert client.get("/evaluation/abc").status_code == 401
