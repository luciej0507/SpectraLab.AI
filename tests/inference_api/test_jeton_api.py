"""
tests/inference_api/test_jeton_api.py : tests de l'authentification (jeton JWT)
et de la règle "chacun ses modèles".

MLflow n'est pas utilisé : la lecture du run est remplacée par un faux run.
"""

from types import SimpleNamespace

import jwt
import pytest
from fastapi.testclient import TestClient

from api.auth import ALGORITHME, creer_token
from api.main import app
from modules.apprentissage.evaluation import mlflow_run

client = TestClient(app)


@pytest.fixture(autouse=True)
def cle_secrete(monkeypatch):
    """Une clé secrète pour tous les tests de ce fichier."""
    monkeypatch.setenv("JWT_SECRET", "cle_de_test_assez_longue_pour_hs256_32_octets")


def faux_run(proprietaire):
    """Fabrique un faux run MLflow dont le tag "utilisateur" est le propriétaire."""
    return SimpleNamespace(data=SimpleNamespace(tags={"utilisateur": proprietaire}))


def avec_jeton(jeton):
    """L'en-tête d'authentification pour ce jeton."""
    return {"Authorization": f"Bearer {jeton}"}


def test_sans_jeton():
    """Sans jeton : erreur 401."""
    assert client.get("/evaluation/abc").status_code == 401


def test_jeton_invalide():
    """Un jeton qui n'est pas un vrai jeton : erreur 401."""
    reponse = client.get("/evaluation/abc", headers=avec_jeton("n_importe_quoi"))
    assert reponse.status_code == 401


def test_jeton_expire():
    """Un jeton expiré : erreur 401 avec un message clair."""
    jeton = creer_token("alice", duree_minutes=-1)
    reponse = client.get("/evaluation/abc", headers=avec_jeton(jeton))
    assert reponse.status_code == 401
    assert "expiré" in reponse.json()["detail"]


def test_mauvaise_signature():
    """Un jeton signé avec une autre clé : erreur 401."""
    jeton = jwt.encode({"sub": "alice"}, "une_autre_cle_assez_longue_pour_hs256_32_oct", algorithm=ALGORITHME)
    assert client.get("/evaluation/abc", headers=avec_jeton(jeton)).status_code == 401


def test_modele_d_un_autre_utilisateur(monkeypatch):
    """Alice demande le modèle de bob : erreur 403."""
    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: faux_run("bob"))
    reponse = client.get("/evaluation/abc", headers=avec_jeton(creer_token("alice")))
    assert reponse.status_code == 403


def test_modele_sans_proprietaire(monkeypatch):
    """Un run sans tag "utilisateur" est refusé (403)."""
    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: SimpleNamespace(data=SimpleNamespace(tags={})))
    reponse = client.get("/evaluation/abc", headers=avec_jeton(creer_token("alice")))
    assert reponse.status_code == 403


def test_son_propre_modele(monkeypatch):
    """Alice demande son modèle : accès autorisé."""
    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: faux_run("alice"))
    monkeypatch.setattr(mlflow_run, "lire_evaluation_stockee", lambda run_id: {"run_id": run_id})
    reponse = client.get("/evaluation/abc", headers=avec_jeton(creer_token("alice")))
    assert reponse.status_code == 200


def test_run_inexistant(monkeypatch):
    """Un run qui n'existe pas : erreur 404."""
    def lecture(run_id):
        raise FileNotFoundError("Run MLflow introuvable")

    monkeypatch.setattr(mlflow_run, "lire_run", lecture)
    reponse = client.get("/evaluation/abc", headers=avec_jeton(creer_token("alice")))
    assert reponse.status_code == 404


def test_health_sans_jeton():
    """/health reste ouvert à tous."""
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("cle", ["", "changer_cette_valeur", "a" * 31])
def test_cle_absente_d_exemple_ou_trop_courte_refusee(monkeypatch, cle):
    """Aucun jeton n'est fabriqué avec une clé qui n'est pas sûre."""
    monkeypatch.setenv("JWT_SECRET", cle)

    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        creer_token("alice")


def test_cle_de_32_caracteres_acceptee(monkeypatch):
    """32 caractères est la longueur minimale acceptée."""
    monkeypatch.setenv("JWT_SECRET", "a" * 32)

    assert creer_token("alice")
