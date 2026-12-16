"""
tests/inference_api/test_integration_client_api.py : tests d'intégration entre
l'application (modules/api_client.py) et l'API (api/).

Les autres fichiers testent chaque moitié séparément :
- test_api_client.py : le client, avec une fausse API ;
- test_api_*.py : l'API, appelée directement.

Ici, les deux sont branchés ensemble : chaque fonction du client appelle la
VRAIE application FastAPI (avec TestClient, sans serveur ni réseau). On vérifie
donc que le jeton fabriqué par le client est accepté par l'API, que les routes
appelées existent et que les réponses sont bien comprises par le client.

Seuls les calculs lourds sont remplacés par de faux résultats (lancement des
scripts, lecture de MLflow), comme dans les autres tests de l'API.
"""

from types import SimpleNamespace

import jwt
import pytest
import requests
from fastapi.testclient import TestClient

from api.crud import modeles
from api.main import app
from modules import api_client
from modules.api_client import ErreurApi
from modules.apprentissage.evaluation import mlflow_run, scores
from modules.config import API_URL

CLE = "cle_de_test_assez_longue_pour_hs256_32_octets"

# Tous les tests de ce fichier sont des tests d'intégration
pytestmark = pytest.mark.integration

# Le client de test qui joue le rôle du serveur
serveur = TestClient(app)


@pytest.fixture(autouse=True)
def api_branchee(monkeypatch, tmp_path):
    """
    Avant chaque test :
    - une clé secrète commune au client et à l'API ;
    - les appels réseau du client (requests) sont envoyés à la vraie API ;
    - le modèle "abc" appartient à l'utilisateur et son dataset est autorisé.
    """
    monkeypatch.setenv("JWT_SECRET", CLE)

    # --- Le client appelle requests.request / requests.get : on les redirige vers l'API
    def vers_l_api(methode, url, **options):
        chemin = url.removeprefix(API_URL)  # "http://localhost:8000/health" -> "/health"
        return serveur.request(methode, chemin, json=options.get("json"), headers=options.get("headers"))

    def vers_l_api_get(url, **options):
        return vers_l_api("GET", url, **options)

    monkeypatch.setattr(requests, "request", vers_l_api)
    monkeypatch.setattr(requests, "get", vers_l_api_get)

    # --- Un modèle qui appartient à l'utilisateur, avec un dataset autorisé
    dataset = str(tmp_path / "dataset_a")
    run = SimpleNamespace(data=SimpleNamespace(params={"dataset": dataset}))
    monkeypatch.setattr(scores, "DATASETS_PATH", str(tmp_path))
    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: run)
    monkeypatch.setattr(modeles, "verifier_proprietaire", lambda run_id, utilisateur: None)
    monkeypatch.setattr(modeles, "chemins_datasets_autorises", lambda utilisateur: {"dataset_a": dataset})
    monkeypatch.setattr(mlflow_run, "lire_seuil_stocke", lambda run_id: {"seuil": 1.0})
    monkeypatch.setattr(modeles, "verifier_cube", lambda utilisateur, dataset, split, nom_cube: "/datasets/Avoine")


# ---------------------------------------------------------------------------
# Une fonction du client par route utilisée par l'application
# ---------------------------------------------------------------------------

def test_api_disponible():
    """GET /health : le client sait que l'API répond."""
    assert api_client.api_disponible() is True


def test_lire_evaluation(monkeypatch):
    """GET /evaluation/{run_id} : le client reçoit le seuil et le test."""
    resultat = {"run_id": "abc", "seuil": {"seuil": -0.42}, "test": None}
    monkeypatch.setattr(mlflow_run, "lire_evaluation_stockee", lambda run_id: resultat)

    assert api_client.lire_evaluation("abc", "alice") == resultat


def test_lancer_evaluation_transmet_l_utilisateur_du_jeton(monkeypatch):
    """POST /evaluation/{run_id}/{etape} : l'API retrouve "alice" grâce au jeton du client."""
    recu = {}
    monkeypatch.setattr(
        modeles.calculs, "lancer_calcul",
        lambda run_id, etape, fraction, utilisateur: recu.update(
            run_id=run_id, etape=etape, fraction=fraction, utilisateur=utilisateur) or "j1",
    )

    reponse = api_client.lancer_evaluation("alice", "abc", "seuil", fraction_test=40)

    assert reponse["job_id"] == "j1"
    assert recu == {"run_id": "abc", "etape": "seuil", "fraction": 40, "utilisateur": "alice"}


def test_arreter_evaluation(monkeypatch):
    """POST /evaluation/{run_id}/{etape}/arreter : l'arrêt est demandé."""
    monkeypatch.setattr(modeles.calculs, "arreter_calcul", lambda run_id, etape: True)

    assert api_client.arreter_evaluation("alice", "abc", "seuil")["arret_demande"] is True


def test_lire_figure(monkeypatch):
    """GET /evaluation/{run_id}/figure/{etape} : le client reçoit les octets de l'image."""
    monkeypatch.setattr(mlflow_run, "lire_figure", lambda run_id, etape: b"png")

    assert api_client.lire_figure("alice", "abc", "test") == b"png"


def test_lister_cubes_autorises(monkeypatch):
    """GET /inference/cube/{run_id}/cubes : le client reçoit la liste des cubes."""
    datasets = [{"dataset": "Avoine", "modele": True, "cubes": [{"split": "test", "nom_cube": "c1", "role": "test"}]}]
    monkeypatch.setattr(modeles, "lister_cubes_autorises", lambda run_id, utilisateur: datasets)

    assert api_client.lister_cubes_autorises("alice", "abc") == {"run_id": "abc", "datasets": datasets}


def test_lancer_inference_cube(monkeypatch):
    """POST /inference/cube/{run_id} : le client envoie le dataset, le split et le cube."""
    recu = {}
    monkeypatch.setattr(
        modeles.calculs, "lancer_inference_cube",
        lambda run_id, dataset, split, nom_cube, utilisateur: recu.update(
            dataset=dataset, split=split, nom_cube=nom_cube, utilisateur=utilisateur) or "j2",
    )

    reponse = api_client.lancer_inference_cube("alice", "abc", "Avoine", "test", "cube_1")

    assert reponse["job_id"] == "j2"
    # Le dataset transmis au calcul est le chemin complet trouvé par la vérification
    assert recu == {"dataset": "/datasets/Avoine", "split": "test", "nom_cube": "cube_1", "utilisateur": "alice"}


def test_arreter_inference_cube(monkeypatch):
    """POST /inference/cube/{run_id}/arreter : l'arrêt est demandé."""
    monkeypatch.setattr(modeles.calculs, "arreter_inference_cube", lambda run_id: True)

    assert api_client.arreter_inference_cube("alice", "abc")["arret_demande"] is True


def test_lire_carte_cube(monkeypatch):
    """GET /inference/cube/{run_id}/carte : le client reçoit les octets de l'image."""
    monkeypatch.setattr(modeles.calculs, "lire_carte_cube", lambda run_id: b"png")

    assert api_client.lire_carte_cube("alice", "abc") == b"png"


# ---------------------------------------------------------------------------
# Les refus de l'API vus depuis l'application
# ---------------------------------------------------------------------------

def test_un_jeton_signe_avec_une_autre_cle_est_refuse(monkeypatch):
    """Si le client et l'API n'ont pas la même clé, l'application reçoit un message clair."""
    # Le client fabrique un jeton avec une autre clé que celle de l'API
    autre_cle = "une_autre_cle_secrete_assez_longue_32_octets"
    monkeypatch.setattr(api_client, "creer_token", lambda utilisateur: jwt.encode({"sub": utilisateur}, autre_cle, algorithm="HS256"))

    with pytest.raises(ErreurApi) as erreur:
        api_client.lire_evaluation("abc", "alice")

    assert "401" in str(erreur.value)


def test_un_modele_d_un_autre_utilisateur_est_refuse_avec_un_message(monkeypatch):
    """Un refus de l'API (403) devient une ErreurApi avec le message à afficher."""
    def refuse(run_id, utilisateur):
        raise PermissionError("Ce modèle appartient à un autre utilisateur.")

    monkeypatch.setattr(modeles, "verifier_proprietaire", refuse)

    with pytest.raises(ErreurApi) as erreur:
        api_client.lire_evaluation("abc", "alice")

    assert "autre utilisateur" in str(erreur.value)
    assert "403" in str(erreur.value)
