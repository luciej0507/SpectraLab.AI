"""
tests/inference_api/test_api_client_cube.py : tests des appels de Streamlit vers
les routes d'analyse d'un cube (modules/api_client.py).

Aucune vraie API n'est lancée : requests.request est remplacé par une fausse réponse.
"""

import pytest
import requests

from modules import api_client
from modules.api_client import ErreurApi

CLE = "cle_de_test_assez_longue_pour_hs256_32_octets"


class FausseReponse:
    """Une fausse réponse de l'API."""

    def __init__(self, code, contenu):
        self.status_code = code
        self._contenu = contenu

    def json(self):
        return self._contenu

    @property
    def content(self):
        return self._contenu


@pytest.fixture(autouse=True)
def cle_secrete(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", CLE)


def fausse_api(monkeypatch, code, contenu):
    """Remplace requests.request. Renvoie la liste où sont notées les demandes reçues."""
    recues = []

    def fausse_demande(methode, url, **options):
        recues.append({"methode": methode, "url": url, **options})
        return FausseReponse(code, contenu)

    monkeypatch.setattr(requests, "request", fausse_demande)
    return recues


def test_lancer_envoie_le_dataset_le_split_et_le_cube(monkeypatch):
    recues = fausse_api(monkeypatch, 202, {"job_id": "j1"})

    reponse = api_client.lancer_inference_cube("alice", "abc", "Avoine", "val", "cube_1")

    assert reponse["job_id"] == "j1"
    assert recues[0]["methode"] == "POST"
    assert recues[0]["url"].endswith("/inference/cube/abc")
    assert recues[0]["json"] == {"dataset": "Avoine", "split": "val", "nom_cube": "cube_1"}


def test_lister_les_cubes(monkeypatch):
    recues = fausse_api(monkeypatch, 200, {"datasets": []})
    assert api_client.lister_cubes_autorises("alice", "abc") == {"datasets": []}
    assert recues[0]["methode"] == "GET"
    assert recues[0]["url"].endswith("/inference/cube/abc/cubes")


def test_arreter(monkeypatch):
    recues = fausse_api(monkeypatch, 200, {"arret_demande": True})
    assert api_client.arreter_inference_cube("alice", "abc")["arret_demande"] is True
    assert recues[0]["url"].endswith("/inference/cube/abc/arreter")


def test_lire_la_carte_renvoie_les_octets(monkeypatch):
    recues = fausse_api(monkeypatch, 200, b"png")
    assert api_client.lire_carte_cube("alice", "abc") == b"png"
    assert recues[0]["methode"] == "GET"
    assert recues[0]["url"].endswith("/inference/cube/abc/carte")


def test_un_calcul_deja_en_cours_donne_un_message_clair(monkeypatch):
    fausse_api(monkeypatch, 409, {"detail": "Un calcul est déjà en cours."})
    with pytest.raises(ErreurApi, match="déjà en cours"):
        api_client.lancer_inference_cube("alice", "abc", "Avoine", "test", "cube_1")
