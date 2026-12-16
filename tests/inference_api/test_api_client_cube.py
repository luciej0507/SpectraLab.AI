"""
tests/inference_api/test_api_client_cube.py : tests des appels de Streamlit vers
les routes d'analyse d'un cube (modules/api_client.py).

Aucune vraie API n'est lancée : requests.request est remplacé par une fausse réponse.
"""

import pytest
import requests

from modules import api_client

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
