"""
tests/inference_api/test_api_client.py : tests des appels de Streamlit vers l'API
(modules/api_client.py).

Aucune vraie API n'est lancée : requests.request est remplacé par une fausse
réponse. On vérifie le jeton envoyé, la réponse et les messages d'erreur.
"""

import jwt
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
    """Une clé secrète pour fabriquer les jetons."""
    monkeypatch.setenv("JWT_SECRET", CLE)


def fausse_api(monkeypatch, code, contenu):
    """Remplace requests.request. Renvoie la liste où sont notées les demandes reçues."""
    recues = []

    def fausse_demande(methode, url, **options):
        recues.append({"methode": methode, "url": url, **options})
        return FausseReponse(code, contenu)

    monkeypatch.setattr(requests, "request", fausse_demande)
    return recues


def test_le_jeton_contient_l_utilisateur(monkeypatch):
    """La demande porte un jeton valide au nom de l'utilisateur connecté."""
    recues = fausse_api(monkeypatch, 200, {"run_id": "abc"})

    api_client.lire_evaluation("abc", "alice")

    entete = recues[0]["headers"]["Authorization"]
    assert entete.startswith("Bearer ")
    contenu = jwt.decode(entete.removeprefix("Bearer "), CLE, algorithms=["HS256"])
    assert contenu["sub"] == "alice"


def test_lire_evaluation_renvoie_la_reponse(monkeypatch):
    """La réponse de l'API est renvoyée telle quelle."""
    fausse_api(monkeypatch, 200, {"run_id": "abc", "seuil": None, "test": None})
    assert api_client.lire_evaluation("abc", "alice")["run_id"] == "abc"


def test_erreur_403(monkeypatch):
    """Un modèle d'un autre utilisateur donne une ErreurApi avec le message de l'API."""
    fausse_api(monkeypatch, 403, {"detail": "Ce modèle appartient à un autre utilisateur."})
    with pytest.raises(ErreurApi) as erreur:
        api_client.lire_evaluation("abc", "alice")
    assert "autre utilisateur" in str(erreur.value)


def test_erreur_422_avec_liste(monkeypatch):
    """Quand "detail" est une liste (erreur de FastAPI), on affiche un message simple."""
    fausse_api(monkeypatch, 422, {"detail": [{"msg": "champ manquant"}]})
    with pytest.raises(ErreurApi) as erreur:
        api_client.lire_evaluation("abc", "alice")
    assert "Demande incorrecte" in str(erreur.value)


def test_erreur_500(monkeypatch):
    """Une erreur 500 est présentée comme un problème de l'API, pas de la demande."""
    fausse_api(monkeypatch, 500, "Internal Server Error")
    with pytest.raises(ErreurApi) as erreur:
        api_client.lire_evaluation("abc", "alice")
    assert "Erreur interne" in str(erreur.value)
    assert "incorrecte" not in str(erreur.value)


def test_api_arretee(monkeypatch):
    """Si l'API ne répond pas, le message le dit clairement."""
    def panne(*args, **options):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr(requests, "request", panne)
    with pytest.raises(ErreurApi) as erreur:
        api_client.lire_evaluation("abc", "alice")
    assert "ne répond pas" in str(erreur.value)


def test_cle_secrete_absente(monkeypatch):
    """Sans JWT_SECRET, l'erreur est claire (et aucune demande n'est envoyée)."""
    monkeypatch.delenv("JWT_SECRET")
    recues = fausse_api(monkeypatch, 200, {})
    with pytest.raises(ErreurApi):
        api_client.lire_evaluation("abc", "alice")
    assert recues == []


def test_calcul_deja_en_cours_donne_le_message_de_l_api(monkeypatch):
    fausse_api(monkeypatch, 409, {"detail": "Un calcul est déjà en cours."})
    with pytest.raises(ErreurApi, match="déjà en cours"):
        api_client.lancer_evaluation("alice", "abc", "seuil")
