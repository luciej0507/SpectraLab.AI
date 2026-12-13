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


def test_un_jeton_neuf_a_chaque_appel(monkeypatch):
    """Chaque appel fabrique son propre jeton (renouvellement automatique)."""
    fausse_api(monkeypatch, 200, {})
    nombre = []
    monkeypatch.setattr(api_client, "creer_token", lambda utilisateur: nombre.append(1) or "jeton")

    api_client.lire_evaluation("abc", "alice")
    api_client.lire_evaluation("abc", "alice")

    assert len(nombre) == 2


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


def test_api_disponible(monkeypatch):
    """api_disponible renvoie True si /health répond 200, False si l'API est arrêtée."""
    monkeypatch.setattr(requests, "get", lambda url, **options: FausseReponse(200, {}))
    assert api_client.api_disponible() is True

    def panne(*args, **options):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr(requests, "get", panne)
    assert api_client.api_disponible() is False


def test_lancer_evaluation_envoie_la_fraction(monkeypatch):
    """Le lancement est un POST qui porte la fraction du test ; le code 202 est accepté."""
    recues = fausse_api(monkeypatch, 202, {"job_id": "j1"})
    reponse = api_client.lancer_evaluation("alice", "abc", "test", fraction_test=40)
    assert reponse == {"job_id": "j1"}
    assert recues[0]["methode"] == "POST"
    assert recues[0]["url"].endswith("/evaluation/abc/test")
    assert recues[0]["json"] == {"fraction_test": 40}


def test_arreter_evaluation(monkeypatch):
    recues = fausse_api(monkeypatch, 200, {"arret_demande": True})
    api_client.arreter_evaluation("alice", "abc", "seuil")
    assert recues[0]["url"].endswith("/evaluation/abc/seuil/arreter")


def test_lire_figure_renvoie_les_octets(monkeypatch):
    fausse_api(monkeypatch, 200, b"image")
    assert api_client.lire_figure("alice", "abc", "test") == b"image"


def test_calcul_deja_en_cours_donne_le_message_de_l_api(monkeypatch):
    fausse_api(monkeypatch, 409, {"detail": "Un calcul est déjà en cours."})
    with pytest.raises(ErreurApi, match="déjà en cours"):
        api_client.lancer_evaluation("alice", "abc", "seuil")

