"""
modules/api_client.py

Appels de l'application Streamlit vers l'API d'inférence.

À chaque appel, on fabrique un jeton JWT tout neuf avec le nom de l'utilisateur
connecté : il n'y a donc rien à stocker ni à renouveler, et le jeton n'est
jamais expiré au moment de l'envoi. Le jeton reste côté serveur : le
navigateur de l'utilisateur ne le voit pas.

Ce module n'importe jamais Streamlit. Quand l'API répond par une erreur ou ne
répond pas, les fonctions lèvent une ErreurApi dont le message est prêt à
être affiché à l'utilisateur.
"""

import requests

from api.auth import creer_token
from modules.config import API_URL

# Secondes d'attente maximum. Les appels qui lisent les datasets ou MLflow (liste des
# cubes, figures, carte) peuvent être longs.
DELAI_COURT = 5
DELAI_LONG = 120


class ErreurApi(Exception):
    """Une erreur de l'API, avec un message à afficher à l'utilisateur."""


def appeler_api(methode: str, chemin: str, utilisateur: str, donnees=None, delai=DELAI_COURT,
                brut=False):
    """
    Envoie une demande à l'API avec un jeton neuf, et renvoie la réponse (JSON).
    Avec brut=True, renvoie le contenu tel quel (octets), par exemple une image.

    Lève ErreurApi si l'API ne répond pas ou renvoie une erreur.
    """
    # Un jeton neuf à chaque appel (le renouvellement de l'authentification)
    try:
        jeton = creer_token(utilisateur)
    except RuntimeError as erreur:
        raise ErreurApi(f"Authentification impossible : {erreur}")

    try:
        reponse = requests.request(
            methode,
            API_URL + chemin,
            json=donnees,
            headers={"Authorization": f"Bearer {jeton}"},
            timeout=delai,
        )
    except requests.exceptions.RequestException:
        raise ErreurApi("L'API ne répond pas. Réessayez dans un instant ou prévenez l'administrateur.")

    # 200 : réponse normale. 202 : calcul accepté et lancé en arrière-plan.
    if reponse.status_code in (200, 202):
        return reponse.content if brut else reponse.json()

    # Erreur 500 ou plus : c'est un problème de l'API, pas de la demande
    if reponse.status_code >= 500:
        raise ErreurApi(
            f"Erreur interne de l'API (code {reponse.status_code}). Prévenez l'administrateur."
        )

    # L'API explique l'erreur dans "detail" (un texte, ou une liste pour un 422 de FastAPI)
    try:
        detail = reponse.json().get("detail")
    except ValueError:
        detail = None
    if not isinstance(detail, str):
        detail = "Demande incorrecte."
    raise ErreurApi(f"{detail} (code {reponse.status_code})")


def api_disponible() -> bool:
    """Indique si l'API répond sur /health (route sans jeton)."""
    try:
        return requests.get(API_URL + "/health", timeout=DELAI_COURT).status_code == 200
    except requests.exceptions.RequestException:
        return False


def lire_evaluation(run_id: str, utilisateur: str) -> dict:
    """Lit le seuil et les métriques du test d'un modèle (route /evaluation)."""
    return appeler_api("GET", f"/evaluation/{run_id}", utilisateur)


def lancer_evaluation(utilisateur, run_id, etape, fraction_test=100) -> dict:
    """
    Demande à l'API de lancer le calcul du seuil ou du test (route
    POST /evaluation/{run_id}/{etape}). L'API répond tout de suite, le calcul
    continue en arrière-plan.
    """
    return appeler_api(
        "POST", f"/evaluation/{run_id}/{etape}", utilisateur,
        donnees={"fraction_test": fraction_test},
    )


def arreter_evaluation(utilisateur, run_id, etape) -> dict:
    """Demande à l'API d'arrêter le calcul en cours (route .../arreter)."""
    return appeler_api("POST", f"/evaluation/{run_id}/{etape}/arreter", utilisateur)


def lire_figure(utilisateur, run_id, etape) -> bytes:
    """Récupère l'image PNG de la figure d'une étape (route .../figure/{etape})."""
    return appeler_api(
        "GET", f"/evaluation/{run_id}/figure/{etape}", utilisateur, brut=True, delai=DELAI_LONG
    )


def lister_cubes_autorises(utilisateur, run_id) -> dict:
    """Demande à l'API les cubes des datasets autorisés pour l'utilisateur (route .../cubes)."""
    return appeler_api("GET", f"/inference/cube/{run_id}/cubes", utilisateur, delai=DELAI_LONG)


def lancer_inference_cube(utilisateur, run_id, dataset, split, nom_cube) -> dict:
    """
    Demande à l'API d'analyser un cube entier avec ce modèle (route
    POST /inference/cube/{run_id}). L'API répond tout de suite, le calcul
    continue en arrière-plan.
    """
    return appeler_api(
        "POST", f"/inference/cube/{run_id}", utilisateur,
        donnees={"dataset": dataset, "split": split, "nom_cube": nom_cube},
    )


def arreter_inference_cube(utilisateur, run_id) -> dict:
    """Demande à l'API d'arrêter l'analyse de cube en cours (route .../arreter)."""
    return appeler_api("POST", f"/inference/cube/{run_id}/arreter", utilisateur)


def lire_carte_cube(utilisateur, run_id) -> bytes:
    """Récupère l'image PNG de la carte du dernier cube analysé (route .../carte)."""
    return appeler_api(
        "GET", f"/inference/cube/{run_id}/carte", utilisateur, brut=True, delai=DELAI_LONG
    )
