"""
modules/apprentissage/etape_dataset.py

Étape 1 de la page Apprentissage : choix du dataset.
"""

from modules.datasets.exploration_dataset import get_datasets_autorises
from modules.datasets.stats import calculer_stats


def lister_datasets_complets(users, username: str) -> list:
    """
    Renvoie les chemins des datasets autorisés pour l'utilisateur dont
    l'état est Complet (voir la page Gestion des BDD).

    Renvoie une liste vide si l'utilisateur n'a aucun accès ou si aucun
    dataset n'est complet.
    """
    chemins = get_datasets_autorises(users, username)
    return [c for c in chemins if calculer_stats(c)["etat"] == "Complet"]


def verifier_acces_dataset(users, username: str, chemin_dataset) -> None:
    """
    Vérifie, au moment de lancer un calcul, que l'utilisateur a encore le droit
    d'utiliser ce dataset et qu'il est toujours Complet.

    Les droits sont relus dans la base : l'administrateur peut les avoir
    retirés pendant que la page était ouverte.

    Lève PermissionError si le dataset ne peut pas être utilisé.
    """
    chemin = str(chemin_dataset)
    autorise = bool(username) and chemin in get_datasets_autorises(users, username)

    # L'état du dataset n'est lu que si l'utilisateur y a droit
    if not autorise or calculer_stats(chemin)["etat"] != "Complet":
        raise PermissionError(
            "Vous n'avez plus accès à ce dataset, ou il n'est plus complet. "
            "Revenez à l'étape Dataset."
        )


def resume_dataset(chemin_dataset: str) -> dict:
    """
    Renvoie un petit résumé d'un dataset : nombre total de cubes, nombre
    de cubes annotés et nombre de cubes par split.
    """
    stats = calculer_stats(chemin_dataset)
    return {
        "total_cubes": stats["total_cubes"],
        "annotes": stats["annotes"],
        "cubes_par_split": stats["cubes_par_split"],
    }