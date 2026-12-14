"""
modules/journal_api.py

Journal des requêtes de l'API, stocké dans la collection MongoDB "journal_api".
Il sert au monitoring : nombre de requêtes, durée de réponse et erreurs.

Pour chaque requête, on note : la date, la méthode, la route, l'utilisateur,
le modèle (run_id), le code de réponse et la durée.

On ne note jamais le jeton ni le contenu de la demande. Les lignes de plus de
30 jours sont effacées automatiquement par MongoDB.
"""

import logging

import pymongo

from modules.db_mongo import get_db
from modules.jobs import maintenant

journal = logging.getLogger("api")

# Durée de conservation des lignes du journal
DUREE_CONSERVATION_JOURS = 30

# Temps maximum (en secondes) laissé à MongoDB pour écrire une ligne
DELAI_ECRITURE = 2

# Devient True quand on a essayé de créer l'index (une seule fois suffit)
_index_tente = False


def get_journal_collection():
    """Retourne la collection "journal_api" de la base de données."""
    return get_db()["journal_api"]


def _creer_index_date(collection):
    """
    Crée l'index qui efface les lignes trop anciennes.

    MongoDB supprime tout seul les lignes dont la date dépasse la durée de
    conservation. L'index n'est créé qu'une fois par démarrage de l'API.
    """
    global _index_tente
    if _index_tente:
        return
    _index_tente = True
    secondes = DUREE_CONSERVATION_JOURS * 24 * 60 * 60
    collection.create_index("date", expireAfterSeconds=secondes)


def noter_requete(methode, route, utilisateur, run_id, statut, duree_ms):
    """
    Ajoute une ligne au journal.

    Si MongoDB ne répond pas, on écrit seulement un avertissement : un problème
    de journal ne doit jamais empêcher l'API de répondre.
    """
    ligne = {
        "date": maintenant(),
        "methode": methode,
        "route": route,
        "utilisateur": utilisateur,
        "run_id": run_id,
        "statut": statut,
        "duree_ms": duree_ms,
    }
    try:
        with pymongo.timeout(DELAI_ECRITURE):
            collection = get_journal_collection()
            _creer_index_date(collection)
            collection.insert_one(ligne)
    except Exception as erreur:
        journal.warning("Requête non notée dans le journal : %s", erreur)
