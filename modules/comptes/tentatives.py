"""
modules/comptes/tentatives.py

Limite les essais de connexion : après 5 échecs sur un même identifiant, la
connexion est bloquée pendant 15 minutes.

Les échecs sont comptés dans la collection MongoDB "tentatives_connexion",
avec un document par identifiant. Le document est oublié 15 minutes après le
dernier échec, et dès que la personne réussit à se connecter.

Ce module n'importe jamais Streamlit.
"""

import math
from datetime import datetime, timedelta, timezone

from modules.db_mongo import get_db

# Nombre d'échecs qui déclenche le blocage
MAX_ECHECS = 5

# Durée du blocage
DUREE_BLOCAGE = timedelta(minutes=15)


def get_tentatives_collection():
    """
    Renvoie la collection "tentatives_connexion".

    L'index "expireAfterSeconds" demande à MongoDB de supprimer tout seul les
    documents expirés. La demande est sans effet si l'index existe déjà.
    """
    tentatives = get_db()["tentatives_connexion"]
    tentatives.create_index("expire_le", expireAfterSeconds=0)
    return tentatives


def _lire(tentatives, username: str):
    """
    Renvoie le document de cet identifiant, ou None s'il n'existe pas ou s'il
    a expiré (MongoDB ne l'efface pas forcément à la seconde près).
    """
    document = tentatives.find_one({"_id": username})
    if document is None:
        return None
    # MongoDB renvoie une date sans fuseau horaire : elle est en UTC
    expiration = document["expire_le"].replace(tzinfo=timezone.utc)
    if expiration <= datetime.now(timezone.utc):
        tentatives.delete_one({"_id": username})
        return None
    return document


def minutes_de_blocage(tentatives, username: str) -> int:
    """
    Renvoie le nombre de minutes de blocage restantes pour cet identifiant,
    ou 0 s'il n'est pas bloqué.
    """
    document = _lire(tentatives, username)
    if document is None or document["echecs"] < MAX_ECHECS:
        return 0
    expiration = document["expire_le"].replace(tzinfo=timezone.utc)
    secondes = (expiration - datetime.now(timezone.utc)).total_seconds()
    # Arrondi au-dessus : 30 secondes restantes s'affichent "1 minute"
    return math.ceil(secondes / 60)


def noter_echec(tentatives, username: str) -> None:
    """Ajoute un échec et repousse la date d'oubli de 15 minutes."""
    # _lire efface d'abord un ancien document expiré : on repart alors de zéro
    _lire(tentatives, username)
    # "$inc" ajoute 1 ; "upsert" crée le document s'il n'existe pas
    tentatives.update_one(
        {"_id": username},
        {
            "$inc": {"echecs": 1},
            "$set": {"expire_le": datetime.now(timezone.utc) + DUREE_BLOCAGE},
        },
        upsert=True,
    )


def effacer_echecs(tentatives, username: str) -> None:
    """Remet le compteur à zéro (après une connexion réussie)."""
    tentatives.delete_one({"_id": username})
