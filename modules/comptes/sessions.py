"""
modules/comptes/sessions.py

Sessions de connexion : elles permettent de rester connecté quand on recharge
la page (F5).

Principe :
  1. à la connexion, on fabrique un code aléatoire (le "jeton") ;
  2. le navigateur le garde dans un cookie ;
  3. MongoDB garde seulement une empreinte de ce jeton, le compte concerné et
     la date d'expiration. Quelqu'un qui lirait la base ne pourrait donc pas
     réutiliser le jeton.

Ce module n'importe jamais Streamlit.
"""

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

from modules.db_mongo import get_db

# Nom du cookie dans le navigateur
NOM_COOKIE = "spectralab_session"

# Au bout de cette durée, il faut se reconnecter
DUREE_SESSION = timedelta(hours=8)


def get_sessions_collection():
    """
    Renvoie la collection "sessions".

    L'index "expireAfterSeconds" demande à MongoDB de supprimer tout seul les
    sessions expirées. La demande est sans effet si l'index existe déjà.
    """
    sessions = get_db()["sessions"]
    sessions.create_index("expire_le", expireAfterSeconds=0)
    return sessions


def empreinte(jeton: str) -> str:
    """Renvoie l'empreinte (SHA-256) d'un jeton : c'est elle qui est enregistrée."""
    return hashlib.sha256(jeton.encode("utf-8")).hexdigest()


def creer_session(sessions, user_id) -> str:
    """Crée une session pour ce compte et renvoie le jeton à mettre dans le cookie."""
    jeton = secrets.token_urlsafe(32)
    sessions.insert_one(
        {
            "_id": empreinte(jeton),
            "user_id": user_id,
            "expire_le": datetime.now(timezone.utc) + DUREE_SESSION,
        }
    )
    return jeton


def lire_session(sessions, jeton: str):
    """
    Renvoie l'identifiant du compte lié à ce jeton, ou None si la session
    n'existe pas ou a expiré.
    """
    if not jeton:
        return None
    session = sessions.find_one({"_id": empreinte(jeton)})
    if session is None:
        return None

    # MongoDB renvoie une date sans fuseau horaire : elle est en UTC
    expiration = session["expire_le"].replace(tzinfo=timezone.utc)
    if expiration <= datetime.now(timezone.utc):
        return None
    return session["user_id"]


def supprimer_session(sessions, jeton: str) -> None:
    """Supprime la session de ce jeton (déconnexion)."""
    if jeton:
        sessions.delete_one({"_id": empreinte(jeton)})


def supprimer_sessions_utilisateur(sessions, user_id, jeton_a_garder=None) -> None:
    """
    Supprime toutes les sessions d'un compte (après un changement de mot de passe).

    La session du jeton "jeton_a_garder" est conservée, s'il est fourni.
    """
    filtre = {"user_id": user_id}
    if jeton_a_garder:
        # "$ne" signifie "différent de"
        filtre["_id"] = {"$ne": empreinte(jeton_a_garder)}
    sessions.delete_many(filtre)
