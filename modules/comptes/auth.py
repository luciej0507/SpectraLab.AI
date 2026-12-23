"""
auth.py : Authentification des utilisateurs.

Vérifie les identifiants saisis contre ceux stockés dans MongoDB, et gère
la session Streamlit (qui est connecté, avec quel rôle).
"""

from typing import Optional

import bcrypt
import streamlit as st

from modules import journal_securite
from modules.comptes.sessions import (
    NOM_COOKIE,
    creer_session,
    get_sessions_collection,
    lire_session,
    supprimer_session,
)
from modules.comptes.tentatives import (
    effacer_echecs,
    get_tentatives_collection,
    minutes_de_blocage,
    noter_echec,
)
from modules.comptes.users import TAILLE_MAX_MOT_DE_PASSE
from modules.db_mongo import get_users_collection


def minutes_avant_nouvel_essai(username: str) -> int:
    """Minutes de blocage restantes pour cet identifiant (0 s'il n'est pas bloqué)."""
    return minutes_de_blocage(get_tentatives_collection(), username)


def authenticate(username: str, password: str) -> Optional[dict]:
    """
    Vérifie les identifiants, en limitant le nombre d'essais.

    Retourne le document utilisateur si les identifiants sont corrects, sinon
    None. Après 5 échecs, l'identifiant est bloqué 15 minutes : même le bon mot
    de passe est alors refusé.
    """
    tentatives = get_tentatives_collection()
    if minutes_de_blocage(tentatives, username) > 0:
        journal_securite.noter("connexion_bloquee", username)
        return None

    user = _verifier_identifiants(username, password)
    # Les échecs sont comptés même pour un identifiant inconnu : le message de
    # blocage ne permet donc pas de deviner quels comptes existent
    if user is None:
        noter_echec(tentatives, username)
        journal_securite.noter("connexion_echec", username)
    else:
        effacer_echecs(tentatives, username)
    return user


def _verifier_identifiants(username: str, password: str) -> Optional[dict]:
    """
    Vérifie le couple username / password.

    Retourne le document utilisateur (dict) si les identifiants sont
    corrects, sinon None. Ne dit jamais si c'est le username ou le mot de
    passe qui est fautif : message générique, pour ne pas donner 
    d'indice à quelqu'un qui tenterait de deviner un compte.
    """
    users = get_users_collection()
    user = users.find_one({"username": username})

    if user is None:
        return None

    # Compte en attente (pas encore de mot de passe défini par l'admin) :
    # connexion refusée, avec le même message générique que les autres échecs.
    if not user.get("password_hash"):
        return None

    stored_hash = user["password_hash"].encode("utf-8")
    # On coupe à 72 octets, la limite de bcrypt : un mot de passe trop long
    # ne fait plus planter la page, et les anciens comptes continuent de marcher
    entered_password = password.encode("utf-8")[:TAILLE_MAX_MOT_DE_PASSE]

    if bcrypt.checkpw(entered_password, stored_hash):
        return user

    return None


def authenticate_with_role(username: str, password: str, expected_role: str) -> Optional[dict]:
    """
    Authentifie l'utilisateur et vérifie qu'il a bien le rôle attendu.
    Renvoie le user si les identifiants sont corrects et que le rôle
    correspond, sinon None.
    """
    user = authenticate(username, password)
    if user is not None and user.get("role") == expected_role:
        return user
    return None


def login_user(user: dict) -> None:
    """
    Enregistre l'utilisateur connecté dans la session Streamlit.

    La session est d'abord vidée : si quelqu'un se connecte sans s'être
    déconnecté avant, rien ne reste de la session précédente.

    Une session est aussi créée en base, pour rester connecté après un F5.
    Le cookie sera écrit par l'en-tête de la page suivante (ui/topnav.py).
    """
    st.session_state.clear()
    _remplir_session(user)
    jeton = creer_session(get_sessions_collection(), user["_id"])
    st.session_state["jeton_session"] = jeton
    st.session_state["cookie_a_ecrire"] = jeton
    journal_securite.noter("connexion_ok", user["username"])


def _remplir_session(user: dict) -> None:
    """Note dans la session Streamlit qui est connecté, et avec quel rôle."""
    st.session_state["logged_in"] = True
    st.session_state["username"] = user["username"]
    st.session_state["role"] = user["role"]


def restaurer_session() -> None:
    """
    À appeler au début de chaque page.

    - Après un F5, st.session_state est vide : on lit le cookie pour retrouver
      la personne connectée.
    - Sinon, on vérifie que la session n'a pas expiré et que le compte existe
      toujours. Le rôle est relu dans la base.
    """
    if is_logged_in():
        jeton = st.session_state.get("jeton_session")
        if not jeton:
            return
    else:
        jeton = st.context.cookies.get(NOM_COOKIE)
        if not jeton:
            return

    user = None
    user_id = lire_session(get_sessions_collection(), jeton)
    if user_id is not None:
        user = get_users_collection().find_one({"_id": user_id})

    if user is None or not user.get("password_hash"):
        # Session expirée ou fermée, ou compte supprimé : on déconnecte
        if is_logged_in():
            st.session_state.clear()
        return

    _remplir_session(user)
    st.session_state["jeton_session"] = jeton


def logout_user() -> None:
    """
    Déconnecte l'utilisateur courant en vidant toute la session.

    On vide tout, et pas seulement quelques clés : ainsi, aucune donnée des
    pages (dataset choisi, import en cours, messages...) ne reste visible
    pour la personne qui se connectera ensuite dans le même onglet.

    La session est aussi supprimée en base : l'ancien cookie ne sert plus à rien.
    """
    jeton = st.session_state.get("jeton_session")
    if jeton:
        supprimer_session(get_sessions_collection(), jeton)
    st.session_state.clear()


def is_logged_in() -> bool:
    """True si un utilisateur est actuellement connecté dans cette session."""
    return st.session_state.get("logged_in", False)


def get_current_role() -> Optional[str]:
    """Retourne le rôle de l'utilisateur connecté ("admin"/"user"), ou None."""
    return st.session_state.get("role")


def require_role(expected_role: str) -> None:
    """
    Protège une page : arrête son exécution si l'utilisateur n'est pas
    connecté avec le bon rôle. À appeler tout en haut d'une page protégée.
    """
    if not is_logged_in() or get_current_role() != expected_role:
        st.error("Accès refusé. Veuillez vous connecter avec le compte adéquat.")
        st.stop()