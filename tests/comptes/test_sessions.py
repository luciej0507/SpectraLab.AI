"""
tests/comptes/test_sessions.py : rester connecté après un rechargement de page.

Les collections MongoDB sont remplacées par des fausses (mongomock), et les
cookies du navigateur par un simple dictionnaire.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import mongomock
import pytest
import streamlit as st

from modules.comptes import auth, sessions as module_sessions


@pytest.fixture
def decor(monkeypatch, users, session_state):
    """Un compte "alice", une fausse collection "sessions" et de faux cookies."""
    sessions = mongomock.MongoClient().db.sessions
    cookies = {}
    user_id = users.insert_one(
        {"username": "alice", "role": "user", "password_hash": "hash_bidon"}
    ).inserted_id
    monkeypatch.setattr(auth, "get_users_collection", lambda: users)
    monkeypatch.setattr(auth, "get_sessions_collection", lambda: sessions)
    monkeypatch.setattr(st, "context", SimpleNamespace(cookies=cookies))
    return SimpleNamespace(
        users=users, sessions=sessions, cookies=cookies,
        etat=session_state, user_id=user_id,
    )


def connecter(decor):
    """Connecte alice et renvoie le jeton que le navigateur garderait."""
    auth.login_user(decor.users.find_one({"_id": decor.user_id}))
    return decor.etat["jeton_session"]


def recharger(decor, jeton):
    """Simule un F5 : la session Streamlit est vide, le cookie est toujours là."""
    decor.etat.clear()
    decor.cookies[module_sessions.NOM_COOKIE] = jeton
    auth.restaurer_session()


def test_le_jeton_n_est_pas_enregistre_en_clair(decor):
    """La base ne contient que l'empreinte du jeton."""
    jeton = connecter(decor)

    assert decor.sessions.find_one()["_id"] != jeton


def test_on_reste_connecte_apres_un_rechargement(decor):
    """Le cookie permet de retrouver le compte et son rôle."""
    jeton = connecter(decor)

    recharger(decor, jeton)

    assert auth.is_logged_in() is True
    assert decor.etat["username"] == "alice"
    assert auth.get_current_role() == "user"


def test_un_faux_cookie_ne_connecte_pas(decor):
    """Un jeton inventé est refusé."""
    recharger(decor, "jeton_invente")

    assert auth.is_logged_in() is False


def test_une_session_expiree_ne_connecte_pas(decor):
    """Après la date d'expiration, il faut se reconnecter."""
    jeton = connecter(decor)
    hier = datetime.now(timezone.utc) - timedelta(days=1)
    decor.sessions.update_many({}, {"$set": {"expire_le": hier}})

    recharger(decor, jeton)

    assert auth.is_logged_in() is False


def test_une_page_ouverte_est_deconnectee_a_l_expiration(decor):
    """Sans recharger : la session expirée est coupée au changement de page."""
    connecter(decor)
    hier = datetime.now(timezone.utc) - timedelta(days=1)
    decor.sessions.update_many({}, {"$set": {"expire_le": hier}})

    auth.restaurer_session()

    assert auth.is_logged_in() is False


def test_apres_une_deconnexion_le_cookie_ne_sert_plus(decor):
    """La session est supprimée en base à la déconnexion."""
    jeton = connecter(decor)
    auth.logout_user()

    recharger(decor, jeton)

    assert auth.is_logged_in() is False


def test_un_compte_supprime_est_deconnecte(decor):
    """Si l'administrateur supprime le compte, le cookie ne sert plus."""
    jeton = connecter(decor)
    decor.users.delete_one({"_id": decor.user_id})

    recharger(decor, jeton)

    assert auth.is_logged_in() is False


def test_le_role_est_relu_dans_la_base(decor):
    """Un changement de rôle est pris en compte à la page suivante."""
    connecter(decor)
    decor.users.update_one({"_id": decor.user_id}, {"$set": {"role": "admin"}})

    auth.restaurer_session()

    assert auth.get_current_role() == "admin"
