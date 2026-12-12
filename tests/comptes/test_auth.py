"""
tests/comptes/test_auth.py : tests de modules/comptes/auth.py.

Deux éléments sont remplacés pendant les tests (avec monkeypatch) :
- get_users_collection : renvoie la fausse collection mongomock au lieu de
  se connecter à la vraie base MongoDB
- st.session_state : simple dictionnaire (fixture session_state du conftest)
"""

import mongomock
import bcrypt
import pytest
import streamlit as st

from modules.comptes import auth


@pytest.fixture(autouse=True)
def sessions(monkeypatch):
    """Fausse collection "sessions" : aucune connexion à la vraie base."""
    collection = mongomock.MongoClient().db.sessions
    monkeypatch.setattr(auth, "get_sessions_collection", lambda: collection)
    return collection


@pytest.fixture
def comptes(users, monkeypatch):
    """
    Prépare la fausse base avec deux comptes :
    - alice (rôle user, mot de passe "secret123")
    - admin1 (rôle admin, mot de passe "adminpass")
    et branche auth.py dessus.
    """
    # rounds=4 est le minimum de bcrypt : le hachage est quasi instantané
    for username, role, mot_de_passe in [
        ("alice", "user", "secret123"),
        ("admin1", "admin", "adminpass"),
    ]:
        hash_mdp = bcrypt.hashpw(mot_de_passe.encode("utf-8"), bcrypt.gensalt(rounds=4))
        users.insert_one(
            {
                "username": username,
                "password_hash": hash_mdp.decode("utf-8"),
                "role": role,
            }
        )

    # auth.py appellera cette fonction au lieu de la vraie
    monkeypatch.setattr(auth, "get_users_collection", lambda: users)
    return users


# ---------------------------------------------------------------------------
# authenticate
# ---------------------------------------------------------------------------

def test_authenticate_bons_identifiants(comptes):
    """Les bons identifiants renvoient le document de l'utilisateur."""
    user = auth.authenticate("alice", "secret123")

    assert user is not None
    assert user["username"] == "alice"
    assert user["role"] == "user"


def test_authenticate_mauvais_mot_de_passe(comptes):
    """Un mauvais mot de passe renvoie None."""
    assert auth.authenticate("alice", "mauvais") is None


def test_authenticate_mot_de_passe_vide(comptes):
    """Un mot de passe vide renvoie None."""
    assert auth.authenticate("alice", "") is None


def test_authenticate_utilisateur_inconnu(comptes):
    """Un username qui n'existe pas renvoie None."""
    assert auth.authenticate("inconnu", "secret123") is None


def test_authenticate_username_sensible_a_la_casse(comptes):
    """Le username est sensible à la casse : "Alice" n'est pas "alice"."""
    assert auth.authenticate("Alice", "secret123") is None


@pytest.mark.parametrize(
    "compte",
    [
        {"username": "attente", "role": "user", "password_hash": None},
        {"username": "attente", "role": "user"},
        {"username": "attente", "role": "user", "password_hash": ""},
    ],
    ids=["hash None", "hash absent", "hash vide"],
)
def test_authenticate_compte_en_attente(comptes, compte):
    """Un compte sans mot de passe (créé par import CSV) ne peut pas se connecter."""
    # dict(...) : on insère une copie, car insert_one ajoute un _id au dict
    comptes.insert_one(dict(compte))

    assert auth.authenticate("attente", "n'importe quoi") is None
    assert auth.authenticate("attente", "") is None
    assert auth.authenticate_with_role("attente", "n'importe quoi", "user") is None


# ---------------------------------------------------------------------------
# authenticate_with_role
# ---------------------------------------------------------------------------

def test_authenticate_with_role_bon_role(comptes):
    """Identifiants corrects et rôle attendu : le compte est renvoyé."""
    user = auth.authenticate_with_role("admin1", "adminpass", "admin")

    assert user is not None
    assert user["username"] == "admin1"


def test_authenticate_with_role_mauvais_role(comptes):
    """Identifiants corrects mais rôle différent : refusé."""
    assert auth.authenticate_with_role("alice", "secret123", "admin") is None
    assert auth.authenticate_with_role("admin1", "adminpass", "user") is None


def test_authenticate_with_role_mauvais_mot_de_passe(comptes):
    """Bon rôle mais mauvais mot de passe : refusé."""
    assert auth.authenticate_with_role("admin1", "mauvais", "admin") is None


# ---------------------------------------------------------------------------
# login_user, logout_user, is_logged_in, get_current_role
# ---------------------------------------------------------------------------

def test_etat_initial_non_connecte(session_state):
    """Sans connexion, personne n'est connecté et il n'y a pas de rôle."""
    assert auth.is_logged_in() is False
    assert auth.get_current_role() is None


def test_login_user_enregistre_la_session(session_state):
    """login_user remplit la session avec le username et le rôle."""
    auth.login_user({"_id": 1, "username": "alice", "role": "user"})

    assert session_state["logged_in"] is True
    assert session_state["username"] == "alice"
    assert session_state["role"] == "user"
    assert auth.is_logged_in() is True
    assert auth.get_current_role() == "user"


def test_logout_user_vide_toute_la_session(session_state):
    """logout_user vide toute la session, y compris les données sans rapport."""
    auth.login_user({"_id": 1, "username": "alice", "role": "user"})
    session_state["autre_donnee"] = "ne doit pas survivre"

    auth.logout_user()

    assert auth.is_logged_in() is False
    assert auth.get_current_role() is None
    assert "username" not in session_state
    # Toute la session est vidée : plus aucune donnée ne reste
    assert session_state == {}


def test_logout_user_efface_les_donnees_de_la_page_admin(session_state):
    """logout_user efface aussi le bilan d'import et le dernier compte créé."""
    auth.login_user({"_id": 1, "username": "admin1", "role": "admin"})
    session_state["import_result"] = {"crees": 3}
    session_state["ajout_created"] = {"username": "alice"}

    auth.logout_user()

    assert "import_result" not in session_state
    assert "ajout_created" not in session_state


def test_logout_user_sans_etre_connecte(session_state):
    """Se déconnecter quand on ne l'est pas ne provoque pas d'erreur."""
    auth.logout_user()

    assert auth.is_logged_in() is False


# ---------------------------------------------------------------------------
# require_role
# ---------------------------------------------------------------------------

class ArretPage(Exception):
    """Simule st.stop(), qui interrompt l'exécution de la page."""


@pytest.fixture
def messages_erreur(monkeypatch):
    """
    Remplace st.error et st.stop par des espions :
    - st.error range son message dans la liste renvoyée
    - st.stop lève ArretPage, comme le vrai qui arrête le script
    """
    messages = []

    def faux_stop():
        raise ArretPage()

    monkeypatch.setattr(st, "error", messages.append)
    monkeypatch.setattr(st, "stop", faux_stop)
    return messages


def test_require_role_non_connecte(session_state, messages_erreur):
    """Sans connexion, l'accès est refusé et la page s'arrête."""
    with pytest.raises(ArretPage):
        auth.require_role("admin")

    assert len(messages_erreur) == 1
    assert "refusé" in messages_erreur[0]


def test_require_role_mauvais_role(session_state, messages_erreur):
    """Un utilisateur connecté avec un autre rôle est refusé."""
    auth.login_user({"_id": 1, "username": "alice", "role": "user"})

    with pytest.raises(ArretPage):
        auth.require_role("admin")

    assert len(messages_erreur) == 1


def test_require_role_bon_role(session_state, messages_erreur):
    """Avec le bon rôle, la page continue : ni erreur ni arrêt."""
    auth.login_user({"_id": 1, "username": "admin1", "role": "admin"})

    auth.require_role("admin")

    assert messages_erreur == []