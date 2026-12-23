"""
tests/comptes/test_auth.py : tests de modules/comptes/auth.py.

Deux éléments sont remplacés pendant les tests (avec monkeypatch) :
- get_users_collection : renvoie la fausse collection mongomock au lieu de
  se connecter à la vraie base MongoDB
- st.session_state : simple dictionnaire (fixture session_state du conftest)
"""

from datetime import datetime, timedelta, timezone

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


@pytest.fixture(autouse=True)
def tentatives(monkeypatch):
    """Fausse collection des échecs de connexion."""
    collection = mongomock.MongoClient().db.tentatives_connexion
    monkeypatch.setattr(auth, "get_tentatives_collection", lambda: collection)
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

def echouer(username, nombre):
    """Fait plusieurs essais avec un mauvais mot de passe."""
    for _ in range(nombre):
        auth.authenticate(username, "mauvais")


def test_blocage_apres_5_echecs(comptes):
    """Une fois bloqué, même le bon mot de passe est refusé."""
    echouer("alice", 5)

    assert auth.authenticate("alice", "secret123") is None
    assert auth.minutes_avant_nouvel_essai("alice") == 15
    # Les autres comptes ne sont pas touchés
    assert auth.authenticate("admin1", "adminpass") is not None


def test_le_journal_note_connexion_echec_blocage_et_succes(comptes, journal_securite_factice):
    echouer("alice", 5)
    auth.authenticate("alice", "secret123")
    tentatives = auth.get_tentatives_collection()
    tentatives.delete_one({"_id": "alice"})
    auth.login_user(comptes.find_one({"username": "alice"}))

    evenements = [e["evenement"] for e in journal_securite_factice.find({})]
    assert evenements == ["connexion_echec"] * 5 + ["connexion_bloquee", "connexion_ok"]
    assert all(e["auteur"] == "alice" for e in journal_securite_factice.find({}))


def test_le_journal_ne_contient_pas_le_mot_de_passe(comptes, journal_securite_factice):
    auth.authenticate("alice", "mauvais_mdp_unique")

    assert "mauvais_mdp_unique" not in str(list(journal_securite_factice.find({})))


def test_une_connexion_reussie_remet_le_compteur_a_zero(comptes):
    echouer("alice", 4)
    assert auth.authenticate("alice", "secret123") is not None
    echouer("alice", 4)

    assert auth.minutes_avant_nouvel_essai("alice") == 0


def test_le_blocage_prend_fin(comptes, tentatives):
    echouer("alice", 5)
    # On simule le temps qui passe en mettant la date d'expiration dans le passé
    hier = datetime.now(timezone.utc) - timedelta(days=1)
    tentatives.update_one({"_id": "alice"}, {"$set": {"expire_le": hier}})

    assert auth.authenticate("alice", "secret123") is not None


def test_identifiant_inconnu_bloque_de_la_meme_facon(comptes):
    echouer("inconnu", 5)

    assert auth.minutes_avant_nouvel_essai("inconnu") == 15


def test_authenticate_mot_de_passe_trop_long_ne_plante_pas(comptes):
    """Un mot de passe de plus de 72 octets est simplement refusé."""
    assert auth.authenticate("alice", "x" * 200) is None

def test_authenticate_bons_identifiants(comptes):
    """Les bons identifiants renvoient le document de l'utilisateur."""
    user = auth.authenticate("alice", "secret123")

    assert user is not None
    assert user["username"] == "alice"
    assert user["role"] == "user"


@pytest.mark.parametrize(
    "username, mot_de_passe",
    [
        ("alice", "mauvais"),       # mauvais mot de passe
        ("alice", ""),              # mot de passe vide
        ("inconnu", "secret123"),   # username qui n'existe pas
        ("Alice", "secret123"),     # le username est sensible à la casse
    ],
    ids=["mauvais mot de passe", "mot de passe vide", "utilisateur inconnu", "casse différente"],
)
def test_authenticate_identifiants_refuses(comptes, username, mot_de_passe):
    """Des identifiants incorrects renvoient None (la connexion est refusée)."""
    assert auth.authenticate(username, mot_de_passe) is None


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


# ---------------------------------------------------------------------------
# login_user, logout_user, is_logged_in, get_current_role
# ---------------------------------------------------------------------------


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
