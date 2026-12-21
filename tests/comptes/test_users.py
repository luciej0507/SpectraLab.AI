"""
tests/comptes/test_users.py : tests de modules/comptes/users.py.

Les messages d'erreur sont vérifiés avec un mot-clé (assert "mot" in message)
plutôt qu'avec le texte exact : les tests ne cassent pas si on corrige
les accents ou la formulation.
"""

from datetime import datetime

import bcrypt
import mongomock
import pytest
from pymongo.errors import DuplicateKeyError

from modules.comptes.sessions import creer_session, lire_session
from modules.comptes.users import (
    create_user,
    create_users_from_rows,
    delete_blocked_reason,
    delete_user,
    hash_password,
    is_password_pending,
    reset_password,
    update_user,
    update_users_from_rows,
    validate_new_password,
    validate_new_user,
    validate_user_update,
)


# ---------------------------------------------------------------------------
# hash_password
# ---------------------------------------------------------------------------

def test_hash_password_est_verifiable_avec_bcrypt():
    """Le hash produit correspond bien au mot de passe d'origine."""
    hashed = hash_password("secret123")

    assert hashed != "secret123"
    assert bcrypt.checkpw(b"secret123", hashed.encode("utf-8"))
    assert not bcrypt.checkpw(b"autre", hashed.encode("utf-8"))


# ---------------------------------------------------------------------------
# validate_new_user
# ---------------------------------------------------------------------------

def champs_valides(**surcharges) -> dict:
    """Champs d'un formulaire d'ajout valide, modifiables au cas par cas."""
    champs = {
        "nom": "Dupont",
        "prenom": "Marie",
        "username": "mdupont",
        "password": "secret123",
        "password_confirm": "secret123",
    }
    champs.update(surcharges)
    return champs


def test_validate_new_user_valide(users):
    """Un formulaire correct ne renvoie aucune erreur."""
    assert validate_new_user(**champs_valides(), users=users) is None


# parametrize : le même test est exécuté une fois par ligne du tableau
@pytest.mark.parametrize(
    "champ, mot_cle",
    [
        ("nom", "Le nom ne"),
        ("prenom", "Le pr"),
        ("username", "utilisateur"),
        ("password", "mot de passe"),
    ],
)
def test_validate_new_user_champ_vide(users, champ, mot_cle):
    """Chaque champ obligatoire vide est refusé (espaces seuls compris, sauf pour le mot de passe)."""
    # Le mot de passe n'est pas nettoyé avec strip() : des espaces y sont valides
    valeurs_vides = ("",) if champ == "password" else ("", "   ")

    for valeur_vide in valeurs_vides:
        # password_confirm est aligné pour que seul le champ testé pose problème
        surcharges = {champ: valeur_vide}
        if champ == "password":
            surcharges["password_confirm"] = valeur_vide
        message = validate_new_user(**champs_valides(**surcharges), users=users)

        assert message is not None
        assert "vide" in message
        assert mot_cle in message


def test_validate_new_user_mots_de_passe_differents(users):
    """Deux mots de passe différents sont refusés."""
    message = validate_new_user(
        **champs_valides(password_confirm="autre"), users=users
    )

    assert message is not None
    assert "correspondent" in message


def test_validate_new_user_username_deja_pris(users, creer_compte):
    """Un username déjà en base est refusé, même avec des espaces autour."""
    creer_compte("mdupont")

    for username in ("mdupont", "  mdupont  "):
        message = validate_new_user(**champs_valides(username=username), users=users)

        assert message is not None
        assert "existe" in message


# ---------------------------------------------------------------------------
# create_user
# ---------------------------------------------------------------------------

def test_create_user_insere_le_compte(users):
    """Le compte est inséré avec un mot de passe haché, jamais en clair."""
    resume = create_user(
        users,
        nom="  Dupont ",
        prenom="Marie",
        email="marie@exemple.fr",
        username=" mdupont ",
        password="secret123",
        role="user",
        datasets_access=["dataset_a"],
    )

    en_base = users.find_one({"username": "mdupont"})

    # Les espaces sont retirés
    assert en_base["nom"] == "Dupont"
    assert en_base["email"] == "marie@exemple.fr"
    assert en_base["datasets_access"] == ["dataset_a"]
    assert isinstance(en_base["created_at"], datetime)
    # Le mot de passe est haché et vérifiable
    assert en_base["password_hash"] != "secret123"
    assert bcrypt.checkpw(b"secret123", en_base["password_hash"].encode("utf-8"))
    # Le récapitulatif ne contient pas le hash
    assert "password_hash" not in resume
    assert resume["username"] == "mdupont"


def test_create_user_doublon_leve_une_erreur(users, creer_compte):
    """L'index unique de la base refuse un username déjà présent."""
    creer_compte("mdupont")

    with pytest.raises(DuplicateKeyError):
        create_user(users, "Dupont", "Marie", "", "mdupont", "secret123", "user", [])


# ---------------------------------------------------------------------------
# delete_blocked_reason
# ---------------------------------------------------------------------------

def test_delete_blocked_reason_son_propre_compte(users, creer_compte):
    """Un utilisateur ne peut pas supprimer son propre compte."""
    creer_compte("admin1", role="admin")
    cible = creer_compte("alice", role="user")

    message = delete_blocked_reason(users, cible, current_username="alice")

    assert message is not None
    assert "propre compte" in message


def test_delete_blocked_reason_dernier_admin(users, creer_compte):
    """Le dernier admin ne peut pas être supprimé."""
    dernier_admin = creer_compte("admin1", role="admin")

    message = delete_blocked_reason(users, dernier_admin, current_username="autre")

    assert message is not None
    assert "dernier" in message


@pytest.mark.parametrize("role", ["admin", "user"])
def test_delete_blocked_reason_suppression_autorisee(users, creer_compte, role):
    """Un admin (s'il en reste un autre) et un simple utilisateur peuvent être supprimés."""
    cible = creer_compte("cible", role=role)
    creer_compte("admin2", role="admin")

    assert delete_blocked_reason(users, cible, "admin2") is None


# ---------------------------------------------------------------------------
# delete_user
# ---------------------------------------------------------------------------

def test_delete_user(users, creer_compte):
    """Le compte est supprimé : True la première fois, False ensuite."""
    compte = creer_compte("alice")

    assert delete_user(users, compte["_id"]) is True
    assert users.find_one({"username": "alice"}) is None
    # Deuxième suppression : le compte n'existe plus
    assert delete_user(users, compte["_id"]) is False


# ---------------------------------------------------------------------------
# validate_user_update
# ---------------------------------------------------------------------------

def champs_modif_valides(**surcharges) -> dict:
    """Champs d'un formulaire de modification valide, modifiables au cas par cas."""
    champs = {
        "new_username": "alice",
        "new_nom": "Nom",
        "new_prenom": "Prénom",
        "new_role": "user",
        "nb_admins": 2,
    }
    champs.update(surcharges)
    return champs


def test_validate_user_update_username_pris_par_un_autre(users, creer_compte):
    """Reprendre le username d'un autre compte est refusé."""
    compte = creer_compte("alice")
    creer_compte("bob")

    message = validate_user_update(
        users, compte, **champs_modif_valides(new_username="bob")
    )

    assert message is not None
    assert "autre compte" in message


def test_validate_user_update_retirer_role_dernier_admin(users, creer_compte):
    """Le dernier admin ne peut pas devenir simple utilisateur."""
    dernier_admin = creer_compte("admin1", role="admin")

    message = validate_user_update(
        users,
        dernier_admin,
        **champs_modif_valides(new_username="admin1", new_role="user", nb_admins=1),
    )

    assert message is not None
    assert "dernier" in message


# ---------------------------------------------------------------------------
# update_user
# ---------------------------------------------------------------------------

def test_update_user_modifie_les_champs(users, creer_compte):
    """Les champs sont mis à jour en base (espaces retirés, email vide = None)."""
    compte = creer_compte("alice")

    resultat = update_user(
        users,
        compte["_id"],
        new_username=" alice2 ",
        new_nom=" Martin ",
        new_prenom="Alice",
        new_email="   ",
        new_role="admin",
        datasets_access=["dataset_a", "dataset_b"],
    )

    en_base = users.find_one({"_id": compte["_id"]})
    assert resultat is True
    assert en_base["username"] == "alice2"
    assert en_base["nom"] == "Martin"
    assert en_base["email"] is None
    assert en_base["role"] == "admin"
    assert en_base["datasets_access"] == ["dataset_a", "dataset_b"]


# ---------------------------------------------------------------------------
# validate_new_password
# ---------------------------------------------------------------------------


def test_validate_new_password_vide():
    """Un mot de passe vide est refusé."""
    message = validate_new_password("", "")

    assert message is not None
    assert "vide" in message


def test_validate_new_password_differents():
    """Deux saisies différentes sont refusées."""
    message = validate_new_password("secret123", "autre")

    assert message is not None
    assert "correspondent" in message


# ---------------------------------------------------------------------------
# reset_password
# ---------------------------------------------------------------------------

def test_reset_password_definit_le_mot_de_passe(users, creer_compte):
    """Un compte en attente reçoit un mot de passe haché et vérifiable."""
    compte = creer_compte("alice", password_hash=None)

    sessions = mongomock.MongoClient().db.sessions

    resultat = reset_password(users, sessions, compte["_id"], "nouveau123")

    en_base = users.find_one({"_id": compte["_id"]})
    assert resultat is True
    assert en_base["password_hash"] != "nouveau123"
    assert bcrypt.checkpw(b"nouveau123", en_base["password_hash"].encode("utf-8"))
    assert is_password_pending(en_base) is False


def test_reset_password_ferme_les_anciennes_sessions(users, creer_compte):
    """Seules la session gardée et celles des autres comptes restent ouvertes."""
    alice = creer_compte("alice")
    bob = creer_compte("bob")
    sessions = mongomock.MongoClient().db.sessions
    ancienne = creer_session(sessions, alice["_id"])
    gardee = creer_session(sessions, alice["_id"])
    autre_compte = creer_session(sessions, bob["_id"])

    reset_password(users, sessions, alice["_id"], "nouveau123", jeton_a_garder=gardee)

    assert lire_session(sessions, ancienne) is None
    assert lire_session(sessions, gardee) == alice["_id"]
    assert lire_session(sessions, autre_compte) == bob["_id"]


# "é" compte pour 2 octets : 37 "é" font 74 octets
@pytest.mark.parametrize("mot_de_passe", ["x" * 73, "é" * 37])
def test_mot_de_passe_trop_long_refuse(users, mot_de_passe):
    champs = champs_valides(password=mot_de_passe, password_confirm=mot_de_passe)

    assert "trop long" in validate_new_user(**champs, users=users)
    assert "trop long" in validate_new_password(mot_de_passe, mot_de_passe)


def test_mot_de_passe_de_72_octets_accepte():
    assert validate_new_password("x" * 72, "x" * 72) is None


# ---------------------------------------------------------------------------
# create_users_from_rows
# ---------------------------------------------------------------------------

def ligne_import(numero, username, **surcharges) -> dict:
    """Ligne issue de l'import CSV, modifiable au cas par cas."""
    ligne = {
        "ligne": numero,
        "nom": "Dupont",
        "prenom": "Marie",
        "email": None,
        "username": username,
    }
    ligne.update(surcharges)
    return ligne


def test_create_users_from_rows_cree_des_comptes_en_attente(users):
    """Les comptes importés n'ont ni mot de passe, ni dataset, et le rôle user."""
    lignes = [
        ligne_import(1, "mdupont", email="marie@exemple.fr"),
        ligne_import(2, "jmartin", nom="Martin", prenom="Jean"),
    ]

    crees, echecs = create_users_from_rows(users, lignes)

    assert echecs == []
    assert crees == [
        {"nom": "Dupont", "prenom": "Marie", "username": "mdupont"},
        {"nom": "Martin", "prenom": "Jean", "username": "jmartin"},
    ]
    en_base = users.find_one({"username": "mdupont"})
    assert en_base["email"] == "marie@exemple.fr"
    assert en_base["role"] == "user"
    assert en_base["datasets_access"] == []
    assert en_base["password_hash"] is None
    assert isinstance(en_base["created_at"], datetime)
    assert is_password_pending(en_base) is True


# ---------------------------------------------------------------------------
# update_users_from_rows
# ---------------------------------------------------------------------------

def test_update_users_from_rows_modifie_nom_prenom_email(users, creer_compte):
    """Nom, prénom et email sont mis à jour, mais jamais le rôle, le mot de passe ni les datasets."""
    creer_compte("alice", role="admin")
    users.update_one(
        {"username": "alice"},
        {"$set": {"email": "ancien@exemple.fr", "datasets_access": ["/data/ds1"]}},
    )
    lignes = [
        ligne_import(1, "alice", nom="Martin", prenom="Alice", email="nouveau@exemple.fr")
    ]

    modifies, echecs = update_users_from_rows(users, lignes)

    assert echecs == []
    assert modifies == [{"nom": "Martin", "prenom": "Alice", "username": "alice"}]
    en_base = users.find_one({"username": "alice"})
    assert en_base["nom"] == "Martin"
    assert en_base["prenom"] == "Alice"
    assert en_base["email"] == "nouveau@exemple.fr"
    # Ce que l'import ne doit jamais toucher
    assert en_base["role"] == "admin"
    assert en_base["password_hash"] == "hash_bidon"
    assert en_base["datasets_access"] == ["/data/ds1"]
