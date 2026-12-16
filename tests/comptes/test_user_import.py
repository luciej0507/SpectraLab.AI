"""
tests/comptes/test_user_import.py : tests de modules/comptes/user_import.py

Ce module ne contient que des fonctions pures (pas de Streamlit, pas de
MongoDB) : les tests sont rapides et n'ont besoin d'aucun faux objet. Seul
le test de bout en bout, à la fin, utilise la fausse base du conftest.

Les messages d'erreur sont vérifiés avec un mot-clé plutôt qu'avec le texte
exact, comme dans test_users.py.
"""

import pandas as pd
import pytest

from modules.comptes import user_import as ui
from modules.comptes.users import create_users_from_rows

# Un CSV valide de deux lignes (la seconde n'a pas d'email)
CSV_VALIDE = (
    "nom;prenom;email;username\n"
    "Dupont;Marie;marie@exemple.fr;mdupont\n"
    "Martin;Paul;;pmartin\n"
)


def tableau(*lignes) -> pd.DataFrame:
    """
    Construit un DataFrame comme parse_csv le ferait, à partir de tuples
    (nom, prenom, email, username). L'index commence à 1.
    """
    df = pd.DataFrame(list(lignes), columns=ui.CSV_COLUMNS, dtype=str)
    df.index = range(1, len(df) + 1)
    return df


# ---------------------------------------------------------------------------
# _normalize_column_name
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "nom_colonne, attendu",
    [
        ("Prénom ", "prenom"),
        ("NOM", "nom"),
        ("  Username", "username"),
        ("Émail", "email"),
        (123, "123"),
    ],
)
def test_normalize_column_name(nom_colonne, attendu):
    """Les en-têtes sont mis en minuscules, sans accent ni espace autour."""
    assert ui._normalize_column_name(nom_colonne) == attendu


# ---------------------------------------------------------------------------
# parse_csv : fichiers valides
# ---------------------------------------------------------------------------

def test_parse_csv_valide():
    """Un CSV correct donne un tableau indexé à partir de 1."""
    df = ui.parse_csv(CSV_VALIDE.encode("utf-8"))

    assert list(df.columns) == ui.CSV_COLUMNS
    assert list(df.index) == [1, 2]
    assert df.loc[1, "username"] == "mdupont"
    assert df.loc[1, "email"] == "marie@exemple.fr"
    assert df.loc[2, "email"] == ""


def test_parse_csv_cp1252():
    """Un fichier Excel français (cp1252) garde ses accents."""
    texte = "nom;prenom;email;username\nDupont;Hélène;;hdupont\n"

    df = ui.parse_csv(texte.encode("cp1252"))

    assert df.loc[1, "prenom"] == "Hélène"


# ---------------------------------------------------------------------------
# parse_csv : fichiers inutilisables
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("contenu", [b"", b"   \n  "])
def test_parse_csv_fichier_vide(contenu):
    """Un fichier vide est refusé avec un message lisible."""
    with pytest.raises(ValueError, match="vide"):
        ui.parse_csv(contenu)


def test_parse_csv_colonne_obligatoire_manquante():
    """Les colonnes obligatoires manquantes sont nommées dans le message."""
    with pytest.raises(ValueError, match="manquantes : username"):
        ui.parse_csv(b"nom;prenom\nDupont;Marie\n")


# ---------------------------------------------------------------------------
# classify_rows
# ---------------------------------------------------------------------------

def test_classify_rows_nouveau_compte():
    """Un username inconnu donne un nouveau compte à créer."""
    df = tableau(("Dupont", "Marie", "marie@exemple.fr", "mdupont"))

    ligne = ui.classify_rows(df, [])[0]

    assert ligne["ligne"] == 1
    assert ligne["statut"] == ui.STATUS_CREATE
    assert ligne["motif"] == "nouveau compte"
    assert ligne["action"] == ui.ACTION_CREATE
    assert ligne["email"] == "marie@exemple.fr"


def test_classify_rows_compte_existant():
    """Un username déjà en base donne une ligne "existant", ignorée par défaut."""
    df = tableau(("Dupont", "Marie", "marie@exemple.fr", "mdupont"))
    existants = [{"username": "mdupont", "email": "marie@exemple.fr"}]

    ligne = ui.classify_rows(df, existants)[0]

    assert ligne["statut"] == ui.STATUS_EXISTING
    assert "existant" in ligne["motif"]
    assert ligne["action"] == ui.ACTION_IGNORE


def test_classify_rows_doublon_dans_le_fichier():
    """La première occurrence est conservée, les suivantes sont des doublons."""
    df = tableau(
        ("Dupont", "Marie", "", "mdupont"),
        ("Dupont", "Marie", "", "mdupont"),
    )

    lignes = ui.classify_rows(df, [])

    assert lignes[0]["statut"] == ui.STATUS_CREATE
    assert lignes[1]["statut"] == ui.STATUS_DUPLICATE
    assert lignes[1]["action"] == ui.ACTION_IGNORE


@pytest.mark.parametrize(
    "ligne, motif",
    [
        (("", "Marie", "", "mdupont"), "nom manquant"),
        (("Dupont", "", "", "mdupont"), "prénom manquant"),
        (("Dupont", "Marie", "", ""), "identifiant manquant"),
    ],
)
def test_classify_rows_champ_obligatoire_manquant(ligne, motif):
    """Un champ obligatoire vide rend la ligne invalide, à corriger."""
    resultat = ui.classify_rows(tableau(ligne), [])[0]

    assert resultat["statut"] == ui.STATUS_INVALID
    assert resultat["motif"] == motif
    assert resultat["action"] == ui.ACTION_FIX


@pytest.mark.parametrize(
    "email",
    ["pas-un-email", "a@b", "a b@exemple.fr", "a@exemple.fr;b@exemple.fr"],
)
def test_classify_rows_email_invalide(email):
    """Un email mal formé rend la ligne invalide."""
    df = tableau(("Dupont", "Marie", email, "mdupont"))

    ligne = ui.classify_rows(df, [])[0]

    assert ligne["statut"] == ui.STATUS_INVALID
    assert "email invalide" in ligne["motif"]


def test_classify_rows_email_pris_par_un_autre_compte_en_base():
    """Un email déjà utilisé par un autre compte n'est jamais écrasé."""
    df = tableau(("Dupont", "Marie", "marie@exemple.fr", "mdupont"))
    existants = [{"username": "autre", "email": "marie@exemple.fr"}]

    ligne = ui.classify_rows(df, existants)[0]

    assert ligne["statut"] == ui.STATUS_INVALID
    assert "déjà utilisé" in ligne["motif"]


# ---------------------------------------------------------------------------
# apply_actions
# ---------------------------------------------------------------------------

def lignes_de_tous_les_statuts() -> list:
    """Cinq lignes, une par statut : créer, existant, doublon, invalide, vide."""
    df = tableau(
        ("Dupont", "Marie", "", "mdupont"),  # ligne 1 : à créer
        ("Martin", "Paul", "", "pmartin"),   # ligne 2 : existant
        ("Dupont", "Marie", "", "mdupont"),  # ligne 3 : doublon de la ligne 1
        ("", "Paul", "", "x"),               # ligne 4 : nom manquant
        ("", "", "", ""),                    # ligne 5 : vide
    )
    return ui.classify_rows(df, [{"username": "pmartin", "email": None}])


def numeros(lignes) -> list:
    """Numéros de ligne d'une liste de lignes."""
    return [ligne["ligne"] for ligne in lignes]


def test_apply_actions_choix_de_l_admin():
    """Les choix autorisés sont appliqués, les autres sont remplacés par le défaut."""
    choix = {
        1: ui.ACTION_IGNORE,
        2: ui.ACTION_UPDATE,
        3: ui.ACTION_CREATE,  # non autorisé pour un doublon
    }

    a_creer, a_maj, ignorees, a_corriger = ui.apply_actions(
        lignes_de_tous_les_statuts(), choix
    )

    assert numeros(a_creer) == []
    assert numeros(a_maj) == [2]
    assert numeros(ignorees) == [1, 3]
    assert numeros(a_corriger) == [4]


# ---------------------------------------------------------------------------
# Import complet, de bout en bout
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_import_complet(users, creer_compte):
    """CSV, analyse, choix par défaut, puis création en base."""
    creer_compte("pmartin")
    contenu = (
        "nom;prenom;email;username\n"
        "Dupont;Marie;marie@exemple.fr;mdupont\n"
        "Martin;Paul;;pmartin\n"
        "Durand;;;\n"
    ).encode("utf-8")

    df = ui.parse_csv(contenu)
    existants = list(users.find({}, {"username": 1, "email": 1}))
    lignes = ui.classify_rows(df, existants)
    a_creer, a_maj, ignorees, a_corriger = ui.apply_actions(lignes, {})
    crees, echecs = create_users_from_rows(users, a_creer)

    assert [c["username"] for c in crees] == ["mdupont"]
    assert echecs == []
    # Le compte existant est ignoré, la ligne incomplète est à corriger
    assert numeros(ignorees) == [2]
    assert numeros(a_corriger) == [3]
    assert users.count_documents({}) == 2
