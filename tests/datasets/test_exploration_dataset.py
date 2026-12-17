"""
tests/datasets/test_exploration_dataset.py : tests de
modules/datasets/exploration_dataset.py

Les dossiers sont de vrais dossiers temporaires (fixture disque, voir
conftest.py) et la base est une fausse collection mongomock (fixture users).
"""

from modules.datasets import exploration_dataset as expl


# ------------------------------------------------------ list_folder_contents


def test_list_folder_contents_dossiers_d_abord_puis_tri_alphabetique(disque):
    disque.ajouter_fichier("/data/z.txt")
    disque.ajouter_fichier("/data/a.txt")
    disque.ajouter_dossier("/data/beta")
    disque.ajouter_dossier("/data/alpha")

    elements = expl.list_folder_contents(disque.chemin("/data"))

    assert [e["nom"] for e in elements] == ["alpha", "beta", "a.txt", "z.txt"]
    assert [e["est_dossier"] for e in elements] == [True, True, False, False]


def test_list_folder_contents_dossier_inaccessible(disque):
    assert expl.list_folder_contents("/nexiste/pas") == []


# ------------------------------------------------ mettre_a_jour_selection


def test_selection_ajout():
    assert expl.mettre_a_jour_selection(set(), "/data/a", True) == {"/data/a"}


def test_selection_retrait():
    selection = {"/data/a", "/data/b"}
    assert expl.mettre_a_jour_selection(selection, "/data/a", False) == {"/data/b"}


# ------------------------------------------------------------ chemin_relatif


def test_chemin_relatif_retire_la_racine():
    assert expl.chemin_relatif("/data", "/data/alice/ds1") == "alice/ds1"


def test_chemin_relatif_hors_racine_inchange():
    assert expl.chemin_relatif("/data", "/autre/ds1") == "/autre/ds1"


# --------------------------------------------------- get_datasets_autorises


def test_datasets_autorises_utilisateur_inexistant(users):
    assert expl.get_datasets_autorises(users, "fantome") == []


def test_datasets_autorises_sans_acces(users, creer_compte):
    creer_compte("alice")
    assert expl.get_datasets_autorises(users, "alice") == []


def test_datasets_autorises_avec_acces(users, creer_compte):
    creer_compte("alice")
    users.update_one(
        {"username": "alice"},
        {"$set": {"datasets_access": ["/data/alice/ds1", "/data/alice/ds2"]}},
    )
    assert expl.get_datasets_autorises(users, "alice") == [
        "/data/alice/ds1",
        "/data/alice/ds2",
    ]


def test_datasets_autorises_lecture_a_jour_a_chaque_appel(users, creer_compte):
    creer_compte("alice")
    assert expl.get_datasets_autorises(users, "alice") == []

    # L'admin donne un accès : il est visible immédiatement
    users.update_one(
        {"username": "alice"}, {"$set": {"datasets_access": ["/data/ds1"]}}
    )
    assert expl.get_datasets_autorises(users, "alice") == ["/data/ds1"]
