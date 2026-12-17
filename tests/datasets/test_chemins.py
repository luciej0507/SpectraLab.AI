"""
tests/datasets/test_chemins.py : tests de modules/datasets/chemins.py

Les fonctions qui parcourent des dossiers utilisent de vrais dossiers
temporaires (fixture disque, voir conftest.py).
"""

from modules.datasets import chemins


# ---------------------------------------------------------------- trouver


def test_trouver_nom_exact_sans_tenir_compte_de_la_casse():
    assert chemins.trouver(["Train", "Test"], "train") == "Train"
    assert chemins.trouver(["TRAIN"], "Train") == "TRAIN"


def test_trouver_prefixe_accepte_pour_hsi():
    assert chemins.trouver(["RGB", "HSI-Hybercube"], "HSI") == "HSI-Hybercube"


# ------------------------------------------------------------ lister_noms


def test_lister_noms_dossier_inaccessible(disque):
    assert chemins.lister_noms(disque.chemin("/nexiste/pas")) is None


# --------------------------------------------------------------- resoudre


def test_resoudre_tolere_les_differences_de_casse(disque):
    disque.ajouter_dossier("/data/ds/Annotation/JSON")
    resultat = chemins.resoudre(disque.chemin("/data/ds"), "annotation/json")
    assert resultat == disque.chemin("/data/ds/Annotation/JSON")


def test_resoudre_base_inaccessible(disque):
    assert chemins.resoudre(disque.chemin("/nexiste/pas"), "HSI") is None
