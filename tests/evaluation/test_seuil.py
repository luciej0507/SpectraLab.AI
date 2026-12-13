"""
tests/evaluation/test_seuil.py : tests de seuil_est_degenere
(modules/apprentissage/evaluation/seuil.py).

Les tests de meilleur_seuil sont dans tests/inference_api/test_seuils.py.
"""

from modules.apprentissage.evaluation import seuil


def test_seuil_degenere_quand_il_est_au_plus_bas():
    """Un seuil égal au plus petit score déclare tous les patches anormaux."""
    assert seuil.seuil_est_degenere([0.1, 0.2, 0.3], 0.1) is True


def test_seuil_non_degenere():
    """Un seuil au milieu des scores laisse des patches normaux."""
    assert seuil.seuil_est_degenere([0.1, 0.2, 0.3], 0.2) is False


def test_seuil_degenere_avec_scores_negatifs():
    """Les scores de FastFlow sont négatifs : le test fonctionne aussi."""
    assert seuil.seuil_est_degenere([-0.5, -0.4, -0.3], -0.5) is True
    assert seuil.seuil_est_degenere([-0.5, -0.4, -0.3], -0.4) is False


def test_meilleur_seuil_donne_un_seuil_degenere_si_le_modele_separe_mal():
    """
    Les scores des anormaux (1) et des normaux (0) sont mélangés : le meilleur
    F1 est obtenu en déclarant tout anormal, et le seuil est signalé.
    """
    scores = [0.1, 0.2, 0.3, 0.4]
    labels = [1, 0, 1, 0]

    resultat = seuil.meilleur_seuil(scores, labels)

    assert resultat["seuil"] == 0.1
    assert seuil.seuil_est_degenere(scores, resultat["seuil"]) is True