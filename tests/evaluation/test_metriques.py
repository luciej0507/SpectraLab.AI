"""
tests/evaluation/test_metriques.py : tests des métriques d'évaluation
(modules/apprentissage/evaluation/metriques.py).

Aucun modèle, aucun GPU et aucun serveur MLflow.
"""

import numpy as np
import pytest

from modules.apprentissage.evaluation import metriques

# Un petit cas, calculable à la main : le patch normal à 0.7 a un score plus
# grand que le patch anormal à 0.6.
SCORES = [0.1, 0.2, 0.6, 0.7, 0.9]
LABELS = [0, 0, 1, 0, 1]


def test_metriques_cas_melange():
    """
    Avec le seuil 0.6, les patches déclarés anormaux sont 0.6, 0.7 et 0.9 :
    2 vrais positifs, 1 faux positif, 2 vrais négatifs, 0 faux négatif.
    """
    resultat = metriques.calculer_metriques(SCORES, LABELS, seuil=0.6)

    assert (resultat["vp"], resultat["fp"], resultat["vn"], resultat["fn"]) == (2, 1, 2, 0)
    assert resultat["accuracy"] == pytest.approx(0.8)
    assert resultat["precision"] == pytest.approx(2 / 3)
    assert resultat["rappel"] == pytest.approx(1.0)
    assert resultat["f1"] == pytest.approx(0.8)


def test_auc_cas_melange():
    """
    Les anormaux (0.6 et 0.9) sont comparés aux normaux (0.1, 0.2 et 0.7) :
    5 comparaisons gagnées sur 6, donc AUC = 5/6.
    """
    assert metriques.calculer_auc(SCORES, LABELS) == pytest.approx(5 / 6)


def test_auc_separation_parfaite():
    """Tous les anormaux ont un score plus grand que tous les normaux : AUC = 1."""
    assert metriques.calculer_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)


def test_auc_separation_inversee():
    """Les anormaux ont les scores les plus bas : AUC = 0."""
    assert metriques.calculer_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == pytest.approx(0.0)


def test_auc_scores_identiques():
    """Des scores tous identiques ne séparent rien : AUC = 0.5."""
    assert metriques.calculer_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)


def test_auc_avec_des_egalites():
    """
    Anormaux : 0.5 et 0.9. Normaux : 0.5 et 0.5.
    Le 0.9 gagne contre les deux normaux (2), le 0.5 fait égalité avec les
    deux (2 x 0.5 = 1) : 3 sur 4, donc AUC = 0.75.
    """
    assert metriques.calculer_auc([0.5, 0.5, 0.5, 0.9], [0, 1, 0, 1]) == pytest.approx(0.75)


def test_metriques_seuil_trop_haut():
    """Aucun patch n'est déclaré anormal : précision et F1 valent 0 (pas d'erreur)."""
    resultat = metriques.calculer_metriques(SCORES, LABELS, seuil=10.0)

    assert resultat["vp"] == 0 and resultat["fp"] == 0
    assert resultat["precision"] == 0.0
    assert resultat["f1"] == 0.0
    assert resultat["rappel"] == 0.0


def test_metriques_labels_superieurs_a_un():
    """Comme dans meilleur_seuil : tout label différent de 0 est un patch anormal."""
    resultat = metriques.calculer_metriques([0.1, 0.9, 0.8], [0, 2, 3], seuil=0.5)
    assert resultat["vp"] == 2 and resultat["accuracy"] == pytest.approx(1.0)


@pytest.mark.parametrize("fonction", [
    lambda scores, labels: metriques.calculer_metriques(scores, labels, 0.5),
    metriques.calculer_auc,
    metriques.courbe_roc,
    metriques.courbe_precision_rappel,
])
def test_refuse_une_seule_classe(fonction):
    """Sans patches anormaux (ou sans patches normaux), les métriques n'ont pas de sens."""
    with pytest.raises(ValueError):
        fonction([0.1, 0.2], [0, 0])
    with pytest.raises(ValueError):
        fonction([0.1, 0.2], [1, 1])


def test_courbe_roc_va_de_0_0_a_1_1():
    """La courbe ROC commence en (0, 0) et finit en (1, 1)."""
    taux_fp, taux_vp = metriques.courbe_roc(SCORES, LABELS)

    assert (taux_fp[0], taux_vp[0]) == (0.0, 0.0)
    assert (taux_fp[-1], taux_vp[-1]) == (1.0, 1.0)
    # La courbe ne descend jamais
    assert np.all(np.diff(taux_fp) >= 0) and np.all(np.diff(taux_vp) >= 0)


def test_courbe_precision_rappel_finit_au_rappel_1():
    """En baissant le seuil jusqu'au bout, tous les anormaux sont trouvés."""
    precision, rappel = metriques.courbe_precision_rappel(SCORES, LABELS)

    assert rappel[-1] == pytest.approx(1.0)
    # Au bout, tous les patches sont déclarés anormaux : précision = 2 anormaux sur 5
    assert precision[-1] == pytest.approx(2 / 5)


def test_gros_tableau():
    """Sur 100 000 patches, les résultats sont cohérents (et le calcul rapide)."""
    hasard = np.random.default_rng(0)
    labels = hasard.integers(0, 2, 100_000)
    scores = hasard.normal(labels * 1.0, 1.0)    # les anormaux ont des scores plus hauts

    resultat = metriques.calculer_metriques(scores, labels, seuil=0.5)

    # Deux courbes en cloche écartées d'une unité donnent un AUC d'environ 0.76
    assert 0.74 < resultat["auc"] < 0.78
    assert resultat["vp"] + resultat["fp"] + resultat["vn"] + resultat["fn"] == 100_000


def test_meme_resultats_que_scikit_learn():
    """
    Vérification croisée avec scikit-learn, utilisé dans le notebook
    (ignorée si scikit-learn n'est pas installé, comme dans la CI).
    """
    pytest.importorskip("sklearn")
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    hasard = np.random.default_rng(1)
    labels = hasard.integers(0, 2, 5000)
    # Scores arrondis : il y a beaucoup d'égalités, c'est le cas difficile
    scores = np.round(hasard.normal(labels * 0.7, 1.0), 1)
    seuil = 0.3

    resultat = metriques.calculer_metriques(scores, labels, seuil)
    prediction = (scores >= seuil).astype(int)

    assert resultat["auc"] == pytest.approx(roc_auc_score(labels, scores))
    assert resultat["f1"] == pytest.approx(f1_score(labels, prediction))
    assert resultat["accuracy"] == pytest.approx(accuracy_score(labels, prediction))