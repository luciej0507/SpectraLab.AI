"""
tests/evaluation/test_figures.py : tests des figures de l'évaluation
(modules/apprentissage/evaluation/figures.py).

Ces tests sont ignorés si matplotlib n'est pas installé (comme dans la CI).
"""

import io

import numpy as np
import pytest

pytest.importorskip("matplotlib.figure")

from modules.apprentissage.evaluation import figures, metriques


def donnees():
    """Scores et labels fabriqués au hasard : les anormaux ont des scores plus hauts."""
    hasard = np.random.default_rng(0)
    labels = hasard.integers(0, 2, 500)
    scores = hasard.normal(labels * 1.0, 1.0)
    return scores, labels


def test_figure_seuil():
    """La figure du seuil est une figure à un seul graphique, qu'on peut enregistrer en PNG."""
    scores, labels = donnees()

    figure = figures.figure_seuil(scores, labels, seuil=0.5)

    assert len(figure.axes) == 1
    sortie = io.BytesIO()
    figure.savefig(sortie, format="png")
    assert sortie.getvalue().startswith(b"\x89PNG")


def test_figure_test():
    """La figure du test contient les 3 graphiques (et la barre de couleur de la matrice)."""
    scores, labels = donnees()
    resultat = metriques.calculer_metriques(scores, labels, seuil=0.5)

    figure = figures.figure_test(scores, labels, 0.5, resultat)

    assert len(figure.axes) >= 3
    sortie = io.BytesIO()
    figure.savefig(sortie, format="png")
    assert sortie.getvalue().startswith(b"\x89PNG")


def test_figure_seuil_scores_identiques():
    """Même si tous les scores sont identiques, la figure se dessine sans erreur."""
    figure = figures.figure_seuil([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1], seuil=0.5)
    assert len(figure.axes) == 1