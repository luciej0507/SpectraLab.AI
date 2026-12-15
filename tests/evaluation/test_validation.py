"""
tests/evaluation/test_validation.py : tests de valider_modele
(modules/apprentissage/evaluation/validation.py).

On calcule l'AUC avec la vraie fonction du projet (metriques.py), puis on
vérifie que la validation accepte un bon modèle et refuse un mauvais.
"""

import pytest

from modules.apprentissage.evaluation.metriques import calculer_auc
from modules.apprentissage.evaluation.validation import AUC_MINIMALE, valider_modele

# Les 4 premiers patches sont normaux (0), les 4 derniers anormaux (1)
LABELS = [0, 0, 0, 0, 1, 1, 1, 1]


def test_un_bon_modele_est_accepte():
    """Un modèle qui donne des scores plus hauts aux anomalies est accepté."""
    scores = [0.1, 0.2, 0.1, 0.3, 0.8, 0.9, 0.7, 0.9]
    auc = calculer_auc(scores, LABELS)

    # Séparation parfaite : AUC de 1, bien au-dessus du minimum
    assert valider_modele(auc) == 1.0


def test_un_modele_trop_mauvais_est_refuse():
    """Un modèle qui donne le même score à tous les patches ne vaut pas mieux que le hasard."""
    scores = [0.5] * 8
    auc = calculer_auc(scores, LABELS)
    assert auc == 0.5

    with pytest.raises(ValueError, match="Modèle refusé"):
        valider_modele(auc)


@pytest.mark.parametrize("auc, accepte", [
    (AUC_MINIMALE, True),          # exactement au minimum : accepté
    (AUC_MINIMALE - 0.01, False),  # juste en dessous : refusé
    (float("nan"), False),         # AUC absente : refusée
])
def test_cas_limites_du_seuil_minimal(auc, accepte):
    """Le minimum est inclus ; une valeur juste en dessous ou absente est refusée."""
    if accepte:
        assert valider_modele(auc) == auc
    else:
        with pytest.raises(ValueError):
            valider_modele(auc)