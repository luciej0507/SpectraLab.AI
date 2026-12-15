"""
modules/apprentissage/evaluation/validation.py

Validation d'un modèle : un modèle n'est accepté que si sa qualité dépasse
un minimum. Un modèle trop mauvais est refusé.

La qualité est mesurée par l'AUC sur le CSV test (voir metriques.py) :
  1.0 = le modèle sépare parfaitement les patches normaux des anormaux,
  0.5 = le modèle ne vaut pas mieux que le hasard.

Ce fichier n'a besoin d'aucune bibliothèque : ni numpy, ni torch, ni MLflow.
"""

# AUC minimale pour accepter un modèle (à valider avec le tuteur).
# Le modèle de référence du projet obtient environ 0,93 sur le test.
AUC_MINIMALE = 0.80


def valider_modele(auc, auc_minimale=AUC_MINIMALE) -> float:
    """
    Accepte le modèle si son AUC est supérieure ou égale au minimum.

    Renvoie l'AUC si le modèle est accepté.
    Lève ValueError si le modèle est refusé, avec un message qui donne l'AUC
    obtenue et le minimum attendu.
    """
    # "not auc >= minimum" (et non "auc < minimum") : une valeur absente
    # (nan, pas un nombre) est aussi refusée
    if not auc >= auc_minimale:
        raise ValueError(
            f"Modèle refusé : AUC de {auc:.4f}, inférieure au minimum de {auc_minimale:.2f}."
        )
    return auc