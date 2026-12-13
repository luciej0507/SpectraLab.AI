"""
modules/apprentissage/evaluation/metriques.py

Métriques d'évaluation d'un modèle sur un CSV de patches (par exemple le CSV
test), avec un seuil déjà calculé : accuracy, F1, AUC, matrice de confusion,
et les points des courbes ROC et précision-rappel.

Ce fichier n'a besoin que de numpy : aucun modèle, aucun GPU, aucun MLflow.
Les résultats sont les mêmes que ceux de scikit-learn utilisé dans le notebook
(accuracy_score, f1_score, roc_auc_score).

Convention : un patch est ANORMAL si son score est supérieur ou égal au seuil.
Dans les labels, 0 = normal et tout le reste = anormal.
"""

import numpy as np


def _preparer(scores, labels):
    """
    Met les scores et les labels sous forme de tableaux numpy.

    Renvoie (scores, anormal), où anormal vaut 1 pour un patch anormal et 0
    pour un patch normal. Lève ValueError s'il manque une des deux classes.
    """
    scores = np.asarray(scores, dtype=float)
    anormal = (np.asarray(labels) > 0).astype(int)

    nb_anormaux = int(anormal.sum())
    if nb_anormaux == 0 or nb_anormaux == len(anormal):
        raise ValueError(
            "Le CSV doit contenir des patches normaux ET des patches anormaux "
            "pour calculer les métriques."
        )
    return scores, anormal


def _points_de_courbe(scores, anormal):
    """
    Renvoie (vrais_positifs, faux_positifs) pour chaque seuil possible, du
    plus haut au plus bas.

    Même principe que dans seuil.py : on trie du score le plus grand au plus
    petit, et descendre dans la liste revient à baisser le seuil.
    """
    ordre = np.argsort(-scores, kind="stable")
    scores_tries = scores[ordre]
    anormal_tries = anormal[ordre]

    vrais_positifs = np.cumsum(anormal_tries)
    faux_positifs = np.cumsum(1 - anormal_tries)

    # Seuls comptent les endroits où le score change
    fins_de_groupe = np.append(np.where(np.diff(scores_tries) != 0)[0], len(scores_tries) - 1)
    return vrais_positifs[fins_de_groupe], faux_positifs[fins_de_groupe]


def courbe_roc(scores, labels):
    """
    Renvoie les points de la courbe ROC : (taux de faux positifs, taux de
    vrais positifs), de (0, 0) jusqu'à (1, 1).
    """
    scores, anormal = _preparer(scores, labels)
    nb_anormaux = int(anormal.sum())
    nb_normaux = len(anormal) - nb_anormaux

    vp, fp = _points_de_courbe(scores, anormal)

    # On ajoute le point de départ (0, 0) devant les autres points
    taux_fp = np.concatenate(([0.0], fp / nb_normaux))
    taux_vp = np.concatenate(([0.0], vp / nb_anormaux))
    return taux_fp, taux_vp


def courbe_precision_rappel(scores, labels):
    """Renvoie les points de la courbe précision-rappel : (précision, rappel)."""
    scores, anormal = _preparer(scores, labels)
    nb_anormaux = int(anormal.sum())

    vp, fp = _points_de_courbe(scores, anormal)
    return vp / (vp + fp), vp / nb_anormaux


def calculer_auc(scores, labels) -> float:
    """
    Calcule l'AUC : l'aire sous la courbe ROC.

    1.0 = le modèle sépare parfaitement les normaux des anormaux,
    0.5 = le modèle ne vaut pas mieux que le hasard.
    """
    taux_fp, taux_vp = courbe_roc(scores, labels)

    # Aire sous la courbe, par la méthode des trapèzes : pour chaque petit
    # morceau, largeur x hauteur moyenne
    largeurs = np.diff(taux_fp)
    hauteurs_moyennes = (taux_vp[1:] + taux_vp[:-1]) / 2
    return float(np.sum(largeurs * hauteurs_moyennes))


def calculer_metriques(scores, labels, seuil) -> dict:
    """
    Calcule les métriques d'évaluation avec un seuil donné.

    Renvoie un dictionnaire :
        accuracy, f1, precision, rappel, auc
        vp, fp, vn, fn : matrice de confusion (vrais positifs, faux positifs,
                         vrais négatifs, faux négatifs)

    Lève ValueError s'il manque les patches normaux ou les patches anormaux.
    """
    scores, anormal = _preparer(scores, labels)

    # Décision pour chaque patch : 1 = déclaré anormal, 0 = déclaré normal
    prediction = (scores >= seuil).astype(int)

    vp = int(np.sum((prediction == 1) & (anormal == 1)))
    fp = int(np.sum((prediction == 1) & (anormal == 0)))
    vn = int(np.sum((prediction == 0) & (anormal == 0)))
    fn = int(np.sum((prediction == 0) & (anormal == 1)))

    accuracy = (vp + vn) / len(anormal)
    # Si aucun patch n'est déclaré anormal, la précision n'est pas définie : 0
    precision = vp / (vp + fp) if (vp + fp) > 0 else 0.0
    rappel = vp / (vp + fn)    # vp + fn = nombre de patches anormaux, jamais 0
    f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) > 0 else 0.0

    return {
        "accuracy": float(accuracy),
        "f1": float(f1),
        "precision": float(precision),
        "rappel": float(rappel),
        "auc": calculer_auc(scores, labels),
        "vp": vp,
        "fp": fp,
        "vn": vn,
        "fn": fn,
    }