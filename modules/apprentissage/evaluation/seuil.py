"""
modules/apprentissage/evaluation/seuil.py

Calcul du seuil optimisé d'un modèle.

Principe :
  1. on calcule le score de TOUS les patches du CSV val (normaux et anormaux) ;
  2. on teste tous les seuils possibles ;
  3. on garde celui qui donne le meilleur F1 (meilleur compromis entre
     anomalies ratées et fausses alarmes).

Ce fichier n'a besoin que de numpy : aucun modèle, aucun GPU, aucun MLflow.
"""

import numpy as np


def meilleur_seuil(scores, labels) -> dict:
    """
    Trouve le seuil qui maximise le F1 (un patch est ANORMAL si score >= seuil).

    scores : tableau des scores des patches
    labels : tableau des vrais labels (0 = normal, tout le reste = anormal)

    Renvoie un dictionnaire : seuil, f1, precision, rappel.
    Lève ValueError s'il manque les patches normaux ou les patches anormaux.
    """
    scores = np.asarray(scores, dtype=float)
    anormal = (np.asarray(labels) > 0).astype(int)

    nb_anormaux = int(anormal.sum())
    if nb_anormaux == 0 or nb_anormaux == len(anormal):
        raise ValueError(
            "Le CSV doit contenir des patches normaux ET des patches anormaux "
            "pour calculer le seuil."
        )

    # On trie du score le plus grand au plus petit. Descendre dans la liste
    # revient à baisser le seuil : de plus en plus de patches sont déclarés anormaux.
    ordre = np.argsort(-scores, kind="stable")
    scores_tries = scores[ordre]
    anormal_tries = anormal[ordre]

    # Après chaque patch : combien d'anormaux trouvés (vrais positifs)
    # et combien de normaux déclarés anormaux (faux positifs)
    vrais_positifs = np.cumsum(anormal_tries)
    faux_positifs = np.cumsum(1 - anormal_tries)

    # Seuls comptent les endroits où le score change (un seuil coupe entre
    # deux valeurs différentes, jamais au milieu de scores identiques)
    fins_de_groupe = np.append(np.where(np.diff(scores_tries) != 0)[0], len(scores_tries) - 1)
    vp = vrais_positifs[fins_de_groupe]
    fp = faux_positifs[fins_de_groupe]
    seuils = scores_tries[fins_de_groupe]

    precision = vp / (vp + fp)
    rappel = vp / nb_anormaux
    f1 = 2 * precision * rappel / (precision + rappel + 1e-8)

    # En cas d'égalité, on garde le seuil le plus bas (comme le notebook)
    meilleur = len(f1) - 1 - int(np.argmax(f1[::-1]))

    return {
        "seuil": float(seuils[meilleur]),
        "f1": float(f1[meilleur]),
        "precision": float(precision[meilleur]),
        "rappel": float(rappel[meilleur]),
    }


def seuil_est_degenere(scores, seuil) -> bool:
    """
    Indique si le seuil est inutile : il est au plus bas, donc TOUS les patches
    sont déclarés anormaux (rappel de 100 %, précision égale à la proportion
    de patches anormaux).

    Cela arrive quand le modèle ne sépare pas les patches normaux des patches
    anormaux : le meilleur F1 est alors obtenu en déclarant tout anormal.
    """
    return bool(seuil <= np.min(np.asarray(scores, dtype=float)))