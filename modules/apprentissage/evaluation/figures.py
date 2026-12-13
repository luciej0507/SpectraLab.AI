"""
modules/apprentissage/evaluation/figures.py

Figures de l'évaluation, enregistrées ensuite dans le run MLflow :
  - figure_seuil : répartition des scores du CSV val et seuil choisi ;
  - figure_test  : courbe ROC, courbe précision-rappel et matrice de confusion
                   (comme dans le notebook inference_test_dataset).

On utilise la classe Figure de matplotlib directement (sans pyplot) : elle
n'ouvre aucune fenêtre et fonctionne sur un serveur sans écran.

matplotlib est importé dans les fonctions : ce fichier peut être importé sans
lui (par exemple dans la CI GitHub).
"""

import numpy as np

from modules.apprentissage.evaluation.metriques import courbe_precision_rappel, courbe_roc


def figure_seuil(scores, labels, seuil):
    """
    Dessine la répartition des scores des patches normaux et anormaux, avec le
    seuil choisi. Si les deux courbes se superposent, le modèle sépare mal les
    deux classes.
    """
    from matplotlib.figure import Figure

    scores = np.asarray(scores, dtype=float)
    anormal = np.asarray(labels) > 0

    figure = Figure(figsize=(8, 4.5))
    axe = figure.subplots()

    # Même intervalle pour les deux courbes. "density" : les patches normaux
    # sont bien plus nombreux, on compare donc les formes et pas les effectifs.
    intervalle = (scores.min(), scores.max())
    axe.hist(scores[~anormal], bins=100, range=intervalle, density=True,
             histtype="step", color="tab:blue", label="Patches normaux")
    axe.hist(scores[anormal], bins=100, range=intervalle, density=True,
             histtype="step", color="tab:red", label="Patches anormaux")
    axe.axvline(seuil, linestyle="--", color="black", label=f"Seuil = {seuil:.4f}")

    axe.set_xlabel("Score d'anomalie")
    axe.set_ylabel("Densité")
    axe.set_title("Scores du CSV val et seuil optimisé")
    axe.legend()
    figure.tight_layout()
    return figure


def figure_test(scores, labels, seuil, metriques):
    """
    Dessine la courbe ROC, la courbe précision-rappel et la matrice de
    confusion du CSV test.

    metriques : le dictionnaire renvoyé par metriques.calculer_metriques
    """
    from matplotlib.figure import Figure

    figure = Figure(figsize=(15, 5))
    axe_roc, axe_pr, axe_confusion = figure.subplots(1, 3)

    # 1. Courbe ROC
    taux_fp, taux_vp = courbe_roc(scores, labels)
    axe_roc.plot(taux_fp, taux_vp, color="blue", label=f"AUC = {metriques['auc']:.4f}")
    axe_roc.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axe_roc.set_xlabel("Faux positifs")
    axe_roc.set_ylabel("Vrais positifs")
    axe_roc.set_title("Courbe ROC")
    axe_roc.legend()

    # 2. Courbe précision-rappel
    precision, rappel = courbe_precision_rappel(scores, labels)
    axe_pr.plot(rappel, precision, color="orange", label=f"F1 = {metriques['f1']:.4f}")
    axe_pr.set_xlabel("Rappel")
    axe_pr.set_ylabel("Précision")
    axe_pr.set_title("Courbe précision-rappel")
    axe_pr.legend()

    # 3. Matrice de confusion (lignes : réel, colonnes : prédit)
    matrice = np.array([[metriques["vn"], metriques["fp"]],
                        [metriques["fn"], metriques["vp"]]])
    image = axe_confusion.imshow(matrice, cmap="Blues")
    axe_confusion.set_xticks([0, 1])
    axe_confusion.set_xticklabels(["Normal", "Anormal"])
    axe_confusion.set_yticks([0, 1])
    axe_confusion.set_yticklabels(["Normal", "Anormal"])
    axe_confusion.set_xlabel("Prédit")
    axe_confusion.set_ylabel("Réel")
    axe_confusion.set_title(f"Matrice de confusion (accuracy = {metriques['accuracy']:.4f})")
    for ligne in range(2):
        for colonne in range(2):
            axe_confusion.text(colonne, ligne, str(matrice[ligne, colonne]),
                               ha="center", va="center", fontsize=14, fontweight="bold")
    figure.colorbar(image, ax=axe_confusion, fraction=0.046, pad=0.04)

    figure.suptitle(f"Évaluation sur le CSV test (seuil = {seuil:.4f})", fontsize=13)
    figure.tight_layout()
    return figure