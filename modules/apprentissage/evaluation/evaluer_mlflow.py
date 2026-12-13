"""
Évaluation d'un modèle entraîné (HSI, anomalib), lancée par l'API.

Utilisation : python evaluer_mlflow.py --dossier <dossier_de_l_evaluation>

Le dossier de l'évaluation contient config.json, écrit par l'application :

    {"run_id": "...", "etape": "seuil", "fraction_test": 100}

    run_id        : identifiant du run MLflow qui contient le modèle
    etape         : "seuil" ou "test" (voir plus bas)
    fraction_test : fraction du CSV test en pourcentage (étape "test" seulement,
                    100 par défaut)

Le script y écrit status.json (état lu par Streamlit). Son journal (print) est
écrit par l'API dans un fichier.

Deux étapes, lancées séparément :

  "seuil" : scores de tous les patches du CSV val (normaux et anormaux), puis
            seuil qui donne le meilleur F1. Le seuil est enregistré dans le run
            MLflow, avec les scores bruts et une figure.

  "test"  : scores de tous les patches du CSV test, puis accuracy, F1 et AUC avec
            le seuil enregistré par l'étape "seuil" (elle doit donc être faite
            avant). Les métriques sont enregistrées dans le run MLflow, avec les
            scores bruts et les figures (ROC, précision-rappel, matrice de
            confusion).

L'API lance le script sans GPU (variable CUDA_VISIBLE_DEVICES vide) : le calcul
se fait sur le processeur. Elle met aussi la racine du projet dans PYTHONPATH
(pour les "import modules...").

Le script se termine par une erreur (code de sortie différent de 0) si
l'évaluation échoue : l'API note alors le job en erreur.
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

from modules.apprentissage.evaluation import figures
from modules.apprentissage.evaluation.metriques import calculer_auc, calculer_metriques
from modules.apprentissage.evaluation.mlflow_run import (
    METRIQUE_AUC_SEUIL,
    PREFIXE_TEST,
    ecrire_figure,
    ecrire_metriques,
    ecrire_scores,
    ecrire_seuil,
    ecrire_tags,
    lire_seuil_stocke,
    preparer_csv,
)
from modules.apprentissage.evaluation.scores import charger_modele_mlflow, scores_dataset
from modules.apprentissage.evaluation.seuil import meilleur_seuil, seuil_est_degenere

# Les deux étapes possibles
ETAPE_SEUIL = "seuil"
ETAPE_TEST = "test"

# Fraction du CSV test utilisée si la configuration n'en donne pas
FRACTION_TEST_PAR_DEFAUT = 100

# Secondes minimum entre deux écritures de la progression dans status.json
INTERVALLE_PROGRESSION = 1


# ---------------------------------------------------------------------------
# Journal et état
# ---------------------------------------------------------------------------

def ecrire_journal(message: str):
    """Écrit une ligne dans le journal, précédée de l'heure (ex. : [11:34:27] [INFO] ...)."""
    heure = datetime.now().strftime("%H:%M:%S")
    print(f"[{heure}] {message}", flush=True)


def ecrire_statut(fichier_statut: Path, **infos):
    """Écrit l'état courant de l'évaluation dans un fichier JSON lu par Streamlit."""
    contenu = {"updated_at": datetime.now().isoformat(), **infos}
    temporaire = fichier_statut.with_suffix(".tmp")
    try:
        # Écriture puis remplacement : Streamlit ne lit jamais un fichier à moitié écrit
        temporaire.write_text(json.dumps(contenu))
        os.replace(temporaire, fichier_statut)
    except Exception as erreur:
        ecrire_journal(f"[WARN] Impossible d'écrire le status file : {erreur}")


def creer_progression(fichier_statut: Path, infos: dict):
    """
    Prépare la fonction appelée par scores_dataset après chaque lot de patches.

    Elle écrit l'avancement dans status.json, mais au plus une fois par seconde
    (il y a des milliers de lots : écrire à chacun serait inutile).
    """
    derniere_ecriture = {"heure": float("-inf")}

    def progression(traites, total):
        maintenant = time.monotonic()
        est_fini = traites >= total
        if not est_fini and maintenant - derniere_ecriture["heure"] < INTERVALLE_PROGRESSION:
            return
        derniere_ecriture["heure"] = maintenant
        ecrire_statut(fichier_statut, state="running", traites=traites, total=total, **infos)

    return progression


# ---------------------------------------------------------------------------
# Les deux étapes
# ---------------------------------------------------------------------------

def enregistrer_sans_risque(texte: str, action):
    """
    Exécute action(), et note un avertissement dans le journal si elle échoue.

    Sert pour ce qui n'est pas essentiel (scores bruts, figures) : si
    l'enregistrement échoue, on ne veut pas perdre un calcul de plusieurs
    minutes alors que le seuil ou les métriques sont déjà enregistrés.
    """
    try:
        action()
    except Exception as erreur:
        ecrire_journal(f"[WARN] {texte} non enregistré : {erreur}")


def etape_seuil(run_id: str, progression) -> dict:
    """
    Calcule le seuil optimisé sur le CSV val et l'enregistre dans MLflow.

    Renvoie le résultat : seuil, f1, precision, rappel, auc (sur le val),
    degenere (True si le seuil déclare tous les patches anormaux) et nb_patches.
    """
    csv_absolu, csv = preparer_csv(run_id, "val")

    ecrire_journal(f"[INFO] Chargement du modèle du run {run_id}")
    modele = charger_modele_mlflow(run_id)

    ecrire_journal(f"[INFO] Calcul des scores du CSV val : {csv}")
    scores, labels = scores_dataset(modele, csv_absolu, progression)

    resultat = meilleur_seuil(scores, labels)
    resultat["auc"] = calculer_auc(scores, labels)
    resultat["degenere"] = seuil_est_degenere(scores, resultat["seuil"])
    resultat["nb_patches"] = len(scores)
    ecrire_journal(
        f"[INFO] Seuil optimisé : {resultat['seuil']:.4f} "
        f"(F1 = {resultat['f1']:.4f}, AUC val = {resultat['auc']:.4f})"
    )
    if resultat["degenere"]:
        ecrire_journal(
            "[WARN] Ce seuil déclare TOUS les patches anormaux : le modèle ne "
            "sépare pas les patches normaux des patches anormaux sur le val."
        )

    # L'essentiel d'abord : le seuil et ses tags
    ecrire_seuil(run_id, resultat, csv, len(scores))
    ecrire_metriques(run_id, {METRIQUE_AUC_SEUIL: resultat["auc"]})
    ecrire_tags(run_id, {"seuil_degenere": "oui" if resultat["degenere"] else "non"})

    # Puis les scores bruts et la figure
    enregistrer_sans_risque(
        "Les scores du val",
        lambda: ecrire_scores(run_id, scores, labels, "scores_val.csv"),
    )
    enregistrer_sans_risque(
        "La figure du seuil",
        lambda: ecrire_figure(
            run_id, figures.figure_seuil(scores, labels, resultat["seuil"]), "seuil_val.png"
        ),
    )
    return resultat


def etape_test(run_id: str, fraction_test, progression) -> dict:
    """
    Calcule les métriques sur le CSV test avec le seuil enregistré dans MLflow,
    et les enregistre dans le run.

    Lève ValueError si le seuil n'a pas encore été calculé.
    Renvoie le résultat : accuracy, f1, precision, rappel, auc, vp, fp, vn, fn,
    seuil (celui utilisé) et nb_patches.
    """
    # On vérifie le seuil tout de suite, avant de charger le modèle
    stocke = lire_seuil_stocke(run_id)
    if stocke is None:
        raise ValueError(
            "Le seuil de ce modèle n'est pas encore calculé : "
            "lance d'abord l'étape « seuil », puis refais l'évaluation sur le test."
        )
    seuil = stocke["seuil"]

    csv_absolu, csv = preparer_csv(run_id, "test", fraction_test)

    ecrire_journal(f"[INFO] Chargement du modèle du run {run_id}")
    modele = charger_modele_mlflow(run_id)

    ecrire_journal(f"[INFO] Calcul des scores du CSV test : {csv}")
    scores, labels = scores_dataset(modele, csv_absolu, progression)

    metriques = calculer_metriques(scores, labels, seuil)
    ecrire_journal(
        f"[INFO] Test avec le seuil {seuil:.4f} : accuracy = {metriques['accuracy']:.4f}, "
        f"F1 = {metriques['f1']:.4f}, AUC = {metriques['auc']:.4f}"
    )

    # L'essentiel d'abord : les métriques et leurs tags
    ecrire_metriques(run_id, metriques, prefixe=PREFIXE_TEST)
    ecrire_tags(run_id, {
        "test_csv": csv,
        "test_fraction": fraction_test,
        "test_seuil": seuil,
        "test_nb_patches": len(scores),
    })

    # Puis les scores bruts et les figures
    enregistrer_sans_risque(
        "Les scores du test",
        lambda: ecrire_scores(run_id, scores, labels, "scores_test.csv"),
    )
    enregistrer_sans_risque(
        "Les figures du test",
        lambda: ecrire_figure(
            run_id, figures.figure_test(scores, labels, seuil, metriques), "test_metriques.png"
        ),
    )
    return {**metriques, "seuil": seuil, "nb_patches": len(scores)}


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def executer(dossier: Path) -> dict:
    """
    Lit config.json, fait l'étape demandée et tient status.json à jour.

    Renvoie le résultat de l'étape. En cas d'erreur, écrit l'état "error"
    dans status.json puis relance l'erreur (le script s'arrête avec un code
    différent de 0).
    """
    fichier_statut = dossier / "status.json"
    config = json.loads((dossier / "config.json").read_text())

    run_id = config["run_id"]
    etape = config["etape"]
    infos = {"run_id": run_id, "etape": etape}

    try:
        if etape not in (ETAPE_SEUIL, ETAPE_TEST):
            raise ValueError(f"Étape inconnue : {etape} (attendu : seuil ou test)")

        ecrire_statut(fichier_statut, state="starting", **infos)
        progression = creer_progression(fichier_statut, infos)

        if etape == ETAPE_SEUIL:
            resultat = etape_seuil(run_id, progression)
        else:
            fraction = config.get("fraction_test", FRACTION_TEST_PAR_DEFAUT)
            resultat = etape_test(run_id, fraction, progression)

        ecrire_statut(fichier_statut, state="done", resultat=resultat, **infos)
        ecrire_journal("[INFO] Évaluation terminée avec succès !")
        return resultat

    except Exception as erreur:
        ecrire_journal(f"[ERREUR] {type(erreur).__name__} : {erreur}")
        ecrire_statut(fichier_statut, state="error", message=str(erreur), **infos)
        raise


def lire_arguments():
    """Lit les arguments de la ligne de commande."""
    lecteur = argparse.ArgumentParser(description="Évaluation d'un modèle entraîné (seuil ou test)")
    lecteur.add_argument("--dossier", type=str, required=True,
                         help="Dossier de l'évaluation (contient config.json)")
    return lecteur.parse_args()


def main():
    arguments = lire_arguments()
    executer(Path(arguments.dossier))


if __name__ == "__main__":
    main()