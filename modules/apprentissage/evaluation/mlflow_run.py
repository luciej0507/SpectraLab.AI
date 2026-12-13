"""
modules/apprentissage/evaluation/mlflow_run.py

Lecture et écriture des résultats d'évaluation dans un run MLflow.

Les résultats sont enregistrés dans le run du modèle : ils suivent donc le
modèle. Le script lancé par l'API les écrit, l'API les lit.

Ce qui est enregistré dans le run :
  - onglet "Metrics" : le seuil (seuil_optimal, seuil_f1, seuil_precision,
    seuil_rappel, seuil_auc) et les métriques du test (test_accuracy, test_f1,
    test_precision, test_rappel, test_auc, test_vp, test_fp, test_vn, test_fn) ;
  - onglet "Artifacts", dossier "evaluation" : les scores bruts (CSV) et les
    figures. Avec les scores bruts, on peut refaire un calcul sans repasser
    par le GPU.

Les imports lourds (mlflow) sont faits dans les fonctions, comme dans scores.py.
"""

import tempfile
from pathlib import Path

import pandas as pd

from modules.apprentissage.evaluation.scores import csv_absolu, verifier_dataset
from modules.apprentissage.gestion_entrainement import DOSSIER_PATCHING, chemin_csv
from modules.config import MLFLOW_URL_INTERNE

# Nom des valeurs enregistrées dans le run MLflow (onglet "Metrics")
METRIQUE_SEUIL = "seuil_optimal"
METRIQUE_F1 = "seuil_f1"
METRIQUE_PRECISION = "seuil_precision"
METRIQUE_RAPPEL = "seuil_rappel"
METRIQUE_AUC_SEUIL = "seuil_auc"

# Les métriques du test sont enregistrées avec ce début de nom : test_accuracy...
PREFIXE_TEST = "test_"

# Dossier (dans les artefacts du run) qui contient les scores et les figures
DOSSIER_ARTEFACTS = "evaluation"

# Figure enregistrée par chaque étape (voir evaluer_mlflow.py)
FIGURES = {"seuil": "seuil_val.png", "test": "test_metriques.png"}


def client_mlflow():
    """Renvoie un client pour parler au serveur MLflow."""
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=MLFLOW_URL_INTERNE)


def lire_run(run_id: str):
    """Lit le run MLflow. Lève FileNotFoundError s'il n'existe pas."""
    try:
        return client_mlflow().get_run(run_id)
    except Exception as erreur:
        raise FileNotFoundError(f"Run MLflow introuvable : {run_id} ({erreur})") from erreur


# ---------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------

def lire_seuil_stocke(run_id: str):
    """
    Renvoie le seuil enregistré dans MLflow pour ce run (dictionnaire),
    ou None s'il n'a pas encore été calculé.
    """
    return lire_seuil_stocke_depuis(lire_run(run_id).data.metrics)


def lire_evaluation_stockee(run_id: str) -> dict:
    """
    Renvoie tout ce que le script d'évaluation a enregistré dans le run : le seuil et les
    métriques du test.

    Dictionnaire renvoyé :
        run_id : l'identifiant du run
        seuil  : seuil, f1, precision, rappel, auc (val) et seuil_degenere
                 (True ou False), ou None si le seuil n'est pas calculé
        test   : métriques du test (accuracy, f1, precision, rappel, auc, vp,
                 fp, vn, fn), avec seuil_utilise, fraction (en %) et
                 nb_patches, ou None si le test n'a pas été fait

    Lève FileNotFoundError si le run n'existe pas.
    """
    run = lire_run(run_id)
    metriques = run.data.metrics
    tags = run.data.tags

    # Le seuil
    seuil = None
    stocke = lire_seuil_stocke_depuis(metriques)
    if stocke is not None:
        seuil = {
            **stocke,
            "auc": metriques.get(METRIQUE_AUC_SEUIL),
            "seuil_degenere": tags.get("seuil_degenere") == "oui",
        }

    # Le test : toutes les métriques qui commencent par "test_"
    test = None
    valeurs = {
        nom[len(PREFIXE_TEST):]: valeur
        for nom, valeur in metriques.items()
        if nom.startswith(PREFIXE_TEST)
    }
    if valeurs:
        test = {
            **valeurs,
            "seuil_utilise": _en_nombre(tags.get("test_seuil")),
            "fraction": _en_nombre(tags.get("test_fraction")),
            "nb_patches": _en_nombre(tags.get("test_nb_patches")),
        }

    return {"run_id": run_id, "seuil": seuil, "test": test}


def lire_seuil_stocke_depuis(metriques: dict):
    """Renvoie le seuil (comme lire_seuil_stocke) à partir des métriques déjà lues, ou None."""
    if METRIQUE_SEUIL not in metriques:
        return None
    return {
        "seuil": metriques[METRIQUE_SEUIL],
        "f1": metriques.get(METRIQUE_F1),
        "precision": metriques.get(METRIQUE_PRECISION),
        "rappel": metriques.get(METRIQUE_RAPPEL),
    }


def _en_nombre(texte):
    """Transforme un tag MLflow (toujours du texte) en nombre. Renvoie None s'il est absent."""
    if texte is None:
        return None
    nombre = float(texte)
    return int(nombre) if nombre.is_integer() else nombre


def lire_figure(run_id: str, etape: str) -> bytes:
    """
    Renvoie l'image PNG de la figure d'une étape ("seuil" ou "test"), lue dans
    les artefacts du run.

    Lève ValueError si l'étape est inconnue, et FileNotFoundError si la
    figure n'existe pas (calcul pas encore fait, ou fait avant ce changement).
    """
    if etape not in FIGURES:
        raise ValueError(f"Étape inconnue : {etape} (attendu : seuil ou test)")

    with tempfile.TemporaryDirectory() as dossier:
        try:
            chemin = client_mlflow().download_artifacts(
                run_id, f"{DOSSIER_ARTEFACTS}/{FIGURES[etape]}", dossier
            )
        except Exception as erreur:
            raise FileNotFoundError(f"Figure introuvable pour le run {run_id} : {erreur}") from erreur
        return Path(chemin).read_bytes()


def preparer_csv(run_id: str, split: str, fraction=None):
    """
    Retrouve le CSV d'un split du run à partir de ses paramètres MLflow
    (dataset, format_patches, fraction_csv), avec des chemins absolus.

    split    : "train", "val" ou "test"
    fraction : fraction du CSV en pourcentage. Sans valeur, on prend celle
               utilisée par le run pour l'entraînement (fraction_csv).

    Renvoie (CSV avec chemins absolus, CSV d'origine).
    Lève ValueError si le run n'a pas les paramètres nécessaires, et
    FileNotFoundError si le CSV n'existe pas.
    """
    parametres = lire_run(run_id).data.params

    noms_necessaires = ["dataset", "format_patches"]
    if fraction is None:
        noms_necessaires.append("fraction_csv")
    for nom in noms_necessaires:
        if nom not in parametres:
            raise ValueError(f"Le run {run_id} n'a pas le paramètre MLflow « {nom} ».")

    dossier = verifier_dataset(parametres["dataset"])
    if fraction is None:
        fraction = float(parametres["fraction_csv"])

    csv = chemin_csv(dossier, split, parametres["format_patches"], int(fraction))
    return csv_absolu(csv, dossier / DOSSIER_PATCHING), csv


def preparer_csv_train(run_id: str):
    """
    Retrouve le CSV train du run, avec des chemins absolus.

    Toujours le split "train" (normaux et anormaux), comme dans le notebook,
    avec la fraction utilisée par le run. Renvoie (CSV absolu, CSV d'origine).
    """
    return preparer_csv(run_id, "train")


# ---------------------------------------------------------------------------
# Écriture
# ---------------------------------------------------------------------------

def ecrire_seuil(run_id: str, resultat: dict, csv, nb_patches: int):
    """Enregistre le seuil dans le run MLflow (métriques et tags)."""
    client = client_mlflow()
    client.log_metric(run_id, METRIQUE_SEUIL, resultat["seuil"])
    client.log_metric(run_id, METRIQUE_F1, resultat["f1"])
    client.log_metric(run_id, METRIQUE_PRECISION, resultat["precision"])
    client.log_metric(run_id, METRIQUE_RAPPEL, resultat["rappel"])
    # Pour savoir plus tard d'où vient le seuil
    client.set_tag(run_id, "seuil_csv", str(csv))
    client.set_tag(run_id, "seuil_nb_patches", str(nb_patches))


def ecrire_metriques(run_id: str, metriques: dict, prefixe: str = ""):
    """
    Enregistre des métriques dans le run MLflow.

    metriques : dictionnaire nom -> nombre
    prefixe   : texte ajouté devant chaque nom (par exemple "test_")
    """
    client = client_mlflow()
    for nom, valeur in metriques.items():
        client.log_metric(run_id, prefixe + nom, float(valeur))


def ecrire_tags(run_id: str, tags: dict):
    """Enregistre des tags (textes) dans le run MLflow."""
    client = client_mlflow()
    for nom, valeur in tags.items():
        client.set_tag(run_id, nom, str(valeur))


def ecrire_scores(run_id: str, scores, labels, nom_fichier: str):
    """
    Enregistre les scores bruts dans les artefacts du run, sous forme d'un
    CSV à deux colonnes : score et label (une ligne par patch, dans l'ordre
    du CSV de patches).
    """
    tableau = pd.DataFrame({"score": scores, "label": labels})
    with tempfile.TemporaryDirectory() as dossier:
        chemin = Path(dossier) / nom_fichier
        tableau.to_csv(chemin, index=False)
        client_mlflow().log_artifact(run_id, str(chemin), artifact_path=DOSSIER_ARTEFACTS)


def ecrire_figure(run_id: str, figure, nom_fichier: str):
    """Enregistre une figure matplotlib (en image PNG) dans les artefacts du run."""
    client_mlflow().log_figure(run_id, figure, f"{DOSSIER_ARTEFACTS}/{nom_fichier}")