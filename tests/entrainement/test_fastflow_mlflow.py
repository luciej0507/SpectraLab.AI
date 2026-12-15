"""
tests/entrainement/test_fastflow_mlflow.py : tests de l'entraînement.

Un test de fumée vérifie seulement que la chaîne "tourne jusqu'au bout" : on
lance le vrai script d'entraînement (fastflow_mlflow.py) sur un tout petit jeu
de patches, une seule époque, sur le processeur. On contrôle qu'il se termine
sans erreur, qu'il écrit son fichier d'état et qu'il produit un modèle.

Un second test charge ce modèle et vérifie le format de sa sortie (forme et
valeurs utilisables par le calcul du seuil).

On ne juge pas la qualité du modèle ici (voir validation.py pour le seuil minimal).
L'entraînement n'est lancé qu'une fois pour les deux tests.

Ce test a besoin de torch, anomalib, lightning et mlflow. Sans eux (job "tests"
de la CI), il est ignoré ; il s'exécute dans le job "tests-modele".
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Si une bibliothèque du modèle manque, tout le fichier est ignoré
pytest.importorskip("torch")
pytest.importorskip("anomalib")
pytest.importorskip("lightning")
mlflow = pytest.importorskip("mlflow")

# Racine du projet et script d'entraînement
RACINE = Path(__file__).resolve().parents[2]
SCRIPT = RACINE / "modules" / "apprentissage" / "entrainement" / "fastflow_mlflow.py"

# Un patch du mini jeu de données : (bandes, lignes, colonnes).
# Comme dans le vrai format w1, un patch fait une seule ligne.
BANDES = 32
LIGNES = 1
COLONNES = 32
NB_PATCHES = 8


def fabriquer_patches(racine_patches: Path) -> Path:
    """
    Écrit un fichier de patches (.dat et .npy) et le CSV qui les décrit.

    Même organisation que celle écrite par le patching : un fichier .dat
    contient tous les patches, le .npy contient sa forme, et le CSV a une ligne
    par patch. Les chemins du CSV sont relatifs à racine_patches.
    Renvoie le chemin du CSV.
    """
    racine_patches.mkdir(parents=True, exist_ok=True)

    # Des valeurs aléatoires : on ne teste pas la qualité du modèle
    forme = (NB_PATCHES, BANDES, LIGNES, COLONNES)
    patches = np.random.default_rng(0).random(forme).astype("float32")
    patches.tofile(racine_patches / "patches.dat")
    np.save(racine_patches / "forme.npy", forme)

    # Une ligne par patch, tous normaux (label 0)
    lignes = [
        {"path_dat": "patches.dat", "path_npy": "forme.npy", "index": i, "label": 0}
        for i in range(NB_PATCHES)
    ]
    chemin_csv = racine_patches / "train.csv"
    pd.DataFrame(lignes).to_csv(chemin_csv, index=False)
    return chemin_csv


@pytest.fixture(scope="module")
def entrainement(tmp_path_factory):
    """
    Lance une fois l'entraînement (une époque, sur le processeur) et renvoie
    ses chemins : dossier du run, adresse MLflow et résultat du processus.

    scope="module" : l'entraînement n'est fait qu'une fois pour tous les tests
    de ce fichier, au lieu d'une fois par test.
    """
    tmp_path = tmp_path_factory.mktemp("entrainement")
    racine_patches = tmp_path / "patches"
    chemin_csv = fabriquer_patches(racine_patches)

    # Dossier du run : l'application y écrit config.json, le script y écrit status.json
    dossier_run = tmp_path / "run"
    dossier_run.mkdir()

    # MLflow dans une base SQLite du dossier temporaire : aucun serveur nécessaire
    uri_mlflow = f"sqlite:///{tmp_path / 'mlflow.db'}"

    config = {
        "modele": "FastFlow",
        # pre_trained=False : pas de téléchargement des poids, et peu d'étapes
        # dans le flux pour que le test reste rapide
        "hyperparametres": {
            "backbone": "resnet18",
            "pre_trained": False,
            "flow_steps": 2,
            "hidden_ratio": 1.0,
            "conv3x3_only": False,
        },
        "parametres_generaux": {
            "batch_size": 4,
            "epochs": 1,
            "num_workers": 0,
            "validation": False,
        },
        "labels_retenus": [0],
        "racine_patches": str(racine_patches),
        "csv": {"train": str(chemin_csv)},
        "dataset": str(tmp_path / "MiniDataset"),
        "utilisateur": "test",
        "mlflow_uri": uri_mlflow,
        "type_apprentissage": "non_supervise",
        "split": "train",
        "format_patches": "w1_h32_sl1_sc32",
        "fraction_csv": 100,
    }
    (dossier_run / "config.json").write_text(json.dumps(config))

    # Comme le worker : le script est lancé dans un autre processus, sans GPU,
    # avec la racine du projet dans PYTHONPATH (pour les "import modules...").
    environnement = {
        **os.environ,
        "PYTHONPATH": str(RACINE),
        "CUDA_VISIBLE_DEVICES": "",
    }
    resultat = subprocess.run(
        [sys.executable, str(SCRIPT), "--dossier", str(dossier_run)],
        cwd=tmp_path,  # MLflow écrit ses fichiers (mlruns) dans le dossier courant
        env=environnement,
        capture_output=True,
        text=True,
        timeout=600,
    )

    return {"dossier_run": dossier_run, "uri_mlflow": uri_mlflow, "resultat": resultat}


def test_entrainement_une_epoque_sur_cpu_produit_un_modele(entrainement):
    """La chaîne tourne jusqu'au bout et produit un modèle."""
    dossier_run = entrainement["dossier_run"]
    uri_mlflow = entrainement["uri_mlflow"]
    resultat = entrainement["resultat"]

    # En cas d'échec, on affiche la fin du journal pour comprendre pourquoi
    assert resultat.returncode == 0, resultat.stdout[-2000:] + resultat.stderr[-2000:]

    # Le fichier d'état lu par l'application indique que tout s'est bien passé
    statut = json.loads((dossier_run / "status.json").read_text())
    assert statut["state"] == "done"
    assert statut["epoch"] == 1
    assert statut["total_epochs"] == 1
    assert statut["loss"] is not None

    # Un checkpoint (le meilleur modèle) a été écrit sur le disque
    assert list((dossier_run / "resultats").rglob("*.ckpt"))

    # Le modèle a été enregistré dans le registre MLflow
    client = mlflow.MlflowClient(tracking_uri=uri_mlflow, registry_uri=uri_mlflow)
    versions = client.search_model_versions("name = 'fastflow_streamlit'")
    assert len(versions) == 1


def test_sortie_du_modele_a_le_bon_format(entrainement):
    """Le modèle renvoie un score fini par patch, au format attendu par le calcul du seuil."""
    import torch

    uri_mlflow = entrainement["uri_mlflow"]

    # On retrouve le modèle enregistré, comme le fait l'API (adresse runs:/<run>/model)
    client = mlflow.MlflowClient(tracking_uri=uri_mlflow, registry_uri=uri_mlflow)
    version = client.search_model_versions("name = 'fastflow_streamlit'")[0]

    # L'adresse MLflow est un réglage global : on la remet comme avant à la fin
    ancienne_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri_mlflow)
    try:
        modele = mlflow.pytorch.load_model(
            f"runs:/{version.run_id}/model", map_location="cpu", weights_only=False
        )
    finally:
        mlflow.set_tracking_uri(ancienne_uri)
    modele.eval()

    # 5 patches factices, de la même forme que ceux de l'entraînement :
    # (patches, 3 canaux, bandes, colonnes)
    patches = torch.rand(5, 3, BANDES, COLONNES)
    with torch.no_grad():
        sortie = modele(patches)

    # Un score par patch, sous la forme (5, 1) : scores.py l'aplatit en 5 valeurs
    assert tuple(sortie.pred_score.shape) == (5, 1)
    scores = sortie.pred_score.flatten()
    assert len(scores) == 5

    # Les scores sont des nombres utilisables (ni NaN ni infini). Ils ne sont
    # pas bornés entre 0 et 1 : le seuil est calculé sur ces scores bruts.
    assert torch.isfinite(scores).all()