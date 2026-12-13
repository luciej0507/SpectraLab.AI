"""
modules/apprentissage/evaluation/scores.py

Calcul des scores d'anomalie : on charge un modèle depuis MLflow, on prépare
un CSV de patches, puis on calcule le score de chaque patch.

Ces fonctions sont utilisées par les scripts lancés par l'API : le seuil et le
test (tous les patches d'un CSV) et l'analyse d'un cube.

Les imports lourds (torch, mlflow, numpy) sont faits à l'intérieur des
fonctions : ainsi ce fichier peut être importé (et testé) sans torch.
"""

import hashlib
import os
import tempfile
from pathlib import Path

import pandas as pd

from modules.config import MLFLOW_URL_INTERNE
from modules.datasets.chemins import DATASETS_PATH

# Dossier temporaire où sont écrits les CSV avec des chemins absolus
DOSSIER_CSV_TEMP = Path(tempfile.gettempdir()) / "api_csv"


def verifier_dataset(dataset) -> Path:
    """
    Vérifie que le dataset est bien dans le dossier des datasets (DATASETS_PATH).

    Cela empêche de demander de lire un fichier ailleurs sur le serveur.
    Lève ValueError sinon. Renvoie le chemin complet du dataset.
    """
    chemin = Path(dataset).resolve()
    racine = Path(DATASETS_PATH).resolve()
    if racine != chemin and racine not in chemin.parents:
        raise ValueError(f"Dataset hors du dossier autorisé : {dataset}")
    return chemin


def choisir_device() -> str:
    """Renvoie "cuda" si un GPU est visible, sinon "cpu"."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def charger_modele_mlflow(run_id: str):
    """
    Charge le modèle enregistré dans MLflow pour ce run, et le prépare pour
    l'inférence (mode évaluation, sur le GPU s'il est visible).

    Le modèle est celui que le script d'entraînement a enregistré dans
    l'artefact "model" du run, à chaque amélioration de la loss.

    Cette fonction recharge le modèle à chaque appel.
    Lève FileNotFoundError si le modèle ne peut pas être chargé.
    """
    import mlflow
    import mlflow.pytorch
    import torch

    mlflow.set_tracking_uri(MLFLOW_URL_INTERNE)
    device = choisir_device()
    try:
        # weights_only=False est nécessaire : le modèle a été enregistré
        # en entier (pickle). Il vient de notre propre serveur MLflow.
        modele = mlflow.pytorch.load_model(
            f"runs:/{run_id}/model", map_location=device, weights_only=False
        )
    except Exception as erreur:
        raise FileNotFoundError(
            f"Impossible de charger le modèle du run {run_id} : {erreur}"
        ) from erreur

    # Un modèle entraîné sur GPU garde en mémoire "je suis sur le GPU" dans ses
    # métriques (torchmetrics). map_location ne change pas cette information :
    # sur un ordinateur sans GPU, modele.to("cpu") échouerait ("no NVIDIA driver").
    # On la remet donc sur le processeur. (Sans effet sur un ordinateur qui a un GPU.)
    if device == "cpu":
        for partie in modele.modules():
            if hasattr(partie, "_device"):
                partie._device = torch.device("cpu")

    modele.eval()          # mode inférence (pas d'entraînement)
    modele.to(device)
    return modele


def csv_absolu(csv: Path, racine_patches: Path) -> Path:
    """
    Copie le CSV en rendant absolus les chemins des fichiers de patches.

    Dans le CSV d'origine, path_dat et path_npy sont relatifs à
    racine_patches (comme dans fastflow_mlflow.py). Un chemin déjà absolu
    reste inchangé. La copie est gardée dans un dossier temporaire.
    """
    DOSSIER_CSV_TEMP.mkdir(exist_ok=True)
    nom = hashlib.md5(str(csv).encode()).hexdigest() + ".csv"
    copie = DOSSIER_CSV_TEMP / nom

    # Si la copie existe déjà, on la réutilise
    if copie.exists():
        return copie

    df = pd.read_csv(csv)
    for colonne in ("path_dat", "path_npy"):
        df[colonne] = df[colonne].map(lambda p: str(Path(racine_patches) / p))
    df.to_csv(copie, index=False)
    return copie


def scores_dataset(modele, csv_absolu_path, progression=None, batch_size=128):
    """
    Calcule le score de tous les patches d'un CSV (comme run_inference dans
    les notebooks). Renvoie deux tableaux numpy : les scores et les labels.

    csv_absolu_path : CSV dont les chemins de patches sont absolus (voir csv_absolu)
    progression     : fonction facultative appelée après chaque lot avec
                      (nombre de patches traités, nombre total de patches)
    """
    import numpy as np
    import torch

    from modules.apprentissage.entrainement.hsi_datamodule import HSIDataModule

    # Nombre de processus qui lisent les patches en parallèle.
    # Modifiable avec EVALUATION_NB_WORKERS dans le .env (voir docker-compose.yml).
    nb_workers = int(os.getenv("EVALUATION_NB_WORKERS", "4"))

    # Même préparation des données que dans les notebooks : on ne veut que le split "test"
    donnees = HSIDataModule(
        train_csv=None, test_csv=csv_absolu_path,
        batch_size=batch_size, num_workers=nb_workers,
    )
    donnees._setup(stage="test")
    chargeur = donnees.test_dataloader()
    total = len(chargeur.dataset)

    device = choisir_device()
    scores = []
    labels = []
    for lot in chargeur:
        image = lot.image.to(device)
        with torch.no_grad():
            sortie = modele(image)
        scores.extend(sortie.pred_score.flatten().cpu().tolist())
        labels.extend(lot.gt_label.cpu().tolist())
        if progression is not None:
            progression(len(scores), total)

    return np.array(scores), np.array(labels, dtype=int)