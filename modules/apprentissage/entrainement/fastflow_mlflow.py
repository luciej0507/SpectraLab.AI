"""
Entraînement FastFlow (HSI, anomalib), lancé par l'application Streamlit.

Utilisation : python fastflow_mlflow.py --dossier <dossier_du_run>

Le dossier du run contient config.json, écrit par l'application. Le script y
écrit status.json (état lu par Streamlit) et resultats/ (checkpoints, logs).
Le GPU est choisi par l'application avec la variable CUDA_VISIBLE_DEVICES : le
script ne voit donc qu'un seul GPU, toujours numéroté 0.

Les fichiers hsi_datamodule.py et dataloader_patches.py doivent être dans le
même dossier que ce script.
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.pytorch
import pandas as pd
import torch
from anomalib.engine import Engine
from anomalib.metrics import Evaluator
from anomalib.models import Fastflow
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger

from hsi_datamodule import HSIDataModule

from modules.config import MLFLOW_NOM_MODELE_REGISTRY


# Informations ajoutées à chaque écriture du statut : identifiants du run
# MLflow (pour le lien dans Streamlit) et historique de la loss (pour la courbe)
INFOS_FIXES = {}


def parse_args():
    parser = argparse.ArgumentParser(description="Entraînement FastFlow (HSI, anomalib)")
    parser.add_argument("--dossier", type=str, required=True,
                        help="Dossier du run (contient config.json)")
    return parser.parse_args()

def ecrire_journal(message: str):
    """Écrit une ligne dans le journal, précédée de l'heure (ex. : [11:34:27] [INFO] ...)."""
    heure = datetime.now().strftime("%H:%M:%S")
    print(f"[{heure}] {message}", flush=True)

def write_status(status_file: Path, **kwargs):
    """Écrit l'état courant de l'entraînement dans un fichier JSON lu par Streamlit."""
    payload = {"updated_at": datetime.now().isoformat(), **INFOS_FIXES, **kwargs}
    temporaire = status_file.with_suffix(".tmp")
    try:
        # Écriture puis remplacement : Streamlit ne lit jamais un fichier à moitié écrit
        temporaire.write_text(json.dumps(payload))
        os.replace(temporaire, status_file)
    except Exception as e:
        ecrire_journal(f"[WARN] Impossible d'écrire le status file : {e}")


def preparer_csv(chemin, labels, racine_patches, sortie: Path) -> Path:
    """
    Copie le CSV en ne gardant que les labels voulus (None = tous les labels).

    Les chemins des fichiers de patches (colonnes path_dat et path_npy) sont
    relatifs à racine_patches dans le CSV d'origine : on les rend absolus, car
    la copie est rangée dans un autre dossier.
    """
    df = pd.read_csv(chemin)
    if labels is not None:
        df = df[df["label"].isin(labels)]
    if df.empty:
        raise ValueError(f"Aucun patch à utiliser dans {chemin} (labels retenus : {labels})")

    # Un chemin déjà absolu reste inchangé
    for colonne in ("path_dat", "path_npy"):
        df[colonne] = df[colonne].map(lambda p: str(Path(racine_patches) / p))

    df.to_csv(sortie, index=False)
    return sortie


# Callback personnalisé : affiche la loss à la fin de chaque epoch et met à jour
# le fichier de statut lu par Streamlit.
# Le modèle n'est plus enregistré dans MLflow ici : c'était long (environ 50 s
# par epoch) et cela créait une version du modèle à chaque epoch. L'enregistrement
# se fait maintenant une seule fois, à la fin de l'entraînement (voir main).
class EpochLogger(Callback):
    def __init__(self, status_file: Path, max_epochs: int):
        self.status_file = status_file
        self.max_epochs = max_epochs

    def on_train_start(self, trainer, pl_module):
        write_status(self.status_file, state="running", epoch=0,
                     total_epochs=self.max_epochs, loss=None)

    def on_train_epoch_end(self, trainer, pl_module):
        loss = trainer.callback_metrics.get("train_loss_epoch", "N/A")
        epoch = trainer.current_epoch + 1
        total = trainer.max_epochs
        if loss != "N/A":
            ecrire_journal(f"[Epoch {epoch}/{total}] train_loss = {loss:.4f}")
            loss_value = float(loss)
            INFOS_FIXES["historique_loss"].append(loss_value)
        else:
            ecrire_journal(f"[Epoch {epoch}/{total}] train_loss = N/A")
            loss_value = None

        write_status(self.status_file, state="running", epoch=epoch,
                     total_epochs=total, loss=loss_value)


def main():
    args = parse_args()
    dossier = Path(args.dossier)
    status_file = dossier / "status.json"
    config = json.loads((dossier / "config.json").read_text())

    try:
        if config["modele"] != "FastFlow":
            raise ValueError(f"Modèle non pris en charge : {config['modele']}")

        hyperparametres = config["hyperparametres"]
        generaux = config["parametres_generaux"]

        # --- CSV : on ne garde que les labels retenus (0 en non supervisé) ---
        ecrire_journal("[INFO] Préparation des CSV...")
        dossier_csv = dossier / "csv"
        dossier_csv.mkdir(exist_ok=True)
        labels = config["labels_retenus"]
        racine = config["racine_patches"]
        train_csv = preparer_csv(config["csv"]["train"], labels, racine, dossier_csv / "train.csv")
        if "val" in config["csv"]:
            val_csv = preparer_csv(config["csv"]["val"], labels, racine, dossier_csv / "val.csv")
        else:
            # Validation désactivée : le DataModule veut quand même un CSV
            # pour chaque split, ils ne seront pas utilisés
            val_csv = train_csv
        test_csv = train_csv

        # --- Dossier des résultats (checkpoints, logs) ---
        save_dir = dossier / "resultats"
        save_dir.mkdir(exist_ok=True)

        # --- GPU : un seul est visible (choisi par l'application) ---
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
        # Sur GPU : le seul GPU visible, numéroté 0 (liste). Sur processeur,
        # Lightning veut un nombre de processus : 1 (une liste serait refusée).
        devices = [0] if accelerator == "gpu" else 1

        # --- MLflow : un seul run, ouvert avant l'entraînement ---
        # Ce run est utilisé à la fois par Lightning (métriques, hyperparamètres)
        # et par les appels mlflow.pytorch.log_model() dans EpochLogger.

        # Un experiment par dataset : on prend le nom du dossier du dataset
        nom_experience = Path(config["dataset"]).name
        # Utilisateur qui a lancé l'entraînement (transmis par le worker)
        utilisateur = config.get("utilisateur", "inconnu")
        # Nom du run : modèle, utilisateur, date et heure
        date_heure = datetime.now().strftime("%Y%m%d_%H%M")
        nom_run = f"{config['modele'].lower()}_{utilisateur}_{date_heure}"

        # Tags qui permettent de filtrer les runs dans MLflow
        tags = {
            "utilisateur": utilisateur,
            "modele": config["modele"],
            "dataset": nom_experience,
        }

        mlflow.set_tracking_uri(config["mlflow_uri"])
        mlflow.set_experiment(nom_experience)
        mlflow_logger = MLFlowLogger(
            experiment_name=nom_experience,
            tracking_uri=config["mlflow_uri"],
            run_name=nom_run,
            tags=tags,
        )
        mlflow.start_run(run_id=mlflow_logger.run_id)

        # Identifiants transmis à Streamlit pour le lien vers MLflow
        INFOS_FIXES.update(
            run_id=mlflow_logger.run_id,
            experiment_id=mlflow_logger.experiment_id,
            historique_loss=[],
        )
        write_status(status_file, state="starting")

        # --- DataModule ---
        ecrire_journal("[INFO] Chargement des datasets...")
        datamodule = HSIDataModule(
            train_csv=train_csv,
            test_csv=test_csv,
            val_csv=val_csv,
            batch_size=generaux["batch_size"],
            num_workers=generaux["num_workers"],
        )

        # --- Modèle : les hyperparamètres choisis dans l'application ---
        ecrire_journal("[INFO] Chargement du modèle FastFlow...")
        model = Fastflow(**hyperparametres, visualizer=False)
        model.evaluator = Evaluator(val_metrics=[], test_metrics=[])

        # --- Sauvegarde du meilleur modèle ---
        # save_last=False : on n'écrit plus un second checkpoint (le dernier) à
        # chaque epoch, seul le meilleur est gardé.
        checkpoint_callback = ModelCheckpoint(
            monitor="train_loss_epoch",
            mode="min",
            save_top_k=1,
            save_last=False,
            filename="best_model_fastflow-{epoch:03d}",
        )

        # --- Engine ---
        engine = Engine(
            max_epochs=generaux["epochs"],
            accelerator=accelerator,
            devices=devices,
            default_root_dir=save_dir,
            logger=[CSVLogger(save_dir=save_dir, name="csv_logs"), mlflow_logger],
            callbacks=[
                checkpoint_callback,
                EpochLogger(status_file, generaux["epochs"]),
            ],
            limit_val_batches=1.0 if generaux["validation"] else 0,
            enable_progress_bar=False,  # garde le journal lisible dans Streamlit
        )

        # --- Hyperparamètres et configuration envoyés à MLflow ---
        mlflow_logger.log_hyperparams({
            **hyperparametres,
            **generaux,
            "modele": config["modele"],
            "type_apprentissage": config["type_apprentissage"],
            "split": config["split"],
            "format_patches": config["format_patches"],
            "fraction_csv": config["fraction_csv"],
            "dataset": config["dataset"],
        })
        mlflow_logger.experiment.log_artifact(mlflow_logger.run_id, str(dossier / "config.json"))

        # --- Entraînement ---
        ecrire_journal("[INFO] Démarrage de l'entraînement")
        engine.fit(model=model, datamodule=datamodule)
        ecrire_journal("[INFO] Entraînement terminé avec succès !")

        best_ckpt = checkpoint_callback.best_model_path
        if best_ckpt:
            mlflow_logger.experiment.log_artifact(mlflow_logger.run_id, best_ckpt)
            ecrire_journal(f"[INFO] Checkpoint loggé dans MLflow : {best_ckpt}")

            # --- Enregistrement du modèle dans MLflow (une seule fois) ---
            # Le modèle en mémoire est celui de la dernière epoch. On recharge
            # les poids du meilleur checkpoint pour enregistrer le vrai meilleur.
            ecrire_journal("[INFO] Enregistrement du meilleur modèle dans MLflow...")
            model.cpu()
            checkpoint = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(checkpoint["state_dict"])
            mlflow.pytorch.log_model(
                pytorch_model=model,
                artifact_path="model",
                registered_model_name=MLFLOW_NOM_MODELE_REGISTRY,
                serialization_format="pickle",
                # Ne pas attendre 300 s la confirmation d'enregistrement
                # dans le registry : cela retardait la fin du process
                # (et donc la libération du GPU).
                await_registration_for=10,
            )
            meilleur_score = float(checkpoint_callback.best_model_score)
            ecrire_journal(f"[INFO] Meilleur modèle loggé dans MLflow (loss={meilleur_score:.4f})")

        mlflow_logger.finalize("success")
        write_status(status_file, state="done", epoch=generaux["epochs"],
                     total_epochs=generaux["epochs"],
                     loss=(INFOS_FIXES["historique_loss"] or [None])[-1])

    except Exception as e:
        ecrire_journal(f"[ERREUR] {type(e).__name__} : {e}")
        # Époque et loss atteintes avant l'arrêt, pour que Streamlit les affiche
        # (le nombre de valeurs de l'historique est le nombre d'époques terminées)
        historique = INFOS_FIXES.get("historique_loss", [])
        total_epochs = config.get("parametres_generaux", {}).get("epochs")
        write_status(
            status_file,
            state="error",
            message=str(e),
            epoch=len(historique),
            total_epochs=total_epochs,
            loss=historique[-1] if historique else None,
        )

        # Clôturer le run (statut FAILED) pour ne pas laisser un run "orphelin"
        # affiché comme actif dans l'UI MLflow
        try:
            mlflow.end_run(status="FAILED")
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()