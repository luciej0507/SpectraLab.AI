"""Tests du calcul de l'espace disque, sur de petits dossiers temporaires."""

import json

import mongomock

from modules import espace_disque
from modules.jobs import TYPE_ENTRAINEMENT, creer_job


def creer_fichier(chemin, taille):
    """Crée un fichier de la taille demandée (en octets)."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_bytes(b"0" * taille)


def test_formater_taille():
    """Les tailles sont écrites avec l'unité la plus lisible."""
    assert espace_disque.formater_taille(500) == "500 o"
    assert espace_disque.formater_taille(1536) == "1,5 Ko"
    assert espace_disque.formater_taille(2 * 1024 ** 3) == "2,0 Go"


def test_tailles_datasets(tmp_path):
    """Les patches sont comptés à part et les dossiers exclus sont ignorés."""
    creer_fichier(tmp_path / "ble" / "cube.dat", 100)
    creer_fichier(tmp_path / "ble" / "hsi_data_patching" / "patch.dat", 30)
    creer_fichier(tmp_path / "entrainements" / "mlflow.db", 999)

    lignes = espace_disque.tailles_datasets(tmp_path, [tmp_path / "entrainements"])

    assert lignes == [{"nom": "ble", "origine": 100, "patches": 30, "total": 130}]


def test_tailles_modeles(tmp_path):
    """La taille d'un modèle additionne son dossier et ses fichiers MLflow."""
    dossier = tmp_path / "run1"
    creer_fichier(dossier / "resultats" / "model.ckpt", 50)
    statut = json.dumps({"run_id": "abc"})
    (dossier / "status.json").write_text(statut, encoding="utf-8")

    artefacts = tmp_path / "mlartifacts"
    creer_fichier(artefacts / "1" / "abc" / "artifacts" / "config.json", 10)
    mlmodel = artefacts / "1" / "models" / "m-1" / "artifacts" / "MLmodel"
    mlmodel.parent.mkdir(parents=True)
    mlmodel.write_text("run_id: abc\n", encoding="utf-8")

    jobs = mongomock.MongoClient().db.jobs
    job_id = creer_job(jobs, TYPE_ENTRAINEMENT, {"dataset": "/data/ble"}, "lucie")
    jobs.update_one({"_id": job_id}, {"$set": {"dossier": str(dossier)}})

    lignes = espace_disque.tailles_modeles(jobs, artefacts)

    attendu = 50 + len(statut) + 10 + len("run_id: abc\n")
    assert lignes[0]["total"] == attendu
    assert lignes[0]["dataset"] == "ble"