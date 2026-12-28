"""
modules/espace_disque.py

Calcule l'espace occupé sur le serveur : disque, datasets et entraînements.
Ce module lit seulement les fichiers, il ne supprime rien.

Ce module n'importe jamais Streamlit.
"""

import os
import shutil
from pathlib import Path

from modules.accueil_user import formater_date
from modules.apprentissage.etape_patching import DOSSIER_SUIVI
from modules.apprentissage.gestion_entrainement import lire_json
from modules.config import DOSSIER_ENTRAINEMENTS, MLFLOW_DOSSIER_ARTEFACTS
from modules.datasets.chemins import DATASETS_PATH
from modules.jobs import TYPE_ENTRAINEMENT, lister_jobs
from modules.versions_patching import NOM_DOSSIER_PATCHING

# Nombre maximum d'entraînements lus dans la base
LIMITE_ENTRAINEMENTS = 1000


def formater_taille(octets):
    """Écrit une taille en octets de façon lisible, par exemple "1,5 Go"."""
    taille = float(octets)
    for unite in ["o", "Ko", "Mo", "Go"]:
        if taille < 1024:
            break
        taille /= 1024
    else:
        unite = "To"
    if unite == "o":
        return f"{taille:.0f} o"
    return f"{taille:.1f} {unite}".replace(".", ",")


def taille_dossier(chemin, exclus=()):
    """
    Additionne la taille (en octets) de tous les fichiers d'un dossier.

    exclus : dossiers à ne pas compter. Les liens sont ignorés, ainsi que les
    fichiers illisibles. Un dossier absent compte pour 0.
    """
    exclus = [os.path.abspath(e) for e in exclus]
    total = 0
    for dossier, sous_dossiers, fichiers in os.walk(chemin):
        # On retire les dossiers exclus pour que os.walk n'y entre pas
        sous_dossiers[:] = [
            d for d in sous_dossiers
            if os.path.abspath(os.path.join(dossier, d)) not in exclus
        ]
        for fichier in fichiers:
            chemin_fichier = os.path.join(dossier, fichier)
            try:
                if not os.path.islink(chemin_fichier):
                    total += os.path.getsize(chemin_fichier)
            except OSError:
                pass
    return total


def lister_sous_dossiers(chemin):
    """Renvoie les sous-dossiers d'un dossier (liste vide s'il est inaccessible)."""
    try:
        return sorted(d for d in Path(chemin).iterdir() if d.is_dir())
    except OSError:
        return []


def tailles_datasets(racine, exclus=()):
    """
    Renvoie la taille de chaque dataset, le plus gros en premier.

    Les patches sont rangés dans le sous-dossier "hsi_data_patching", le reste
    correspond aux données d'origine.
    """
    exclus = [os.path.abspath(e) for e in exclus]
    lignes = []
    for dossier in lister_sous_dossiers(racine):
        if os.path.abspath(dossier) in exclus:
            continue
        total = taille_dossier(dossier, exclus)
        patches = taille_dossier(dossier / NOM_DOSSIER_PATCHING)
        lignes.append(
            {"nom": dossier.name, "origine": total - patches, "patches": patches, "total": total}
        )
    return sorted(lignes, key=lambda ligne: ligne["total"], reverse=True)


def lire_run_id(fichier_mlmodel):
    """Lit la ligne "run_id: ..." d'un fichier MLmodel de MLflow (None si absente)."""
    try:
        with open(fichier_mlmodel, encoding="utf-8") as fichier:
            for ligne in fichier:
                if ligne.startswith("run_id:"):
                    return ligne.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def tailles_mlflow(dossier_artefacts):
    """
    Renvoie la taille des fichiers MLflow de chaque run : {run_id: octets}.

    MLflow range les fichiers d'un run à deux endroits :
      - <expérience>/<run_id>/ : les artefacts du run
      - <expérience>/models/<identifiant du modèle>/ : le modèle enregistré
    """
    tailles = {}
    for experience in lister_sous_dossiers(dossier_artefacts):
        for dossier in lister_sous_dossiers(experience):
            if dossier.name != "models":
                tailles[dossier.name] = tailles.get(dossier.name, 0) + taille_dossier(dossier)
                continue
            for modele in lister_sous_dossiers(dossier):
                run_id = lire_run_id(modele / "artifacts" / "MLmodel")
                if run_id:
                    tailles[run_id] = tailles.get(run_id, 0) + taille_dossier(modele)
    return tailles


def tailles_modeles(jobs, dossier_artefacts):
    """
    Renvoie la taille de chaque entraînement, le plus gros en premier : son
    dossier (checkpoints, journal) et ses fichiers dans MLflow.
    """
    mlflow = tailles_mlflow(dossier_artefacts)
    lignes = []
    for job in lister_jobs(jobs, TYPE_ENTRAINEMENT, limite=LIMITE_ENTRAINEMENTS):
        if not job.get("dossier"):
            continue
        dossier = Path(job["dossier"])
        run_id = (lire_json(dossier / "status.json") or {}).get("run_id")
        total = taille_dossier(dossier) + mlflow.get(run_id, 0)
        if total == 0:
            continue
        parametres = job.get("parametres", {})
        lignes.append({
            "date": formater_date(job.get("demarre_le") or job.get("cree_le")),
            "modele": parametres.get("config", {}).get("modele", "modèle"),
            "dataset": Path(parametres.get("dataset", "")).name or "inconnu",
            "utilisateur": job.get("utilisateur") or "inconnu",
            "total": total,
        })
    return sorted(lignes, key=lambda ligne: ligne["total"], reverse=True)


def lire_disque(chemin=DATASETS_PATH):
    """Renvoie la capacité, l'espace utilisé et l'espace libre du disque (ou None)."""
    try:
        disque = shutil.disk_usage(chemin)
    except OSError:
        return None
    return {"total": disque.total, "utilise": disque.used, "libre": disque.free}


def meme_disque(chemin_a, chemin_b):
    """Indique si deux dossiers sont sur le même disque."""
    try:
        return os.stat(chemin_a).st_dev == os.stat(chemin_b).st_dev
    except OSError:
        return False


def analyser_espace(jobs):
    """
    Parcourt les dossiers et renvoie le détail de l'espace occupé.

    Cela peut être long s'il y a beaucoup de fichiers.
    """
    # Les dossiers de l'application peuvent être rangés avec les datasets :
    # on les exclut pour ne pas les compter deux fois
    datasets = tailles_datasets(DATASETS_PATH, [DOSSIER_ENTRAINEMENTS, DOSSIER_SUIVI])
    modeles = tailles_modeles(jobs, MLFLOW_DOSSIER_ARTEFACTS)
    entrainements = taille_dossier(DOSSIER_ENTRAINEMENTS)

    # Ce qui est utilisé sur le disque des datasets sans appartenir à l'application
    autres = None
    disque = lire_disque()
    if disque:
        connu = sum(d["total"] for d in datasets)
        for dossier in [DOSSIER_ENTRAINEMENTS, DOSSIER_SUIVI]:
            if meme_disque(dossier, DATASETS_PATH):
                connu += taille_dossier(dossier)
        autres = max(disque["utilise"] - connu, 0)

    return {
        "datasets": datasets,
        "modeles": modeles,
        # Base MLflow, seuils et tests, cubes analysés...
        "reste_entrainements": max(entrainements - sum(m["total"] for m in modeles), 0),
        "autres": autres,
    }