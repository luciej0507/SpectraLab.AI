"""
scripts/chaine_modele.py

Les étapes de la chaîne de livraison continue du modèle (voir docs/cd_modele.md).

Le script réutilise le code du projet, sans le modifier :
  - patching    : modules/apprentissage/patching/data_utils.py
  - entraînement : modules/apprentissage/entrainement/fastflow_mlflow.py
  - seuil et test : modules/apprentissage/evaluation/evaluer_mlflow.py
  - validation  : modules/apprentissage/evaluation/validation.py

Chaque étape se lance séparément, dans cet ordre, avec le même dossier de
travail (depuis la racine du projet) :

    python scripts/chaine_modele.py donnees --dossier travail
    python scripts/chaine_modele.py patching --dossier travail
    python scripts/chaine_modele.py entrainement --dossier travail
    python scripts/chaine_modele.py evaluation --dossier travail
    python scripts/chaine_modele.py validation --dossier travail
    python scripts/chaine_modele.py paquet --dossier travail

MLflow est temporaire : sa base est un fichier dans le dossier de travail.
Le MLflow du serveur n'est jamais touché.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Racine du projet (le dossier au-dessus de scripts/)
RACINE = Path(__file__).resolve().parent.parent

# Format des patches : 1 ligne sur 32 colonnes, comme le format w1 du projet
FORMAT = "w1_h32_sl1_sc32"

# Hyperparamètres du mini modèle. Ce sont les mêmes noms que dans
# l'application. pre_trained=False : aucun poids à télécharger.
HYPERPARAMETRES = {
    "backbone": "resnet18",
    "pre_trained": False,
    "flow_steps": 4,
    "hidden_ratio": 1.0,
    "conv3x3_only": False,
}
PARAMETRES_GENERAUX = {
    "batch_size": 16,
    "num_workers": 0,
    "epochs": 3,
    "validation": False,
}

# Alias donné dans le registre MLflow au modèle accepté
ALIAS = "production"


def preparer_environnement(travail: Path):
    """
    Règle les variables d'environnement pour que le code du projet utilise le
    dossier de travail (MLflow temporaire et mini dataset).

    À appeler AVANT d'importer "modules", qui lit ces variables à l'import.
    """
    os.environ["MLFLOW_URL_INTERNE"] = f"sqlite:///{travail / 'mlflow.db'}"
    os.environ["MLFLOW_TRACKING_URI"] = os.environ["MLFLOW_URL_INTERNE"]
    os.environ["DATASETS_PATH"] = str(travail)
    os.environ["DOSSIER_DONNEES_APP"] = str(travail)
    os.environ["EVALUATION_NB_WORKERS"] = "0"
    # Pour que les scripts lancés à part trouvent "import modules..."
    os.environ["PYTHONPATH"] = str(RACINE)
    sys.path.insert(0, str(RACINE))


def lancer_script(chemin_script: str, dossier: Path, travail: Path):
    """
    Lance un script du projet avec "--dossier", comme le font le worker et l'API.

    Le script est lancé depuis le dossier de travail : MLflow y range ses
    fichiers. Si le script échoue, une erreur arrête la chaîne.
    """
    commande = [sys.executable, str(RACINE / chemin_script), "--dossier", str(dossier)]
    subprocess.run(commande, cwd=travail, check=True)


def client_mlflow():
    """Renvoie un client pour le MLflow temporaire."""
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=os.environ["MLFLOW_URL_INTERNE"])


def lire_run_id(travail: Path) -> str:
    """Renvoie l'identifiant du run MLflow créé par l'entraînement."""
    statut = json.loads((travail / "run" / "status.json").read_text())
    if statut["state"] != "done":
        raise RuntimeError(f"L'entraînement n'est pas terminé : {statut}")
    return statut["run_id"]


# ---------------------------------------------------------------------------
# Les étapes
# ---------------------------------------------------------------------------


def etape_donnees(travail: Path, arguments):
    """Crée le mini dataset puis vérifie qu'il est conforme (test des données)."""
    from creer_mini_dataset import creer_mini_dataset

    from modules.datasets.stats import calculer_stats

    dataset = travail / "MiniDataset"
    creer_mini_dataset(dataset)

    # La même vérification que celle de l'application
    stats = calculer_stats(str(dataset))
    print(f"État du dataset : {stats['etat']}, cubes : {stats['cubes_par_split']}")
    if stats["etat"] != "Complet":
        raise ValueError(f"Dataset non conforme : {stats['taches']}")


def etape_patching(travail: Path, arguments):
    """Découpe les cubes en patches avec le code de patching du projet."""
    from modules.apprentissage.patching import data_utils

    formats = data_utils.choisir_formats({}, [FORMAT], largeur_complete=False)
    data_utils.patcher_dataset(str(travail / "MiniDataset"), ["train", "val", "test"], formats)


def etape_entrainement(travail: Path, arguments):
    """Entraîne le mini modèle avec le script d'entraînement du projet."""
    from modules.apprentissage.gestion_entrainement import chemin_csv

    dataset = travail / "MiniDataset"
    dossier_run = travail / "run"
    dossier_run.mkdir(exist_ok=True)

    # Le même fichier config.json que celui écrit par l'application
    config = {
        "modele": "FastFlow",
        "type_apprentissage": "non_supervise",
        "labels_retenus": [0],          # non supervisé : patches normaux seulement
        "split": "train",
        "format_patches": FORMAT,
        "fraction_csv": 100,
        "dataset": str(dataset),
        "racine_patches": str(dataset / "hsi_data_patching"),
        "csv": {"train": str(chemin_csv(dataset, "train", FORMAT, 100))},
        "hyperparametres": HYPERPARAMETRES,
        "parametres_generaux": PARAMETRES_GENERAUX,
        "mlflow_uri": os.environ["MLFLOW_URL_INTERNE"],
        "utilisateur": "chaine_cd",
    }
    (dossier_run / "config.json").write_text(json.dumps(config, indent=2))

    lancer_script("modules/apprentissage/entrainement/fastflow_mlflow.py", dossier_run, travail)


def etape_evaluation(travail: Path, arguments):
    """Calcule le seuil (CSV val) puis les métriques (CSV test) du mini modèle."""
    run_id = lire_run_id(travail)

    for etape in ("seuil", "test"):
        dossier = travail / f"evaluation_{etape}"
        dossier.mkdir(exist_ok=True)
        config = {"run_id": run_id, "etape": etape, "fraction_test": 100}
        (dossier / "config.json").write_text(json.dumps(config))

        lancer_script("modules/apprentissage/evaluation/evaluer_mlflow.py", dossier, travail)


def etape_validation(travail: Path, arguments):
    """
    Applique la règle d'acceptation sur l'AUC du test. Si le modèle est
    accepté, il reçoit l'alias "production". Sinon la chaîne s'arrête.
    """
    from modules.apprentissage.evaluation.validation import AUC_MINIMALE, valider_modele
    from modules.config import MLFLOW_NOM_MODELE_REGISTRY

    run_id = lire_run_id(travail)
    client = client_mlflow()
    auc = client.get_run(run_id).data.metrics["test_auc"]

    auc_minimale = AUC_MINIMALE if arguments.auc_minimale is None else arguments.auc_minimale
    print(f"AUC sur le test : {auc:.4f} (minimum attendu : {auc_minimale:.2f})")
    valider_modele(auc, auc_minimale)   # lève ValueError si le modèle est refusé

    # La version du registre créée par cet entraînement
    version = client.search_model_versions(f"run_id='{run_id}'")[0].version
    client.set_registered_model_alias(MLFLOW_NOM_MODELE_REGISTRY, ALIAS, version)
    print(f"Modèle accepté : version {version}, alias « {ALIAS} »")


def etape_paquet(travail: Path, arguments):
    """
    Prépare le paquet à livrer : le modèle qui a l'alias "production" et une
    fiche qui le décrit, réunis dans modele.zip.
    """
    import mlflow

    from modules.config import MLFLOW_NOM_MODELE_REGISTRY

    client = client_mlflow()
    # Échoue si aucun modèle n'a l'alias : un modèle refusé n'est jamais emballé
    version = client.get_model_version_by_alias(MLFLOW_NOM_MODELE_REGISTRY, ALIAS)
    run = client.get_run(version.run_id)

    paquet = travail / "paquet"
    shutil.rmtree(paquet, ignore_errors=True)
    paquet.mkdir()

    mlflow.set_tracking_uri(os.environ["MLFLOW_URL_INTERNE"])
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{MLFLOW_NOM_MODELE_REGISTRY}@{ALIAS}",
        dst_path=str(paquet / "modele"),
    )

    fiche = {
        "avertissement": "Modèle de démonstration entraîné sur des données artificielles.",
        "nom": MLFLOW_NOM_MODELE_REGISTRY,
        "alias": ALIAS,
        "date": datetime.now().isoformat(timespec="seconds"),
        # GITHUB_SHA est donné par GitHub Actions : le commit qui a produit le modèle
        "commit": os.getenv("GITHUB_SHA", "inconnu (lancé en local)"),
        "auc_test": run.data.metrics["test_auc"],
        "f1_test": run.data.metrics["test_f1"],
        "seuil": run.data.metrics["seuil_optimal"],
        "format_patches": FORMAT,
        "hyperparametres": HYPERPARAMETRES,
        "parametres_generaux": PARAMETRES_GENERAUX,
    }
    texte = json.dumps(fiche, indent=2, ensure_ascii=False)
    (paquet / "fiche_modele.json").write_text(texte, encoding="utf-8")

    shutil.make_archive(str(travail / "modele"), "zip", paquet)
    print(f"Paquet prêt : {travail / 'modele.zip'}")
    print(texte)


ETAPES = {
    "donnees": etape_donnees,
    "patching": etape_patching,
    "entrainement": etape_entrainement,
    "evaluation": etape_evaluation,
    "validation": etape_validation,
    "paquet": etape_paquet,
}


def main():
    """Point d'entrée : lit les arguments et lance l'étape demandée."""
    parseur = argparse.ArgumentParser(description="Chaîne de livraison du modèle")
    parseur.add_argument("etape", choices=list(ETAPES), help="Étape à lancer")
    parseur.add_argument("--dossier", required=True, help="Dossier de travail de la chaîne")
    parseur.add_argument(
        "--auc-minimale", type=float,
        help="AUC minimale pour accepter le modèle (par défaut : celle de validation.py)",
    )
    arguments = parseur.parse_args()

    travail = Path(arguments.dossier).resolve()
    travail.mkdir(parents=True, exist_ok=True)
    preparer_environnement(travail)

    ETAPES[arguments.etape](travail, arguments)


if __name__ == "__main__":
    main()
