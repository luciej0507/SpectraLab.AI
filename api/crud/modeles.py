"""
api/crud/modeles.py

Les opérations sur les modèles. Les routes (dossier routers/) appellent
ces fonctions : elles ne parlent jamais à MLflow directement.
"""

from pathlib import Path

from api import calculs
from modules.apprentissage.etape_dataset import lister_datasets_complets
from modules.apprentissage.evaluation import mlflow_run
from modules.apprentissage.evaluation.scores import verifier_dataset as dataset_autorise
from modules.datasets.chemins import DATASETS_PATH
from modules.datasets.exploration_dataset import chemin_relatif
from modules.db_mongo import get_users_collection

# Splits où l'on cherche des cubes, et leur rôle dans l'entraînement du modèle
SPLITS_CUBE = ("train", "val", "test")
ROLES_SPLIT = {"train": "entrainement", "val": "validation", "test": "test"}


def verifier_proprietaire(run_id: str, utilisateur: str):
    """
    Vérifie que le modèle appartient à cet utilisateur.

    Le nom du propriétaire est le tag "utilisateur" du run MLflow, écrit
    pendant l'entraînement.
    Lève FileNotFoundError si le run n'existe pas, et PermissionError si le
    modèle appartient à quelqu'un d'autre.
    """
    run = mlflow_run.lire_run(run_id)
    proprietaire = run.data.tags.get("utilisateur")
    if proprietaire != utilisateur:
        raise PermissionError("Ce modèle appartient à un autre utilisateur.")


def lire_evaluation(run_id: str) -> dict:
    """Renvoie le seuil et les métriques du test enregistrés dans MLflow."""
    return mlflow_run.lire_evaluation_stockee(run_id)


def chemins_datasets_autorises(utilisateur: str) -> dict:
    """
    Renvoie les datasets que l'utilisateur peut utiliser : {nom affiché: chemin complet}.

    Ce sont ceux de la page Apprentissage : autorisés pour lui par l'administrateur
    et dont l'état est Complet. Le nom affiché est le chemin sans la racine des
    datasets. L'utilisateur ne donne jamais de chemin : il donne ce nom, retrouvé dans ce dictionnaire.
    """
    chemins = lister_datasets_complets(get_users_collection(), utilisateur)
    return {chemin_relatif(DATASETS_PATH, chemin): chemin for chemin in chemins}


def lister_cubes_autorises(run_id: str, utilisateur: str) -> list:
    """
    Renvoie les cubes de tous les datasets autorisés pour l'utilisateur.

    Une liste d'éléments {"dataset", "modele", "cubes"} : "modele" vaut True pour le
    dataset d'entraînement du modèle, et chaque cube est {"split", "nom_cube", "role"}.
    Le role ("entrainement", "validation" ou "test") n'est donné que pour les cubes
    du dataset du modèle : un cube d'entraînement donne des résultats trop optimistes.
    """
    # Import ici : ce fichier charge torch, absent de la CI
    from modules.apprentissage.patching.data_utils import lister_cubes

    # Dataset du modèle (None si le run n'en a pas, ou s'il est hors de la racine des datasets)
    dataset_modele = None
    parametres = mlflow_run.lire_run(run_id).data.params
    if "dataset" in parametres:
        try:
            dataset_modele = dataset_autorise(parametres["dataset"])
        except ValueError:
            dataset_modele = None

    resultat = []
    for nom, chemin in chemins_datasets_autorises(utilisateur).items():
        est_celui_du_modele = dataset_modele is not None and Path(chemin).resolve() == dataset_modele
        cubes = []
        for split in SPLITS_CUBE:
            for nom_cube in lister_cubes(chemin, split):
                role = ROLES_SPLIT[split] if est_celui_du_modele else None
                cubes.append({"split": split, "nom_cube": nom_cube, "role": role})
        resultat.append({"dataset": nom, "modele": est_celui_du_modele, "cubes": cubes})
    return resultat


def verifier_cube(utilisateur: str, dataset: str, split: str, nom_cube: str) -> str:
    """
    Vérifie que l'utilisateur a le droit d'analyser ce cube, et renvoie le chemin
    complet de son dataset.

    Seuls les datasets autorisés et les cubes listés dans ce dataset sont acceptés :
    les noms donnés par l'utilisateur ne servent jamais à construire un chemin sans cette vérification.
    Lève PermissionError si le dataset n'est pas autorisé pour lui, et
    FileNotFoundError si le cube n'existe pas.
    """
    # Import ici : ce fichier charge torch, absent de la CI
    from modules.apprentissage.patching.data_utils import lister_cubes

    chemins = chemins_datasets_autorises(utilisateur)
    if dataset not in chemins:
        raise PermissionError("Ce dataset n'est pas autorisé pour cet utilisateur.")
    if nom_cube not in lister_cubes(chemins[dataset], split):
        raise FileNotFoundError(f"Cube introuvable : {nom_cube} (dataset {dataset}, split {split})")
    return chemins[dataset]


def lancer_inference_cube(run_id: str, dataset: str, split: str, nom_cube: str, utilisateur: str):
    """
    Lance l'inférence du modèle sur un cube en arrière-plan. Renvoie l'identifiant du job.

    Lève ValueError si la demande n'est pas valide (par exemple un modèle sans
    seuil), PermissionError si le dataset n'est pas autorisé, FileNotFoundError
    si le cube n'existe pas, et calculs.CalculEnCours si un autre calcul tourne.
    """
    # Le seuil décide si un patch est anormal : on le vérifie tout de suite
    if mlflow_run.lire_seuil_stocke(run_id) is None:
        raise ValueError("Le seuil de ce modèle n'est pas encore calculé : lancez d'abord le seuil.")
    chemin = verifier_cube(utilisateur, dataset, split, nom_cube)
    return calculs.lancer_inference_cube(run_id, chemin, split, nom_cube, utilisateur)


def arreter_inference_cube(run_id: str) -> bool:
    """Demande l'arrêt de l'inférence en cours. Renvoie False s'il n'y en a pas."""
    return calculs.arreter_inference_cube(run_id)


def lire_carte_cube(run_id: str) -> bytes:
    """Renvoie l'image PNG de la carte du dernier cube analysé avec ce modèle."""
    return calculs.lire_carte_cube(run_id)


def verifier_dataset_du_modele(run_id: str, utilisateur: str):
    """
    Vérifie que l'utilisateur a toujours le droit d'utiliser le dataset du modèle.

    Le seuil et le test lisent le dataset d'entraînement, noté dans les paramètres
    du run MLflow. L'administrateur a pu retirer l'accès depuis l'entraînement.
    Lève PermissionError si le dataset n'est plus autorisé, n'est plus complet,
    ou si on ne le retrouve pas.
    """
    message = "Vous n'avez plus accès au dataset de ce modèle, ou il n'est plus complet."

    parametres = mlflow_run.lire_run(run_id).data.params
    if "dataset" not in parametres:
        raise PermissionError(message)
    try:
        dataset_modele = dataset_autorise(parametres["dataset"])
    except ValueError:
        # Le dataset est en dehors du dossier des datasets
        raise PermissionError(message)

    for chemin in chemins_datasets_autorises(utilisateur).values():
        if Path(chemin).resolve() == dataset_modele:
            return
    raise PermissionError(message)


def lancer_evaluation(run_id: str, etape: str, fraction_test: int, utilisateur: str):
    """
    Lance le calcul du seuil ou du test en arrière-plan. Renvoie l'identifiant du job.

    Lève ValueError si la demande n'est pas valide (par exemple le test sans
    seuil), PermissionError si le dataset du modèle n'est plus autorisé, et
    calculs.CalculEnCours si un autre calcul tourne.
    """
    # Le droit sur le dataset est vérifié à chaque lancement
    verifier_dataset_du_modele(run_id, utilisateur)
    # Le test a besoin du seuil : on le vérifie tout de suite
    if etape == "test" and mlflow_run.lire_seuil_stocke(run_id) is None:
        raise ValueError("Le seuil de ce modèle n'est pas encore calculé : lancez d'abord le seuil.")
    return calculs.lancer_calcul(run_id, etape, fraction_test, utilisateur)


def arreter_evaluation(run_id: str, etape: str) -> bool:
    """Demande l'arrêt du calcul en cours. Renvoie False s'il n'y en a pas."""
    return calculs.arreter_calcul(run_id, etape)


def lire_figure(run_id: str, etape: str) -> bytes:
    """Renvoie l'image PNG de la figure d'une étape ("seuil" ou "test")."""
    return mlflow_run.lire_figure(run_id, etape)
