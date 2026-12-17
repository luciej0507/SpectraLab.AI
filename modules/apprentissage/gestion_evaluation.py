"""
modules/apprentissage/gestion_evaluation.py

Demande, suivi et arrêt de l'évaluation d'un modèle entraîné, sans interface
Streamlit. L'évaluation se fait en deux étapes, lancées séparément :

  "seuil" : calcul du seuil optimisé sur le CSV val ;
  "test"  : métriques (accuracy, F1, AUC...) sur le CSV test, avec ce seuil.

L'application ne calcule rien : elle demande le calcul à l'API d'inférence
(demander_calcul), qui lance le script evaluation/evaluer_mlflow.py sur le
processeur et note l'état du job dans la collection MongoDB "jobs". Ce module
lit cet état (lire_evaluation).

Deux sources d'information, réunies par lire_evaluation :
  - MongoDB : l'état du job (en attente, en cours, terminé, erreur...) ;
  - les fichiers du job, écrits par l'API et par le script :

    entrainements/evaluations/<date>_<étape>/config.json : demande envoyée au script
    entrainements/evaluations/<date>_<étape>/status.json : état écrit par le script
    entrainements/evaluations/<date>_<étape>/eval.log    : sortie du script

Ces fichiers doivent être sur un dossier que l'application et l'API voient
tous les deux (le dossier "entrainements", déjà partagé).

Ce module n'importe jamais Streamlit.
"""

from pathlib import Path

from modules import api_client
from modules.accueil_user import formater_date
from modules.apprentissage.etape_parametrage import FRACTIONS
from modules.apprentissage.gestion_entrainement import construire_run, lire_json
from modules.config import DOSSIER_ENTRAINEMENTS, RACINE_PROJET
from modules.jobs import (
    ANNULE,
    EN_ATTENTE,
    ERREUR,
    ETATS_NON_FINIS,
    INTERROMPU,
    TERMINE,
    TYPE_ENTRAINEMENT,
    TYPE_EVALUATION,
    dernier_job,
    get_jobs_collection,
    lister_jobs,
)

# Script lancé par l'API (voir api/calculs.py)
SCRIPT_EVALUATION = (
    RACINE_PROJET / "modules" / "apprentissage" / "evaluation" / "evaluer_mlflow.py"
)

# Dossier des évaluations (le dossier "entrainements" est défini dans modules/config.py)
DOSSIER_EVALUATIONS = DOSSIER_ENTRAINEMENTS / "evaluations"

# Nom du journal écrit dans le dossier de chaque évaluation
NOM_JOURNAL = "eval.log"

# Les deux étapes (mêmes valeurs que dans evaluation/evaluer_mlflow.py)
ETAPE_SEUIL = "seuil"
ETAPE_TEST = "test"
ETAPES = (ETAPE_SEUIL, ETAPE_TEST)

# Fraction du CSV test utilisée par défaut, en pourcentage
FRACTION_TEST_PAR_DEFAUT = 100

# États d'une évaluation pour lesquels le suivi se rafraîchit tout seul
ETATS_ACTIFS = ("en_attente", "demarrage", "en_cours")

# Marqueurs des lignes écrites par le script d'évaluation. Les autres lignes
# (avertissements des bibliothèques, traceback...) sont masquées dans la vue épurée.
MARQUEURS_JOURNAL = ("[INFO]", "[WARN]", "[ERREUR]")

# Nombre d'octets lus à la fin du journal (le début n'est jamais utile)
OCTETS_JOURNAL = 50000


# ---------------------------------------------------------------------------
# Demande de calcul
# ---------------------------------------------------------------------------

def cle_job(run_id: str, etape: str) -> str:
    """
    Renvoie la clé des jobs d'une étape pour un modèle, par exemple "a1b2c3/seuil".

    Elle sert à retrouver les jobs d'un modèle et à empêcher de lancer deux
    fois la même étape en même temps sur le même modèle.
    """
    return f"{run_id}/{etape}"


def demander_calcul(run_id, etape, utilisateur, fraction_test=FRACTION_TEST_PAR_DEFAUT):
    """
    Demande à l'API de lancer le seuil ou le test (sur le processeur).

    Lève ValueError si une valeur n'est pas valide, et api_client.ErreurApi si
    l'API refuse (calcul déjà en cours, modèle d'un autre utilisateur...) ou ne répond pas.
    """
    if not run_id:
        raise ValueError("Aucun modèle n'a été choisi.")
    if etape not in ETAPES:
        raise ValueError(f"Étape inconnue : {etape} (attendu : seuil ou test)")
    if fraction_test not in FRACTIONS:
        raise ValueError(f"Fraction du test non proposée : {fraction_test}")
    return api_client.lancer_evaluation(utilisateur, run_id, etape, fraction_test)


def demander_arret_calcul(run_id, etape, utilisateur):
    """Demande à l'API d'arrêter le calcul en cours (levée de api_client.ErreurApi en cas de refus)."""
    return api_client.arreter_evaluation(utilisateur, run_id, etape)


# ---------------------------------------------------------------------------
# Suivi
# ---------------------------------------------------------------------------

def construire_evaluation(job: dict) -> dict:
    """
    Prépare le dictionnaire décrit dans lire_evaluation à partir d'un job de la base.
    """
    etat = job["etat"]
    parametres = job["parametres"]
    dossier = Path(job["dossier"]) if job.get("dossier") else None

    # Fichier écrit par le script (absent tant que le job attend)
    statut = (lire_json(dossier / "status.json") if dossier else None) or {}

    # L'état du job complète ce que dit le script
    if etat == EN_ATTENTE:
        statut = {"state": "starting"}
    elif etat == ANNULE:
        # Aussi pour une évaluation annulée avant de démarrer (pas de status.json)
        statut = {**statut, "state": "stopped"}
    elif etat == TERMINE and not statut:
        statut = {"state": "done"}
    elif etat in (ERREUR, INTERROMPU) and not statut.get("message"):
        statut = {**statut, "message": job.get("message", "")}

    return {
        "job_id": job["_id"],
        "run_id": parametres["run_id"],
        "etape": parametres["etape"],
        "fraction_test": parametres.get("fraction_test"),
        "dossier": dossier,
        "vivant": etat in ETATS_NON_FINIS,
        "en_attente": etat == EN_ATTENTE,
        "arret_demande": bool(job.get("arret_demande")),
        "etat_job": etat,
        "statut": statut,
        "utilisateur": job.get("utilisateur"),
        "gpu": job.get("gpu"),
        "cree_le": job.get("cree_le"),
        "demarre_le": job.get("demarre_le"),
        "termine_le": job.get("termine_le"),
    }


def lire_evaluation(run_id: str, etape: str):
    """
    Renvoie le dernier job d'évaluation de cette étape pour ce modèle (en
    attente, en cours, terminé ou raté), ou None s'il n'y en a jamais eu.

    Dictionnaire renvoyé :
        job_id        : identifiant du job dans MongoDB
        run_id, etape : le modèle et l'étape demandés
        fraction_test : fraction du CSV test demandée
        dossier       : dossier de l'évaluation, ou None tant que l'API n'a
                        pas lancé le script
        vivant        : True si l'évaluation attend ou tourne
        en_attente    : True pour un job resté dans la file d'attente (ancien worker)
        arret_demande : True si l'utilisateur a demandé l'arrêt
        etat_job      : état du job dans MongoDB
        statut        : contenu de status.json, complété avec l'état du job.
                        Une fois terminée, la clé "resultat" contient les chiffres.
        utilisateur, gpu, cree_le, demarre_le, termine_le : infos du job
    """
    job = dernier_job(get_jobs_collection(), TYPE_EVALUATION, cle_job(run_id, etape))
    if job is None:
        return None
    return construire_evaluation(job)


def lire_derniere_reussite(run_id: str, etape: str):
    """
    Renvoie le dernier job d'évaluation RÉUSSI de cette étape pour ce modèle
    (même dictionnaire que lire_evaluation), ou None s'il n'y en a pas.

    Sert à garder le résultat affiché quand un nouveau calcul échoue ou est
    arrêté : le dernier bon résultat n'est pas perdu.
    """
    job = dernier_job(
        get_jobs_collection(), TYPE_EVALUATION, cle_job(run_id, etape), etats=(TERMINE,)
    )
    if job is None:
        return None
    return construire_evaluation(job)


def etat_de_l_evaluation(evaluation: dict) -> str:
    """
    Renvoie l'état d'une évaluation : en_attente, demarrage, en_cours, termine,
    arrete ou erreur.

    Si le processus a disparu sans écrire d'état final (plantage, arrêt
    depuis le terminal), l'évaluation est considérée en erreur, sauf si
    l'utilisateur avait demandé l'arrêt : dans ce cas elle est considérée arrêtée.
    """
    if evaluation["en_attente"]:
        return "en_attente"

    etat = evaluation["statut"].get("state")
    if etat == "done":
        return "termine"
    if etat == "stopped":
        return "arrete"
    if etat == "error" or not evaluation["vivant"]:
        # Un arrêt demandé par l'utilisateur fait planter le script, mais
        # ce n'est pas une vraie erreur
        if evaluation["arret_demande"]:
            return "arrete"
        return "erreur"
    return "en_cours" if etat == "running" else "demarrage"


def lire_journal(dossier, nb_lignes: int = 20, brut: bool = False, nom_journal: str = NOM_JOURNAL) -> str:
    """
    Renvoie les dernières lignes du journal de l'évaluation.

    Par défaut, seules les lignes écrites par le script sont gardées (étapes,
    seuil, métriques, erreurs). Avec brut=True, on garde tout (avertissements
    des bibliothèques, traceback...), pour le dépannage.

    nom_journal : nom du fichier de journal (celui de l'évaluation par défaut)

    Renvoie un texte vide si le dossier est None (job pas encore démarré)
    ou si le journal n'existe pas.
    """
    if dossier is None:
        return ""
    try:
        with open(Path(dossier) / nom_journal, "rb") as fichier:
            fichier.seek(0, 2)    # à la fin du fichier
            fichier.seek(max(0, fichier.tell() - OCTETS_JOURNAL))
            texte = fichier.read().decode("utf-8", errors="replace")
    except OSError:
        return ""

    lignes = texte.splitlines()
    if not brut:
        lignes = [ligne for ligne in lignes if any(marqueur in ligne for marqueur in MARQUEURS_JOURNAL)]
    return "\n".join(lignes[-nb_lignes:])


def lignes_resultat(etape: str, resultat: dict) -> list:
    """
    Renvoie les chiffres d'un résultat sous forme de liste (nom, valeur), prête
    à être affichée. Les valeurs sont déjà mises en forme (texte).

    etape    : "seuil" ou "test"
    resultat : le dictionnaire "resultat" de status.json
    """
    if not resultat:
        return []

    lignes = [("Seuil", f"{resultat['seuil']:.4f}")]
    if etape == ETAPE_SEUIL:
        lignes += [
            ("F1", f"{resultat['f1']:.4f}"),
            ("Précision", f"{resultat['precision']:.4f}"),
            ("Rappel", f"{resultat['rappel']:.4f}"),
            ("AUC (val)", f"{resultat['auc']:.4f}"),
        ]
    else:
        lignes += [
            ("Accuracy", f"{resultat['accuracy']:.4f}"),
            ("F1", f"{resultat['f1']:.4f}"),
            ("Précision", f"{resultat['precision']:.4f}"),
            ("Rappel", f"{resultat['rappel']:.4f}"),
            ("AUC (test)", f"{resultat['auc']:.4f}"),
        ]
    lignes.append(("Patches évalués", str(resultat["nb_patches"])))
    return lignes


# ---------------------------------------------------------------------------
# Modèles à évaluer
# ---------------------------------------------------------------------------

def lister_modeles(utilisateur, limite: int = 50) -> list:
    """
    Renvoie les modèles que l'utilisateur peut évaluer, du plus récent au plus
    ancien : ses entraînements terminés ou arrêtés qui ont un run MLflow.

    Un entraînement arrêté n'est proposé que s'il a fini au moins une époque :
    avant cela, aucun modèle n'est encore enregistré dans MLflow.

    Sans nom d'utilisateur, on ne renvoie rien (jamais les modèles des autres,
    comme sur la page d'accueil).

    Chaque modèle est un dictionnaire :
        run_id         : identifiant du run MLflow
        job_id         : identifiant du job d'entraînement
        experiment_id  : identifiant de l'expérience MLflow (pour le lien vers le run)
        date           : date de démarrage de l'entraînement
        utilisateur    : utilisateur qui l'a lancé
        modele         : nom du modèle (par exemple "Fastflow")
        dataset        : nom du dataset
        dataset_chemin : chemin complet du dataset (sert à appeler l'API)
        format_patches : format des patches
        fraction_csv   : fraction du CSV utilisée pour l'entraînement (ou None)
        termine        : True si l'entraînement est allé au bout, False s'il a été arrêté
    """
    if not utilisateur:
        return []

    entrainements = lister_jobs(
        get_jobs_collection(), TYPE_ENTRAINEMENT,
        etats=(TERMINE, ANNULE), limite=limite, utilisateur=utilisateur,
    )

    modeles = []
    for job in entrainements:
        run = construire_run(job)
        statut = run["statut"]
        run_id = statut.get("run_id")

        # Pas de run MLflow (annulé avant de démarrer) : rien à évaluer
        if not run_id:
            continue
        # Arrêté avant la fin de la première époque : pas encore de modèle
        if job["etat"] == ANNULE and statut.get("epoch", 0) < 1:
            continue

        config = run["config"]
        dataset = config.get("dataset") or job["parametres"].get("dataset", "")
        modeles.append({
            "run_id": run_id,
            "job_id": job["_id"],
            "experiment_id": statut.get("experiment_id"),
            "date": job.get("demarre_le") or job.get("cree_le"),
            "utilisateur": job.get("utilisateur") or "inconnu",
            "modele": config.get("modele", "-"),
            "dataset": Path(dataset).name or "-",
            "dataset_chemin": str(dataset),
            "format_patches": config.get("format_patches", "-"),
            "fraction_csv": config.get("fraction_csv"),
            "termine": job["etat"] == TERMINE,
        })
    return modeles


def libelle_modele(modele: dict) -> str:
    """
    Renvoie le texte d'un modèle dans la liste de choix, par exemple
    "02/12/2026 10:32 | Fastflow | avoine | w1_h100_sl1_sc80 | 40 %".
    """
    morceaux = [
        formater_date(modele["date"]),
        modele["modele"],
        modele["dataset"],
        modele["format_patches"],
    ]
    if modele["fraction_csv"] is not None:
        morceaux.append(f"{modele['fraction_csv']} %")

    texte = " | ".join(morceaux)
    if not modele["termine"]:
        texte += " (arrêté)"
    return texte