"""
worker.py

Le "worker" exécute les traitements lourds (patching et entraînement) à la
place de l'application Streamlit. (Le seuil, le test et l'analyse d'un cube sont
faits par l'API, sur le processeur : voir api/calculs.py.)

Comment ça marche :
  1. L'application dépose une demande (un "job") dans la collection MongoDB
     "jobs" (voir modules/jobs.py).
  2. Le worker regarde la file d'attente en boucle. Dès qu'un job peut
     démarrer, il le réserve et le confie à un fil d'exécution (thread), qui
     lance le bon script dans un processus à part.
  3. Pendant que le script tourne, le thread surveille deux choses : la fin
     du script, et une éventuelle demande d'arrêt de l'utilisateur.
  4. À la fin, le worker note l'état final du job dans MongoDB.

Les scripts eux-mêmes (data_utils.py et fastflow_mlflow.py) écrivent leur
avancement dans des fichiers JSON, que l'application lit.

Lancement (depuis la racine du projet, avec le même environnement Python
que celui de l'application, plus les bibliothèques d'apprentissage) :

    python worker.py

Pour l'arrêter proprement : Ctrl+C.

Plusieurs jobs peuvent tourner en même temps :
  - un seul entraînement par GPU ;
  - au maximum WORKER_MAX_ENTRAINEMENTS entraînements (fichier .env) ;
  - un seul patching à la fois.
Les jobs sont pris dans l'ordre d'arrivée. Un job qui attend un GPU occupé
laisse passer les suivants qui peuvent démarrer.
"""

import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from pymongo.errors import PyMongoError

from modules.apprentissage.etape_patching import (
    CONFIG_FORMATS,
    DOSSIER_SUIVI,
    PYTHON_PATCHING,
    SCRIPT_PATCHING,
    chemin_journal,
    chemin_suivi,
    ecrire_suivi_local,
    lire_suivi,
)
from modules.apprentissage.gestion_entrainement import (
    DOSSIER_PATCHING,
    DOSSIER_RUNS,
    MLFLOW_URI,
    RACINE_PROJET,
    SCRIPT_ENTRAINEMENT,
    chemin_csv,
    demarrer_mlflow,
    ecrire_json,
    lire_json,
)
from modules.etat_gpus import (
    NOM_COLLECTION_ETAT_WORKER,
    interroger_gpus,
    publier_etat_gpus,
)
from modules.jobs import (
    ANNULE,
    ERREUR,
    INTERROMPU,
    TERMINE,
    TYPE_ENTRAINEMENT,
    TYPE_PATCHING,
    arret_est_demande,
    get_jobs_collection,
    marquer_interrompus,
    mettre_a_jour,
    reserver_prochain_job,
    terminer_job,
)

# Secondes entre deux regards sur la file d'attente quand elle est vide
INTERVALLE_FILE = 2

# Secondes entre deux vérifications d'un job qui tourne
INTERVALLE_SURVEILLANCE = 2

# Secondes laissées à un script pour s'arrêter poliment avant de le forcer
DELAI_ARRET_POLI = 8

# Secondes minimum entre deux relevés de l'état des GPU
INTERVALLE_GPUS = 5

# Nombre maximum d'entraînements en même temps (au moins 1).
# Modifiable avec WORKER_MAX_ENTRAINEMENTS dans le .env.
MAX_ENTRAINEMENTS = max(1, int(os.getenv("WORKER_MAX_ENTRAINEMENTS", "2")))

# Nombre d'essais pour noter l'état final d'un job si MongoDB ne répond pas
NB_ESSAIS_FIN = 5

# Signal partagé entre les threads : il est activé quand le worker s'arrête
arret_worker = threading.Event()

# Évite que deux threads démarrent le serveur MLflow en même temps
verrou_mlflow = threading.Lock()

# Moment (horloge interne) du dernier relevé des GPU. Au départ, "jamais".
_derniere_publication = float("-inf")


# ---------------------------------------------------------------------------
# État des GPU
# ---------------------------------------------------------------------------

def publier_gpus_si_necessaire(collection_jobs, forcer: bool = False):
    """
    Relève l'état des GPU avec nvidia-smi et le publie dans MongoDB.

    Cette fonction est appelée à chaque tour de la boucle principale du
    worker. Elle ne fait rien si le dernier
    relevé date de moins de INTERVALLE_GPUS secondes, sauf si forcer vaut True.

    L'application lit cet état pour afficher les GPU (elle n'a pas de GPU
    elle-même). Un problème de MongoDB est ignoré : c'est une information
    secondaire, qui ne doit jamais interrompre un job.
    """
    global _derniere_publication

    if not forcer and time.monotonic() - _derniere_publication < INTERVALLE_GPUS:
        return
    _derniere_publication = time.monotonic()

    try:
        # La collection d'état est dans la même base que celle des jobs
        collection_etat = collection_jobs.database[NOM_COLLECTION_ETAT_WORKER]
        publier_etat_gpus(collection_etat, interroger_gpus())
    except PyMongoError as erreur:
        print(f"[worker] État des GPU non publié : {erreur}", flush=True)


# ---------------------------------------------------------------------------
# Lancement d'un processus
# ---------------------------------------------------------------------------

def lancer_processus(commande: list, fichier_journal, environnement=None):
    """
    Lance une commande dans un processus indépendant et renvoie ce processus.

    - Tout ce que la commande affiche (messages et erreurs) est écrit dans
      fichier_journal.
    - Le processus a sa propre "session" : on peut ainsi l'arrêter en bloc,
      avec les sous-processus qu'il crée (par exemple ceux qui chargent les
      données pendant l'entraînement), sans toucher au worker.
    """
    Path(fichier_journal).parent.mkdir(parents=True, exist_ok=True)
    with open(fichier_journal, "wb") as journal:
        return subprocess.Popen(
            commande,
            stdout=journal,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=environnement,
            start_new_session=True,
        )


def arreter_processus(processus):
    """
    Arrête un processus lancé par lancer_processus, avec tout son groupe.

    On demande poliment (SIGTERM). Si le processus n'a pas fini au bout de
    DELAI_ARRET_POLI secondes, on le force (SIGKILL).
    """
    try:
        # Le processus est le chef de son groupe : son numéro est celui du groupe
        os.killpg(processus.pid, signal.SIGTERM)
        debut = time.time()
        while processus.poll() is None:
            if time.time() - debut > DELAI_ARRET_POLI:
                os.killpg(processus.pid, signal.SIGKILL)
                break
            time.sleep(0.2)
        processus.wait()
    except ProcessLookupError:
        pass  # le processus était déjà terminé


# ---------------------------------------------------------------------------
# Préparation du patching
# ---------------------------------------------------------------------------

def lancer_patching_job(job: dict):
    """
    Lance le script de patching pour ce job.

    Paramètres attendus dans job["parametres"] :
        chemin_dataset : chemin du dataset à patcher
        splits         : liste des splits (par exemple ["Train", "Val"])
        noms_formats   : noms des formats choisis dans le catalogue
        full_width     : True pour des patches sur toute la largeur

    Renvoie (processus, infos), où infos est un dictionnaire à enregistrer
    dans le job.
    """
    parametres = job["parametres"]
    chemin_dataset = parametres["chemin_dataset"]

    DOSSIER_SUIVI.mkdir(parents=True, exist_ok=True)

    # Le suivi d'un ancien patching de ce dataset ne doit pas être pris pour
    # celui de ce job : l'interface lit ce fichier pendant que le job tourne
    chemin_suivi(chemin_dataset).unlink(missing_ok=True)

    commande = [
        PYTHON_PATCHING, str(SCRIPT_PATCHING),
        "--dataset", str(chemin_dataset),
        "--config", str(CONFIG_FORMATS),
        "--splits", *[s.lower() for s in parametres["splits"]],
        "--formats", *parametres["noms_formats"],
        "--suivi", str(chemin_suivi(chemin_dataset)),
    ]
    if parametres.get("full_width"):
        commande.append("--full-width")

    fichier_journal = chemin_journal(chemin_dataset)
    processus = lancer_processus(commande, fichier_journal)

    # Le script met plusieurs secondes à démarrer (imports). En attendant qu'il
    # écrive son propre suivi, on en écrit un premier, pour que l'interface
    # n'affiche pas l'avancement d'un ancien patching.
    ecrire_suivi_local(chemin_dataset, {
        "etat": "en cours",
        "format": "",
        "splits": list(parametres["splits"]),
        "cubes_total": 0,
        "cubes_faits": 0,
        "cube_courant": "",
        "message": "",
        "pid": processus.pid,
        "debut": datetime.now().isoformat(timespec="seconds"),
    })

    return processus, {"journal": str(fichier_journal)}


def noter_annulation_patching(job: dict):
    """Note "annule" dans le fichier de suivi du patching (lu par l'interface)."""
    chemin_dataset = job["parametres"]["chemin_dataset"]
    suivi = lire_suivi(chemin_dataset)
    if suivi is None:
        return
    suivi["etat"] = "annule"
    suivi["message"] = "Patching annulé par l'utilisateur."
    ecrire_suivi_local(chemin_dataset, suivi)


# ---------------------------------------------------------------------------
# Préparation de l'entraînement
# ---------------------------------------------------------------------------

def environnement_pour_gpu(gpu) -> dict:
    """
    Renvoie l'environnement d'un script qui ne doit voir qu'un seul GPU
    (entraînement ou évaluation).

    Le script ne voit que le GPU choisi (CUDA_VISIBLE_DEVICES).
    CUDA_DEVICE_ORDER=PCI_BUS_ID donne aux GPU la même numérotation que
    nvidia-smi : sans cela, le "GPU 1" choisi dans l'interface pourrait
    être un autre GPU que celui affiché dans le tableau, si les GPU du
    serveur ne sont pas tous identiques.
    PYTHONPATH contient la racine du projet : le script peut ainsi importer
    "modules.apprentissage..." comme le fait l'application.
    """
    return {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "PYTHONPATH": os.pathsep.join(
            [str(RACINE_PROJET), os.environ.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep),
    }


def lancer_entrainement_job(job: dict):
    """
    Lance le script d'entraînement pour ce job.

    Paramètres attendus dans job["parametres"] :
        dataset : chemin du dataset choisi à l'étape 1
        config  : configuration validée à l'étape Paramétrage
    Le numéro du GPU est lu dans job["gpu"].

    Renvoie (processus, infos), où infos est un dictionnaire à enregistrer
    dans le job (dossier du run et journal).
    """
    parametres = job["parametres"]
    dataset = parametres["dataset"]
    config = parametres["config"]
    gpu = job.get("gpu")
    if gpu is None:
        raise ValueError("Aucun GPU n'a été choisi pour l'entraînement.")

    # CSV d'entraînement, et de validation seulement si elle est activée
    format_patches = config["format_patches"]
    fraction = config["fraction_csv"]
    csv = {"train": str(chemin_csv(dataset, config["split"], format_patches, fraction))}
    if config["parametres_generaux"]["validation"]:
        csv["val"] = str(chemin_csv(dataset, "val", format_patches, fraction))

    # Le worker démarre MLflow s'il n'est pas lancé, sauf si MLFLOW_DEMARRAGE_AUTO
    # vaut 0 dans le .env (MLflow est alors lancé à part, par exemple avec Docker).
    with verrou_mlflow:
        demarrer_mlflow()

    # Un dossier par entraînement. L'identifiant du job évite que deux
    # entraînements lancés la même seconde aient le même dossier.
    nom = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{job['_id']}"
    dossier = DOSSIER_RUNS / nom
    dossier.mkdir(parents=True)

    # Ce fichier est lu par le script : configuration, chemins et GPU
    contenu = {
        **config,
        "dataset": str(dataset),
        # Utilisateur qui a lancé l'entraînement (lu dans le job MongoDB)
        "utilisateur": job.get("utilisateur", "inconnu"),
        # Les chemins des patches dans les CSV sont relatifs à ce dossier
        "racine_patches": str(Path(dataset) / DOSSIER_PATCHING),
        "csv": csv,
        "gpu": gpu,
        "mlflow_uri": MLFLOW_URI,
    }
    ecrire_json(dossier / "config.json", contenu)
    ecrire_json(dossier / "status.json", {"state": "starting"})

    # Le script ne voit que le GPU choisi
    fichier_journal = dossier / "train.log"
    processus = lancer_processus(
        [sys.executable, str(SCRIPT_ENTRAINEMENT), "--dossier", str(dossier)],
        fichier_journal,
        environnement_pour_gpu(gpu),
    )
    return processus, {"dossier": str(dossier), "journal": str(fichier_journal)}


def noter_arret_entrainement(job: dict):
    """
    Après un arrêt demandé : met à jour status.json et clôture le run MLflow.

    Sans cela, le run resterait affiché comme "en cours" dans MLflow.
    """
    dossier = job.get("dossier")
    if not dossier:
        return
    dossier = Path(dossier)

    statut = lire_json(dossier / "status.json") or {}
    ecrire_json(
        dossier / "status.json",
        {**statut, "state": "stopped", "updated_at": datetime.now().isoformat()},
    )

    run_id = statut.get("run_id")
    if run_id:
        try:
            from mlflow.tracking import MlflowClient

            MlflowClient(MLFLOW_URI).set_terminated(run_id, status="KILLED")
        except Exception:
            pass  # le run restera affiché comme actif dans MLflow, sans autre conséquence


# ---------------------------------------------------------------------------
# Surveillance et exécution d'un job
# ---------------------------------------------------------------------------

def surveiller(collection, job_id, processus):
    """
    Attend la fin du processus en surveillant les demandes d'arrêt.

    Toutes les INTERVALLE_SURVEILLANCE secondes :
      - on regarde si le worker est en train de s'arrêter ;
      - on rafraîchit la "dernière activité" du job (preuve que le worker vit) ;
      - on regarde si l'utilisateur a demandé l'arrêt.

    Si MongoDB ne répond pas un instant, le script continue de tourner et on
    réessaie au tour suivant.

    Renvoie (résultat, code), où résultat vaut TERMINE, ERREUR, ANNULE ou
    INTERROMPU et code est le code de sortie du script (0 = tout s'est bien
    passé).
    """
    while processus.poll() is None:
        if arret_worker.is_set():
            arreter_processus(processus)
            return INTERROMPU, processus.returncode

        try:
            mettre_a_jour(collection, job_id)

            if arret_est_demande(collection, job_id):
                arreter_processus(processus)
                return ANNULE, processus.returncode
        except PyMongoError as erreur:
            print(f"[worker] MongoDB ne répond pas pendant la surveillance : {erreur}", flush=True)

        # Attend un peu, mais se réveille tout de suite si le worker s'arrête
        arret_worker.wait(INTERVALLE_SURVEILLANCE)

    code = processus.returncode
    return (TERMINE if code == 0 else ERREUR), code


def noter_fin(collection, job_id, etat: str, message: str):
    """
    Note l'état final d'un job, avec plusieurs essais si MongoDB ne répond pas.

    Sans cela, un job pourrait rester "en cours" pour toujours.
    """
    for _ in range(NB_ESSAIS_FIN):
        try:
            terminer_job(collection, job_id, etat, message)
            return
        except PyMongoError as erreur:
            print(f"[worker] État final du job {job_id} non noté : {erreur}", flush=True)
            time.sleep(INTERVALLE_SURVEILLANCE)


def executer_job(collection, job: dict):
    """Exécute un job réservé : lance le script, le surveille, note le résultat."""
    job_id = job["_id"]

    # --- 1. Lancement ---
    try:
        if job["type"] == TYPE_PATCHING:
            processus, infos = lancer_patching_job(job)
        elif job["type"] == TYPE_ENTRAINEMENT:
            processus, infos = lancer_entrainement_job(job)
        else:
            raise ValueError(f"Type de job inconnu : {job['type']}")
    except Exception as erreur:
        traceback.print_exc()
        noter_fin(collection, job_id, ERREUR, f"Impossible de lancer le calcul : {erreur}")
        return

    # On garde le numéro du processus et les chemins utiles dans le job
    try:
        mettre_a_jour(collection, job_id, pid=processus.pid, **infos)
    except PyMongoError as erreur:
        print(f"[worker] Informations du job {job_id} non notées : {erreur}", flush=True)
    job = {**job, **infos}

    # --- 2. Surveillance ---
    resultat, code = surveiller(collection, job_id, processus)

    # --- 3. Résultat ---
    if resultat == INTERROMPU:
        noter_fin(collection, job_id, INTERROMPU, "Le worker a été arrêté.")
    elif resultat == ANNULE:
        if job["type"] == TYPE_PATCHING:
            noter_annulation_patching(job)
        else:
            noter_arret_entrainement(job)
        noter_fin(collection, job_id, ANNULE, "Arrêté à la demande de l'utilisateur.")
    elif resultat == TERMINE:
        noter_fin(collection, job_id, TERMINE, "Traitement terminé.")
    else:
        noter_fin(
            collection, job_id, ERREUR,
            f"Le script s'est arrêté avec une erreur (code {code}). Voir le journal.",
        )
    print(f"[worker] Job {job_id} : terminé", flush=True)


# ---------------------------------------------------------------------------
# Plusieurs jobs en même temps
# ---------------------------------------------------------------------------

def demarrer_prochain_job(collection, jobs_en_cours: list) -> bool:
    """
    Réserve le prochain job qui peut démarrer et le lance dans un thread.

    jobs_en_cours : liste des jobs lancés par le worker. Chaque élément est un
                    dictionnaire {"thread", "type", "gpu"}. La liste est mise
                    à jour par cette fonction.

    Renvoie True si un job a été lancé, False si aucun ne peut démarrer.
    """
    # On retire de la liste les jobs dont le thread a fini
    jobs_en_cours[:] = [j for j in jobs_en_cours if j["thread"].is_alive()]

    entrainements = [j for j in jobs_en_cours if j["type"] == TYPE_ENTRAINEMENT]
    gpus_occupes = [j["gpu"] for j in entrainements if j["gpu"] is not None]

    types_exclus = []
    if len(entrainements) >= MAX_ENTRAINEMENTS:
        types_exclus.append(TYPE_ENTRAINEMENT)
    if any(j["type"] == TYPE_PATCHING for j in jobs_en_cours):
        types_exclus.append(TYPE_PATCHING)

    job = reserver_prochain_job(collection, gpus_occupes, types_exclus)
    if job is None:
        return False

    print(f"[worker] Job {job['_id']} ({job['type']}) : démarrage", flush=True)
    thread = threading.Thread(target=executer_job, args=(collection, job))
    jobs_en_cours.append({"thread": thread, "type": job["type"], "gpu": job.get("gpu")})
    thread.start()
    return True


def arreter_tous_les_jobs(jobs_en_cours: list):
    """Demande à tous les threads d'arrêter leur script, puis attend leur fin."""
    arret_worker.set()
    for job in jobs_en_cours:
        job["thread"].join()


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def arret_propre(numero_signal, cadre):
    """
    Appelée quand le worker reçoit SIGTERM (par exemple "docker stop").

    On la transforme en KeyboardInterrupt, comme Ctrl+C : le code qui gère
    déjà Ctrl+C s'occupe ainsi aussi de l'arrêt du container.
    """
    raise KeyboardInterrupt


def main():
    """Boucle principale du worker."""
    # Par sécurité, on travaille depuis la racine du projet (les chemins des
    # scripts et des fichiers de suivi sont déjà absolus, voir modules/config.py)
    os.chdir(RACINE_PROJET)
    signal.signal(signal.SIGTERM, arret_propre)

    collection = get_jobs_collection()

    # Les jobs restés "en cours" appartiennent à un ancien worker arrêté
    nombre = marquer_interrompus(collection)  # sans toucher aux calculs de l'API
    if nombre:
        print(f"[worker] {nombre} job(s) marqué(s) comme interrompu(s).", flush=True)

    # Premier relevé des GPU tout de suite : l'application sait ainsi que le
    # worker est là, sans attendre le prochain tour
    publier_gpus_si_necessaire(collection, forcer=True)

    print("[worker] En attente de jobs (Ctrl+C pour arrêter).", flush=True)
    arret_worker.clear()
    jobs_en_cours = []
    try:
        while True:
            # Relevé des GPU (ne fait rien si le dernier est récent)
            publier_gpus_si_necessaire(collection)

            try:
                travail_fait = demarrer_prochain_job(collection, jobs_en_cours)
            except PyMongoError as erreur:
                # MongoDB est injoignable : on attend un peu puis on réessaie
                print(f"[worker] Problème avec MongoDB : {erreur}", flush=True)
                time.sleep(5)
                continue

            if not travail_fait:
                time.sleep(INTERVALLE_FILE)
    except KeyboardInterrupt:
        print("[worker] Arrêt du worker.", flush=True)
        arreter_tous_les_jobs(jobs_en_cours)


if __name__ == "__main__":
    main()