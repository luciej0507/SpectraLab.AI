"""
tests/jobs/test_worker.py : tests de worker.py.

Aucun vrai patching ni entraînement n'est lancé : on remplace le script par
une toute petite commande Python (qui réussit, échoue ou dort), pour vérifier
que le worker note correctement l'état de chaque job.
Aucune connexion réelle à MongoDB : on utilise la fausse collection "jobs".
"""

import os
import sys
from types import SimpleNamespace

import pytest
from pymongo.errors import PyMongoError

import worker
from modules import jobs as file_jobs


@pytest.fixture(autouse=True)
def environnement_de_test(monkeypatch, tmp_path):
    """
    Prépare un décor sûr pour chaque test :
    - on travaille dans un dossier temporaire (les chemins relatifs du
      worker, comme suivi_patching/, n'écrivent donc rien dans le projet) ;
    - la surveillance est rapide, pour que les tests ne soient pas lents.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(worker, "INTERVALLE_SURVEILLANCE", 0.05)
    monkeypatch.setattr(worker, "DELAI_ARRET_POLI", 2)
    # Pas de vrai nvidia-smi dans les tests
    monkeypatch.setattr(worker, "interroger_gpus", lambda: [])


def faux_lancement(code_python: str, tmp_path):
    """
    Fabrique une fausse fonction de lancement : au lieu du vrai script, elle
    lance "python -c <code_python>". Renvoie ce que renvoie lancer_patching_job.
    """
    def _lancer(job):
        journal = tmp_path / "faux.log"
        processus = worker.lancer_processus([sys.executable, "-c", code_python], journal)
        return processus, {"journal": str(journal)}

    return _lancer


def job_patching(jobs, **options):
    """Crée un job de patching avec des paramètres plausibles."""
    parametres = {
        "chemin_dataset": "/data/avoine",
        "splits": ["Train", "Val"],
        "noms_formats": ["w100_h100_sl50_sc50"],
        "full_width": False,
    }
    return file_jobs.creer_job(jobs, file_jobs.TYPE_PATCHING, parametres, **options)


def traiter_un_job(jobs):
    """Lance le prochain job comme le worker, puis attend la fin de son thread."""
    jobs_en_cours = []
    lance = worker.demarrer_prochain_job(jobs, jobs_en_cours)
    for job in jobs_en_cours:
        job["thread"].join()
    return lance


def job_entrainement(jobs, gpu):
    """Crée un job d'entraînement sur le GPU donné."""
    return file_jobs.creer_job(jobs, file_jobs.TYPE_ENTRAINEMENT, {}, gpu=gpu)


def lancer_tout(jobs, jobs_en_cours):
    """Lance tous les jobs qui peuvent démarrer."""
    while worker.demarrer_prochain_job(jobs, jobs_en_cours):
        pass


def etats(jobs, identifiants):
    """Renvoie l'état de chaque job."""
    return [file_jobs.lire_job(jobs, job_id)["etat"] for job_id in identifiants]


# ---------------------------------------------------------------------------
# File d'attente
# ---------------------------------------------------------------------------

def test_traiter_un_job_sur_une_file_vide_renvoie_false(jobs):
    """Sans job en attente, le worker n'a rien à faire."""
    assert traiter_un_job(jobs) is False


# ---------------------------------------------------------------------------
# Résultat d'un job
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_un_script_qui_reussit_donne_un_job_termine(jobs, monkeypatch, tmp_path):
    """Code de sortie 0 : le job est "termine", avec son pid et son journal."""
    monkeypatch.setattr(worker, "lancer_patching_job", faux_lancement("pass", tmp_path))
    job_id = job_patching(jobs)

    assert traiter_un_job(jobs) is True

    job = file_jobs.lire_job(jobs, job_id)
    assert job["etat"] == file_jobs.TERMINE
    assert job["pid"] is not None
    assert job["journal"].endswith("faux.log")
    assert job["termine_le"] is not None


@pytest.mark.integration
def test_un_script_qui_echoue_donne_un_job_en_erreur(jobs, monkeypatch, tmp_path):
    """Code de sortie différent de 0 : le job est "erreur", avec le code dans le message."""
    monkeypatch.setattr(
        worker, "lancer_patching_job", faux_lancement("import sys; sys.exit(3)", tmp_path)
    )
    job_id = job_patching(jobs)

    traiter_un_job(jobs)

    job = file_jobs.lire_job(jobs, job_id)
    assert job["etat"] == file_jobs.ERREUR
    assert "code 3" in job["message"]


def test_un_lancement_impossible_donne_un_job_en_erreur(jobs, monkeypatch):
    """Si le lancement lui-même échoue, le job passe en erreur au lieu de bloquer le worker."""
    def lancement_en_panne(job):
        raise FileNotFoundError("CSV introuvable")

    monkeypatch.setattr(worker, "lancer_patching_job", lancement_en_panne)
    job_id = job_patching(jobs)

    traiter_un_job(jobs)

    job = file_jobs.lire_job(jobs, job_id)
    assert job["etat"] == file_jobs.ERREUR
    assert "CSV introuvable" in job["message"]


def test_un_type_de_job_inconnu_donne_un_job_en_erreur(jobs):
    """Un job de type inconnu (inséré à la main) est mis en erreur."""
    resultat = jobs.insert_one({
        "type": "cuisine",
        "etat": file_jobs.EN_ATTENTE,
        "parametres": {},
        "gpu": None,
        "cree_le": file_jobs.maintenant(),
    })

    traiter_un_job(jobs)

    job = file_jobs.lire_job(jobs, resultat.inserted_id)
    assert job["etat"] == file_jobs.ERREUR
    assert "inconnu" in job["message"]


@pytest.mark.integration
def test_le_worker_enchaine_les_jobs_dans_l_ordre(jobs, monkeypatch, tmp_path):
    """Deux jobs en attente sont traités l'un après l'autre."""
    monkeypatch.setattr(worker, "lancer_patching_job", faux_lancement("pass", tmp_path))
    premier = job_patching(jobs)
    deuxieme = job_patching(jobs)

    assert traiter_un_job(jobs) is True
    assert file_jobs.lire_job(jobs, premier)["etat"] == file_jobs.TERMINE
    assert file_jobs.lire_job(jobs, deuxieme)["etat"] == file_jobs.EN_ATTENTE

    assert traiter_un_job(jobs) is True
    assert file_jobs.lire_job(jobs, deuxieme)["etat"] == file_jobs.TERMINE

    assert traiter_un_job(jobs) is False


def test_une_panne_de_mongodb_pendant_la_surveillance_ne_tue_pas_le_script(jobs, monkeypatch, tmp_path):
    """
    Si MongoDB ne répond pas un instant, le script continue de tourner et le
    job se termine normalement : la surveillance réessaie au tour suivant.
    """
    appels = []

    def mettre_a_jour_en_panne(*arguments, **options):
        appels.append(1)
        raise PyMongoError("MongoDB injoignable")

    monkeypatch.setattr(worker, "mettre_a_jour", mettre_a_jour_en_panne)
    job_id = job_patching(jobs)
    processus = worker.lancer_processus(
        [sys.executable, "-c", "import time; time.sleep(0.3)"], tmp_path / "faux.log"
    )

    resultat, code = worker.surveiller(jobs, job_id, processus)

    assert resultat == file_jobs.TERMINE
    assert code == 0
    assert len(appels) >= 2  # la surveillance a bien réessayé


# ---------------------------------------------------------------------------
# Arrêt demandé
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_un_arret_demande_arrete_vraiment_le_script(jobs, monkeypatch, tmp_path):
    """
    Le script dort 60 secondes. Avec l'arrêt demandé, le worker le tue vite,
    note "annule", et le processus n'existe plus.
    """
    monkeypatch.setattr(
        worker, "lancer_patching_job",
        faux_lancement("import time; time.sleep(60)", tmp_path),
    )
    job_id = job_patching(jobs)
    # On pose la demande d'arrêt directement, comme le ferait l'application
    # sur un job "en cours" (voir demander_arret)
    file_jobs.mettre_a_jour(jobs, job_id, arret_demande=True)

    traiter_un_job(jobs)

    job = file_jobs.lire_job(jobs, job_id)
    assert job["etat"] == file_jobs.ANNULE
    with pytest.raises(ProcessLookupError):
        os.kill(job["pid"], 0)  # le signal 0 vérifie seulement si le processus existe


def test_l_arret_du_worker_marque_les_jobs_interrompus(jobs, monkeypatch, tmp_path):
    """À l'arrêt du worker, tous les scripts sont arrêtés et les jobs sont "interrompu"."""
    monkeypatch.setattr(
        worker, "lancer_entrainement_job",
        faux_lancement("import time; time.sleep(60)", tmp_path),
    )
    premier = job_entrainement(jobs, gpu=0)
    deuxieme = job_entrainement(jobs, gpu=1)
    jobs_en_cours = []
    lancer_tout(jobs, jobs_en_cours)

    worker.arreter_tous_les_jobs(jobs_en_cours)

    for job_id in (premier, deuxieme):
        job = file_jobs.lire_job(jobs, job_id)
        assert job["etat"] == file_jobs.INTERROMPU
        with pytest.raises(ProcessLookupError):
            os.kill(job["pid"], 0)


# ---------------------------------------------------------------------------
# Construction des commandes
# ---------------------------------------------------------------------------

def test_lancer_patching_job_construit_la_bonne_commande(jobs, monkeypatch):
    """La commande contient le dataset, les splits en minuscules, les formats et le suivi."""
    commandes = []

    def faux_lancer_processus(commande, fichier_journal, environnement=None):
        commandes.append(commande)
        return SimpleNamespace(pid=4242)

    monkeypatch.setattr(worker, "lancer_processus", faux_lancer_processus)
    parametres = {
        "chemin_dataset": "/data/avoine",
        "splits": ["Train", "Val"],
        "noms_formats": ["w100_h100_sl50_sc50", "w200_h200_sl100_sc100"],
        "full_width": True,
    }
    job_id = file_jobs.creer_job(jobs, file_jobs.TYPE_PATCHING, parametres)

    processus, infos = worker.lancer_patching_job(file_jobs.lire_job(jobs, job_id))

    commande = commandes[0]
    assert commande[commande.index("--dataset") + 1] == "/data/avoine"
    assert "train" in commande and "val" in commande
    assert "Train" not in commande
    assert "w100_h100_sl50_sc50" in commande and "w200_h200_sl100_sc100" in commande
    assert "--full-width" in commande
    assert "--suivi" in commande
    assert processus.pid == 4242
    assert infos["journal"].endswith(".log")


def config_entrainement():
    """Configuration minimale, avec la forme attendue par lancer_entrainement_job."""
    return {
        "format_patches": "w100",
        "fraction_csv": 100,
        "split": "train",
        "parametres_generaux": {"validation": False, "epochs": 2},
    }


def test_lancer_entrainement_job_sans_gpu_est_refuse(jobs):
    """Sans GPU choisi, le lancement est refusé avec un message clair."""
    job_id = file_jobs.creer_job(
        jobs, file_jobs.TYPE_ENTRAINEMENT,
        {"dataset": "/data/avoine", "config": config_entrainement()},
    )

    with pytest.raises(ValueError, match="GPU"):
        worker.lancer_entrainement_job(file_jobs.lire_job(jobs, job_id))


def test_lancer_entrainement_job_csv_manquant_donne_un_job_en_erreur(jobs, monkeypatch, tmp_path):
    """Si le CSV du split est introuvable, le job passe en erreur proprement."""
    monkeypatch.setattr(worker, "demarrer_mlflow", lambda: None)
    job_id = file_jobs.creer_job(
        jobs, file_jobs.TYPE_ENTRAINEMENT,
        {"dataset": str(tmp_path / "inexistant"), "config": config_entrainement()},
        gpu=0,
    )

    traiter_un_job(jobs)

    job = file_jobs.lire_job(jobs, job_id)
    assert job["etat"] == file_jobs.ERREUR
    assert "CSV introuvable" in job["message"]


# ---------------------------------------------------------------------------
# Plusieurs jobs en même temps
# ---------------------------------------------------------------------------

@pytest.fixture
def scripts_longs(monkeypatch, tmp_path):
    """
    Remplace les deux lancements par un script qui dort, et arrête tout à la
    fin du test. Renvoie la liste des jobs en cours.
    """
    lancement = faux_lancement("import time; time.sleep(60)", tmp_path)
    monkeypatch.setattr(worker, "lancer_entrainement_job", lancement)
    monkeypatch.setattr(worker, "lancer_patching_job", lancement)
    jobs_en_cours = []
    yield jobs_en_cours
    worker.arreter_tous_les_jobs(jobs_en_cours)


def test_des_gpu_differents_tournent_en_meme_temps(jobs, scripts_longs):
    identifiants = [job_entrainement(jobs, gpu=0), job_entrainement(jobs, gpu=1)]

    lancer_tout(jobs, scripts_longs)

    assert etats(jobs, identifiants) == [file_jobs.EN_COURS, file_jobs.EN_COURS]


def test_un_gpu_occupe_fait_attendre_sans_bloquer_les_suivants(jobs, monkeypatch, scripts_longs):
    monkeypatch.setattr(worker, "MAX_ENTRAINEMENTS", 4)
    identifiants = [
        job_entrainement(jobs, gpu=0),
        job_entrainement(jobs, gpu=0),
        job_entrainement(jobs, gpu=1),
    ]

    lancer_tout(jobs, scripts_longs)

    assert etats(jobs, identifiants) == [
        file_jobs.EN_COURS, file_jobs.EN_ATTENTE, file_jobs.EN_COURS
    ]


def test_le_maximum_d_entrainements_est_respecte(jobs, monkeypatch, scripts_longs):
    monkeypatch.setattr(worker, "MAX_ENTRAINEMENTS", 2)
    identifiants = [job_entrainement(jobs, gpu=numero) for numero in (0, 1, 2)]

    lancer_tout(jobs, scripts_longs)

    assert etats(jobs, identifiants) == [
        file_jobs.EN_COURS, file_jobs.EN_COURS, file_jobs.EN_ATTENTE
    ]


def test_un_seul_patching_a_la_fois_en_parallele_d_un_entrainement(jobs, scripts_longs):
    identifiants = [job_entrainement(jobs, gpu=0), job_patching(jobs), job_patching(jobs)]

    lancer_tout(jobs, scripts_longs)

    assert etats(jobs, identifiants) == [
        file_jobs.EN_COURS, file_jobs.EN_COURS, file_jobs.EN_ATTENTE
    ]


def test_le_job_en_attente_demarre_quand_le_gpu_se_libere(jobs, scripts_longs):
    premier = job_entrainement(jobs, gpu=0)
    deuxieme = job_entrainement(jobs, gpu=0)
    lancer_tout(jobs, scripts_longs)

    file_jobs.demander_arret(jobs, premier)
    scripts_longs[0]["thread"].join()
    lancer_tout(jobs, scripts_longs)

    assert etats(jobs, [premier, deuxieme]) == [file_jobs.ANNULE, file_jobs.EN_COURS]
