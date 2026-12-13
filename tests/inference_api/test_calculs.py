"""
tests/inference_api/test_calculs.py : tests des calculs lancés par l'API (api/calculs.py).

Aucun script n'est lancé et MLflow n'est pas utilisé : le processus est remplacé
par un faux, et MongoDB par la fausse collection "jobs" (mongomock).
"""

import mongomock
import pytest

from api import calculs
from modules import jobs as file_jobs
from modules.apprentissage.gestion_entrainement import ecrire_json, lire_json


class FauxProcessus:
    """Un faux processus : il tourne "tours" fois, puis se termine avec "code"."""

    pid = 4242

    def __init__(self, tours=0, code=0):
        self.tours = tours
        self.returncode = None
        self.code = code

    def poll(self):
        if self.tours <= 0:
            self.returncode = self.code
            return self.code
        self.tours -= 1
        return None


@pytest.fixture
def jobs():
    """Collection "jobs" factice (en mémoire), vide."""
    return mongomock.MongoClient().db.jobs


@pytest.fixture(autouse=True)
def decor(monkeypatch, jobs, tmp_path):
    """Fausse base, dossier des évaluations temporaire, pas d'attente entre deux vérifications."""
    monkeypatch.setattr(calculs, "get_jobs_collection", lambda: jobs)
    monkeypatch.setattr(calculs, "DOSSIER_EVALUATIONS", tmp_path / "evaluations")
    monkeypatch.setattr(calculs, "INTERVALLE_SURVEILLANCE", 0)


def lancer(monkeypatch, processus=None, **options):
    """Lance un calcul avec un faux processus, sans surveillance (testée à part)."""
    processus = processus or FauxProcessus()
    monkeypatch.setattr(calculs, "lancer_processus", lambda commande, journal, env=None: processus)
    monkeypatch.setattr(calculs, "surveiller", lambda *arguments: None)
    parametres = {"run_id": "run1", "etape": "seuil", "fraction_test": 100, "utilisateur": "alice"}
    return calculs.lancer_calcul(**{**parametres, **options})


# ---------------------------------------------------------------------------
# Lancement
# ---------------------------------------------------------------------------

def test_lancer_calcul_cree_un_job_en_cours(monkeypatch, jobs, tmp_path):
    job_id = lancer(monkeypatch, etape="test", fraction_test=40)

    job = file_jobs.lire_job(jobs, job_id)
    assert job["type"] == file_jobs.TYPE_EVALUATION
    assert job["etat"] == file_jobs.EN_COURS
    assert job["executeur"] == file_jobs.EXECUTEUR_API
    assert job["cle"] == "run1/test"
    assert job["utilisateur"] == "alice"
    assert job["gpu"] is None
    assert job["pid"] == FauxProcessus.pid

    # Le dossier du calcul contient la demande lue par le script
    config = lire_json(tmp_path / "evaluations" / job["dossier"].split("/")[-1] / "config.json")
    assert config["run_id"] == "run1"
    assert config["etape"] == "test"
    assert config["fraction_test"] == 40


def test_le_script_n_a_pas_de_gpu(monkeypatch):
    """L'environnement du script cache les GPU et limite les threads."""
    monkeypatch.setenv("EVALUATION_NB_THREADS", "2")
    env = calculs.environnement_cpu()
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["OMP_NUM_THREADS"] == "2"


def test_un_seul_calcul_a_la_fois(monkeypatch):
    lancer(monkeypatch)
    with pytest.raises(calculs.CalculEnCours):
        lancer(monkeypatch, run_id="run2", etape="test")


def test_un_nouveau_calcul_est_possible_apres_la_fin(monkeypatch, jobs):
    premier = lancer(monkeypatch)
    file_jobs.terminer_job(jobs, premier, file_jobs.TERMINE)
    assert lancer(monkeypatch) != premier


@pytest.mark.parametrize("options", [{"etape": "autre"}, {"fraction_test": 55}])
def test_lancer_refuse_une_demande_invalide(monkeypatch, jobs, options):
    with pytest.raises(ValueError):
        lancer(monkeypatch, **options)
    assert jobs.count_documents({}) == 0


def test_echec_du_lancement_note_l_erreur(monkeypatch, jobs):
    def echec(*arguments):
        raise OSError("python introuvable")

    monkeypatch.setattr(calculs, "lancer_processus", echec)
    with pytest.raises(OSError):
        calculs.lancer_calcul("run1", "seuil", 100, "alice")
    # Le job n'est pas resté "en cours" : un autre calcul reste possible
    assert jobs.find_one({})["etat"] == file_jobs.ERREUR
    assert not file_jobs.existe_job_actif(jobs, file_jobs.TYPE_EVALUATION)


# ---------------------------------------------------------------------------
# Surveillance
# ---------------------------------------------------------------------------

def job_en_cours(jobs):
    return file_jobs.creer_job(
        jobs, file_jobs.TYPE_EVALUATION, {}, cle="run1/seuil",
        executeur=file_jobs.EXECUTEUR_API, demarre=True,
    )


def test_surveiller_calcul_reussi(jobs, tmp_path):
    job_id = job_en_cours(jobs)
    calculs.surveiller(jobs, job_id, FauxProcessus(tours=2, code=0), tmp_path)
    assert file_jobs.lire_job(jobs, job_id)["etat"] == file_jobs.TERMINE


def test_surveiller_calcul_en_erreur(jobs, tmp_path):
    job_id = job_en_cours(jobs)
    calculs.surveiller(jobs, job_id, FauxProcessus(code=1), tmp_path)
    job = file_jobs.lire_job(jobs, job_id)
    assert job["etat"] == file_jobs.ERREUR
    assert "code 1" in job["message"]


def test_surveiller_arret_demande(monkeypatch, jobs, tmp_path):
    arretes = []
    monkeypatch.setattr(calculs, "arreter_processus", lambda p: arretes.append(p))
    ecrire_json(tmp_path / "status.json", {"state": "running"})
    job_id = job_en_cours(jobs)
    file_jobs.demander_arret(jobs, job_id)

    calculs.surveiller(jobs, job_id, FauxProcessus(tours=5), tmp_path)

    assert len(arretes) == 1
    assert file_jobs.lire_job(jobs, job_id)["etat"] == file_jobs.ANNULE
    assert lire_json(tmp_path / "status.json")["state"] == "stopped"


# ---------------------------------------------------------------------------
# Arrêt et redémarrage
# ---------------------------------------------------------------------------

def test_arreter_calcul(jobs):
    job_id = job_en_cours(jobs)
    assert calculs.arreter_calcul("run1", "seuil") is True
    assert file_jobs.lire_job(jobs, job_id)["arret_demande"] is True


def test_arreter_calcul_sans_calcul_en_cours(jobs):
    assert calculs.arreter_calcul("run1", "seuil") is False
    job_id = job_en_cours(jobs)
    file_jobs.terminer_job(jobs, job_id, file_jobs.TERMINE)
    assert calculs.arreter_calcul("run1", "seuil") is False


def test_demarrage_de_l_api_marque_les_calculs_interrompus(jobs):
    job_id = job_en_cours(jobs)
    calculs.marquer_calculs_interrompus()
    assert file_jobs.lire_job(jobs, job_id)["etat"] == file_jobs.INTERROMPU
