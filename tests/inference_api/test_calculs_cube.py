"""
tests/inference_api/test_calculs_cube.py : tests de l'analyse d'un cube lancée
par l'API (api/calculs.py).

Aucun script n'est lancé : le processus est remplacé par un faux, et MongoDB
par la fausse collection "jobs" (mongomock).
"""

import mongomock
import pytest

from api import calculs
from modules import jobs as file_jobs


class FauxProcessus:
    """Un faux processus déjà terminé."""

    pid = 4242
    returncode = 0

    def poll(self):
        return 0


@pytest.fixture
def jobs():
    """Collection "jobs" factice (en mémoire), vide."""
    return mongomock.MongoClient().db.jobs


@pytest.fixture(autouse=True)
def decor(monkeypatch, jobs, tmp_path):
    """Fausse base, dossiers de calcul temporaires, pas d'attente entre deux vérifications."""
    monkeypatch.setattr(calculs, "get_jobs_collection", lambda: jobs)
    monkeypatch.setattr(calculs, "DOSSIER_INFERENCES_CUBE", tmp_path / "inferences_cube")
    monkeypatch.setattr(calculs, "DOSSIER_EVALUATIONS", tmp_path / "evaluations")
    monkeypatch.setattr(calculs, "INTERVALLE_SURVEILLANCE", 0)


@pytest.fixture
def commandes(monkeypatch):
    """Remplace le lancement du script et la surveillance. Renvoie la liste des commandes lancées."""
    lancees = []

    def faux_lancement(commande, journal, env=None):
        lancees.append({"commande": commande, "journal": journal, "env": env})
        return FauxProcessus()

    monkeypatch.setattr(calculs, "lancer_processus", faux_lancement)
    monkeypatch.setattr(calculs, "surveiller", lambda *arguments: None)
    return lancees


def lancer(**options):
    parametres = {
        "run_id": "run1", "dataset": "/datasets/Avoine", "split": "test",
        "nom_cube": "cube_1", "utilisateur": "alice",
    }
    return calculs.lancer_inference_cube(**{**parametres, **options})


# ---------------------------------------------------------------------------
# Lancement
# ---------------------------------------------------------------------------

def test_lancer_cree_un_job_en_cours(commandes, jobs, tmp_path):
    job_id = lancer()

    job = file_jobs.lire_job(jobs, job_id)
    assert job["type"] == file_jobs.TYPE_INFERENCE_CUBE
    assert job["etat"] == file_jobs.EN_COURS
    assert job["executeur"] == file_jobs.EXECUTEUR_API
    assert job["cle"] == "run1/cube"
    assert job["utilisateur"] == "alice"
    assert job["pid"] == FauxProcessus.pid
    assert job["parametres"] == {
        "run_id": "run1", "dataset": "/datasets/Avoine", "split": "test", "nom_cube": "cube_1",
    }
    assert job["dossier"].startswith(str(tmp_path / "inferences_cube"))


@pytest.mark.parametrize("options", [{"split": "autre"}, {"nom_cube": ""}])
def test_lancer_refuse_une_demande_invalide(commandes, jobs, options):
    with pytest.raises(ValueError):
        lancer(**options)
    assert jobs.count_documents({}) == 0


def test_un_seul_calcul_a_la_fois_entre_deux_cubes(commandes):
    lancer()
    with pytest.raises(calculs.CalculEnCours):
        lancer(run_id="run2")


def test_un_cube_est_refuse_pendant_une_evaluation(commandes, jobs):
    file_jobs.creer_job(
        jobs, file_jobs.TYPE_EVALUATION, {}, cle="run1/seuil",
        executeur=file_jobs.EXECUTEUR_API, demarre=True,
    )
    with pytest.raises(calculs.CalculEnCours):
        lancer()


def test_une_evaluation_est_refusee_pendant_un_cube(commandes):
    lancer()
    with pytest.raises(calculs.CalculEnCours):
        calculs.lancer_calcul("run1", "seuil", 100, "alice")


def test_echec_du_lancement_note_l_erreur(monkeypatch, jobs):
    def echec(*arguments):
        raise OSError("python introuvable")

    monkeypatch.setattr(calculs, "lancer_processus", echec)
    with pytest.raises(OSError):
        lancer()
    # Le job n'est pas resté "en cours" : un autre calcul reste possible
    assert jobs.find_one({})["etat"] == file_jobs.ERREUR
    assert not calculs.un_calcul_tourne(jobs)


# ---------------------------------------------------------------------------
# Arrêt et redémarrage
# ---------------------------------------------------------------------------

def test_arreter(commandes, jobs):
    job_id = lancer()
    assert calculs.arreter_inference_cube("run1") is True
    assert file_jobs.lire_job(jobs, job_id)["arret_demande"] is True


def test_demarrage_de_l_api_marque_le_cube_interrompu(commandes, jobs):
    job_id = lancer()
    calculs.marquer_calculs_interrompus()
    assert file_jobs.lire_job(jobs, job_id)["etat"] == file_jobs.INTERROMPU


# ---------------------------------------------------------------------------
# Lecture de la carte
# ---------------------------------------------------------------------------

def job_termine(jobs, dossier, **options):
    """Crée un job de cube terminé dont le dossier est "dossier"."""
    job_id = file_jobs.creer_job(
        jobs, file_jobs.TYPE_INFERENCE_CUBE, {}, cle="run1/cube",
        executeur=file_jobs.EXECUTEUR_API, demarre=True,
    )
    file_jobs.mettre_a_jour(jobs, job_id, dossier=str(dossier))
    file_jobs.terminer_job(jobs, job_id, options.get("etat", file_jobs.TERMINE))
    return job_id


def test_lire_la_carte_du_dernier_calcul_reussi(jobs, tmp_path):
    ancien = tmp_path / "inferences_cube" / "a_cube"
    recent = tmp_path / "inferences_cube" / "b_cube"
    for dossier, contenu in ((ancien, b"ancienne"), (recent, b"recente")):
        dossier.mkdir(parents=True)
        (dossier / "carte.png").write_bytes(contenu)
    job_termine(jobs, ancien)
    job_termine(jobs, recent)
    # Un calcul plus récent mais raté ne cache pas la dernière bonne carte
    job_termine(jobs, tmp_path / "inferences_cube" / "c_cube", etat=file_jobs.ERREUR)

    assert calculs.lire_carte_cube("run1") == b"recente"


def test_lire_la_carte_refuse_un_dossier_hors_de_la_racine(jobs, tmp_path):
    """Même si le job de la base pointait ailleurs, on ne lirait rien en dehors du dossier des calculs."""
    ailleurs = tmp_path / "ailleurs"
    ailleurs.mkdir()
    (ailleurs / "carte.png").write_bytes(b"secret")
    job_termine(jobs, ailleurs)
    with pytest.raises(FileNotFoundError):
        calculs.lire_carte_cube("run1")
