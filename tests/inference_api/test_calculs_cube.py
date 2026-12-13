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
from modules.apprentissage.gestion_entrainement import lire_json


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


def test_le_dossier_du_calcul_contient_la_demande(commandes, jobs, tmp_path):
    job_id = lancer(dataset="/datasets/Blé", split="val", nom_cube="UseCase_(A)_1")
    dossier = tmp_path / "inferences_cube" / file_jobs.lire_job(jobs, job_id)["dossier"].split("/")[-1]

    config = lire_json(dossier / "config.json")
    assert config == {
        "run_id": "run1", "dataset": "/datasets/Blé", "split": "val",
        "nom_cube": "UseCase_(A)_1", "utilisateur": "alice",
    }
    assert lire_json(dossier / "status.json")["state"] == "starting"


def test_le_script_est_lance_sans_gpu_avec_le_bon_dossier(commandes, jobs):
    job_id = lancer()
    lancee = commandes[0]

    assert str(calculs.SCRIPT_INFERENCE_CUBE) in lancee["commande"]
    assert lancee["commande"][-2:] == ["--dossier", file_jobs.lire_job(jobs, job_id)["dossier"]]
    assert lancee["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert lancee["journal"].name == calculs.NOM_JOURNAL_CUBE


def test_le_script_existe():
    """Le chemin du script lancé par l'API doit être un vrai fichier du projet."""
    assert calculs.SCRIPT_INFERENCE_CUBE.is_file()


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


def test_un_nouveau_calcul_est_possible_apres_la_fin(commandes, jobs):
    premier = lancer()
    file_jobs.terminer_job(jobs, premier, file_jobs.TERMINE)
    assert lancer() != premier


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


def test_arreter_sans_calcul_en_cours(commandes, jobs):
    assert calculs.arreter_inference_cube("run1") is False
    job_id = lancer()
    file_jobs.terminer_job(jobs, job_id, file_jobs.TERMINE)
    assert calculs.arreter_inference_cube("run1") is False


def test_arreter_un_cube_ne_touche_pas_a_une_evaluation(jobs):
    evaluation = file_jobs.creer_job(
        jobs, file_jobs.TYPE_EVALUATION, {}, cle="run1/cube",
        executeur=file_jobs.EXECUTEUR_API, demarre=True,
    )
    assert calculs.arreter_inference_cube("run1") is False
    assert file_jobs.lire_job(jobs, evaluation)["arret_demande"] is False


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


def test_lire_la_carte_sans_calcul_reussi(jobs):
    with pytest.raises(FileNotFoundError):
        calculs.lire_carte_cube("run1")


def test_lire_la_carte_dont_l_image_manque(jobs, tmp_path):
    dossier = tmp_path / "inferences_cube" / "a_cube"
    dossier.mkdir(parents=True)
    job_termine(jobs, dossier)
    with pytest.raises(FileNotFoundError):
        calculs.lire_carte_cube("run1")


def test_lire_la_carte_refuse_un_dossier_hors_de_la_racine(jobs, tmp_path):
    """Même si le job de la base pointait ailleurs, on ne lirait rien en dehors du dossier des calculs."""
    ailleurs = tmp_path / "ailleurs"
    ailleurs.mkdir()
    (ailleurs / "carte.png").write_bytes(b"secret")
    job_termine(jobs, ailleurs)
    with pytest.raises(FileNotFoundError):
        calculs.lire_carte_cube("run1")
