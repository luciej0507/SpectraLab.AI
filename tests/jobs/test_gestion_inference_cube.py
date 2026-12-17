"""
tests/jobs/test_gestion_inference_cube.py : tests de
modules/apprentissage/gestion_inference_cube.py (analyse d'un cube : suivi,
formats gérés, textes du résultat, demandes à l'API).

Aucune connexion réelle à MongoDB (fausse collection mongomock) et aucun appel
à l'API : api_client est remplacé. Pour le suivi, on joue le rôle de l'API et
du script en changeant l'état des jobs et en écrivant status.json à la main.
"""

import pytest

from modules import api_client
from modules import jobs as file_jobs
from modules.apprentissage import gestion_evaluation
from modules.apprentissage import gestion_inference_cube as gestion
from modules.apprentissage.gestion_entrainement import ecrire_json


@pytest.fixture(autouse=True)
def decor(monkeypatch, jobs):
    """Le module utilise la fausse collection au lieu de MongoDB."""
    monkeypatch.setattr(gestion, "get_jobs_collection", lambda: jobs)


def creer_job_cube(jobs, run_id="run1", split="test", nom_cube="cube_1", **options):
    """Crée un job de cube "en cours", comme le fait l'API."""
    return file_jobs.creer_job(
        jobs, file_jobs.TYPE_INFERENCE_CUBE,
        {"run_id": run_id, "split": split, "nom_cube": nom_cube},
        utilisateur="alice", cle=gestion.cle_cube(run_id),
        executeur=file_jobs.EXECUTEUR_API, demarre=True, **options,
    )


# ---------------------------------------------------------------------------
# Clé et calcul en cours
# ---------------------------------------------------------------------------


def test_un_calcul_tourne(jobs):
    assert not gestion.un_calcul_tourne(jobs)
    job_id = creer_job_cube(jobs)
    assert gestion.un_calcul_tourne(jobs)
    file_jobs.terminer_job(jobs, job_id, file_jobs.TERMINE)
    assert not gestion.un_calcul_tourne(jobs)

    # Une évaluation compte aussi
    file_jobs.creer_job(jobs, file_jobs.TYPE_EVALUATION, {}, cle="run1/seuil", demarre=True)
    assert gestion.un_calcul_tourne(jobs)


# ---------------------------------------------------------------------------
# Formats gérés
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("format_patches", [
    "w1_h100_sl1_sc100",    # le format choisi
    "w1_h900_sl1_sc900",    # largeur complète
    "w1_h100_sl1_sc150",    # pas plus grand que le patch : des colonnes sautées, pas de recouvrement
    "w1_h100_sl5_sc100",
])
def test_formats_geres(format_patches):
    assert gestion.format_gere(format_patches) == (True, "")


@pytest.mark.parametrize("format_patches, morceau", [
    ("w1_h100_sl1_sc50", "se recouvrent"),
    ("w1_h100_sl0_sc100", "se recouvrent"),
    ("w2_h100_sl2_sc100", "patches de 2 lignes"),
    ("w100_h100_sl50_sc50", "patches de 100 lignes"),
    ("n_importe_quoi", "pas lisible"),
    (None, "pas lisible"),
])
def test_formats_refuses_avec_la_raison(format_patches, morceau):
    gere, raison = gestion.format_gere(format_patches)
    assert gere is False
    assert morceau in raison


def test_le_format_gere_est_le_meme_que_dans_le_script():
    """Les formats refusés par l'interface sont ceux que le script inference_cube.py refuserait."""
    from pathlib import Path

    script = (Path(gestion.__file__).parent / "inference" / "inference_cube.py").read_text(encoding="utf-8")
    assert 'parametres["n_lines"] != 1' in script
    assert 'parametres["stride_lines"] < parametres["n_lines"]' in script
    assert 'parametres["stride_cols"] < parametres["patch_size"]' in script


# ---------------------------------------------------------------------------
# Suivi
# ---------------------------------------------------------------------------

def test_aucun_calcul(jobs):
    assert gestion.lire_inference_cube("run1") is None
    assert gestion.lire_derniere_reussite_cube("run1") is None


def test_lire_le_calcul_en_cours(jobs, tmp_path):
    job_id = creer_job_cube(jobs, split="val", nom_cube="cube_9")
    file_jobs.mettre_a_jour(jobs, job_id, dossier=str(tmp_path))
    ecrire_json(tmp_path / "status.json", {"state": "running", "traites": 64, "total": 9000})

    calcul = gestion.lire_inference_cube("run1")

    assert calcul["job_id"] == job_id
    assert (calcul["run_id"], calcul["split"], calcul["nom_cube"]) == ("run1", "val", "cube_9")
    assert calcul["dataset"] is None          # ce job de test n'a pas de dataset (ancien calcul)
    assert calcul["vivant"] is True
    assert calcul["statut"]["traites"] == 64
    assert gestion_evaluation.etat_de_l_evaluation(calcul) == "en_cours"


def test_le_suivi_d_un_autre_modele_ou_d_une_evaluation_est_ignore(jobs):
    creer_job_cube(jobs, run_id="run2")
    file_jobs.creer_job(jobs, file_jobs.TYPE_EVALUATION, {"run_id": "run1", "etape": "seuil"}, cle="run1/cube")
    assert gestion.lire_inference_cube("run1") is None


def test_arret_demande_puis_calcul_annule(jobs):
    job_id = creer_job_cube(jobs)
    file_jobs.demander_arret(jobs, job_id)
    assert gestion.lire_inference_cube("run1")["arret_demande"] is True

    file_jobs.terminer_job(jobs, job_id, file_jobs.ANNULE)
    calcul = gestion.lire_inference_cube("run1")
    assert gestion_evaluation.etat_de_l_evaluation(calcul) == "arrete"


def test_la_derniere_reussite_ignore_un_calcul_rate_plus_recent(jobs):
    bon = creer_job_cube(jobs, nom_cube="bon_cube")
    file_jobs.terminer_job(jobs, bon, file_jobs.TERMINE)
    rate = creer_job_cube(jobs, nom_cube="mauvais_cube")
    file_jobs.terminer_job(jobs, rate, file_jobs.ERREUR)

    assert gestion.lire_inference_cube("run1")["nom_cube"] == "mauvais_cube"
    assert gestion.lire_derniere_reussite_cube("run1")["nom_cube"] == "bon_cube"


# ---------------------------------------------------------------------------
# Demandes à l'API
# ---------------------------------------------------------------------------

def test_demander_analyse_transmet_a_l_api(monkeypatch):
    recu = []
    monkeypatch.setattr(api_client, "lancer_inference_cube", lambda *arguments: recu.append(arguments) or {"job_id": "j1"})

    assert gestion.demander_analyse("run1", "Avoine", "val", "cube_1", "alice") == {"job_id": "j1"}
    assert recu == [("alice", "run1", "Avoine", "val", "cube_1")]


@pytest.mark.parametrize("arguments", [
    ("", "Avoine", "test", "cube_1"),
    ("run1", "", "test", "cube_1"),
    ("run1", None, "test", "cube_1"),
    ("run1", "Avoine", "autre", "cube_1"),
    ("run1", "Avoine", "test", ""),
    ("run1", "Avoine", "test", None),
])
def test_demander_analyse_refuse_une_demande_invalide(monkeypatch, arguments):
    monkeypatch.setattr(api_client, "lancer_inference_cube", lambda *a: pytest.fail("l'API ne doit pas être appelée"))
    with pytest.raises(ValueError):
        gestion.demander_analyse(*arguments, "alice")


def test_lister_les_cubes(monkeypatch):
    recu = []
    datasets = [{"dataset": "Avoine", "modele": True, "cubes": []}]
    monkeypatch.setattr(
        api_client, "lister_cubes_autorises",
        lambda utilisateur, run_id: recu.append((utilisateur, run_id)) or {"datasets": datasets},
    )
    assert gestion.lister_cubes_disponibles("run1", "alice") == datasets
    assert recu == [("alice", "run1")]
