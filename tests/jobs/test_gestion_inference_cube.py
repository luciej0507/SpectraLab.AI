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


RESULTAT = {
    "nb_patches": 9000, "nb_anormaux_predits": 2088, "seuil": -0.1798,
    "hauteur": 1000, "largeur": 900, "pixels_non_couverts": 0, "avec_masque": True,
    "metriques": {"accuracy": 0.859444, "f1": 0.739872, "precision": 0.861590, "rappel": 0.648288,
                  "auc": 0.926281, "vp": 1799, "fp": 289, "vn": 5936, "fn": 976},
    "duree_secondes": 237.5,
}


# ---------------------------------------------------------------------------
# Clé et calcul en cours
# ---------------------------------------------------------------------------

def test_cle_cube():
    assert gestion.cle_cube("abc") == "abc/cube"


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


@pytest.mark.parametrize("etat_final, statut, attendu", [
    (file_jobs.TERMINE, {"state": "done"}, "termine"),
    (file_jobs.TERMINE, None, "termine"),                       # status.json absent : l'état du job suffit
    (file_jobs.ERREUR, {"state": "error", "message": "Cube introuvable"}, "erreur"),
    (file_jobs.ERREUR, None, "erreur"),                         # le script a planté sans rien écrire
    (file_jobs.INTERROMPU, {"state": "running"}, "erreur"),
])
def test_etats_lisibles(jobs, tmp_path, etat_final, statut, attendu):
    job_id = creer_job_cube(jobs)
    file_jobs.mettre_a_jour(jobs, job_id, dossier=str(tmp_path))
    if statut is not None:
        ecrire_json(tmp_path / "status.json", statut)
    file_jobs.terminer_job(jobs, job_id, etat_final, "Message du job")

    calcul = gestion.lire_inference_cube("run1")
    assert gestion_evaluation.etat_de_l_evaluation(calcul) == attendu


def test_le_message_du_job_complete_une_erreur_sans_message(jobs):
    job_id = creer_job_cube(jobs)
    file_jobs.terminer_job(jobs, job_id, file_jobs.ERREUR, "Le script s'est arrêté (code 1).")
    assert "code 1" in gestion.lire_inference_cube("run1")["statut"]["message"]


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


def test_demander_l_arret_et_lire_la_carte(monkeypatch):
    monkeypatch.setattr(api_client, "arreter_inference_cube", lambda utilisateur, run_id: {"arret_demande": True})
    monkeypatch.setattr(api_client, "lire_carte_cube", lambda utilisateur, run_id: b"png")
    assert gestion.demander_arret_analyse("run1", "alice")["arret_demande"] is True
    assert gestion.lire_carte("run1", "alice") == b"png"


def test_lister_les_cubes(monkeypatch):
    recu = []
    datasets = [{"dataset": "Avoine", "modele": True, "cubes": []}]
    monkeypatch.setattr(
        api_client, "lister_cubes_autorises",
        lambda utilisateur, run_id: recu.append((utilisateur, run_id)) or {"datasets": datasets},
    )
    assert gestion.lister_cubes_disponibles("run1", "alice") == datasets
    assert recu == [("alice", "run1")]


@pytest.mark.parametrize("cube, attendu", [
    ({"nom_cube": "A", "role": "entrainement"}, "A (entraînement)"),
    ({"nom_cube": "A", "role": "validation"}, "A (validation)"),
    ({"nom_cube": "A", "role": "test"}, "A (test)"),
    ({"nom_cube": "A", "role": None}, "A"),           # cube d'un autre dataset
    ({"nom_cube": "A"}, "A"),
])
def test_etiquette_du_cube(cube, attendu):
    assert gestion.etiquette_cube(cube) == attendu


def test_nom_du_dataset_sans_la_racine(monkeypatch):
    monkeypatch.setattr(gestion, "DATASETS_PATH", "/mnt/datasets")
    assert gestion.nom_dataset("/mnt/datasets/alice/Avoine") == "alice/Avoine"
    assert gestion.nom_dataset(None) == "?"


@pytest.mark.parametrize("format_patches, attendu", [
    ("w1_h100_sl1_sc100", "1 ligne sur 100 colonnes"),
    ("w1_h900_sl1_sc900", "1 ligne sur 900 colonnes"),
    ("w2_h50_sl2_sc50", "2 lignes sur 50 colonnes"),
    ("n_importe_quoi", "n_importe_quoi"),
])
def test_decrire_le_format(format_patches, attendu):
    assert gestion.decrire_format(format_patches) == attendu


# ---------------------------------------------------------------------------
# Textes du résultat
# ---------------------------------------------------------------------------

def test_en_pourcentage():
    assert gestion.en_pourcentage(2088, 9000) == "23,2 %"
    assert gestion.en_pourcentage(0, 9000) == "0,0 %"
    assert gestion.en_pourcentage(1, 0) == "-"


def test_lignes_du_resultat():
    lignes = dict(gestion.lignes_resultat_cube(RESULTAT))
    assert lignes["Patches analysés"] == "9000"
    assert lignes["Patches déclarés anormaux"] == "2088 (23,2 %)"
    assert lignes["Seuil"] == "-0.1798"
    assert lignes["Taille du cube"] == "1000 lignes, 900 colonnes"
    assert lignes["Durée du calcul"] == "3 min 57 s"
    assert gestion.lignes_resultat_cube(None) == []


def test_lignes_des_metriques():
    lignes = dict(gestion.lignes_metriques_cube(RESULTAT))
    assert lignes["F1"] == "0.7399"
    assert lignes["AUC"] == "0.9263"
    # Sans masque, ou sans les deux classes : pas de métriques
    assert gestion.lignes_metriques_cube({**RESULTAT, "metriques": None}) == []
    assert gestion.lignes_metriques_cube(None) == []


def test_legende_de_la_carte_avec_masque():
    legende = gestion.legende_carte(True, RESULTAT["metriques"])
    marques = [marque for marque, _, _ in legende]
    assert marques == ["les_deux", "contour", "remplissage", "hachures", "rien"]
    textes = {nom: sens for _, nom, sens in legende}
    assert textes["Bonne détection"].startswith("(bleu dans un contour jaune") and textes["Bonne détection"].endswith(": 1799 patches")
    assert textes["Anomalie manquée"].startswith("(contour jaune sans bleu") and textes["Anomalie manquée"].endswith(": 976 patches")
    assert textes["Fausse alerte"].startswith("(bleu sans contour") and textes["Fausse alerte"].endswith(": 289 patches")


def test_legende_de_la_carte_sans_masque():
    legende = gestion.legende_carte(False)
    assert [marque for marque, _, _ in legende] == ["remplissage", "hachures", "rien"]
    assert all(not sens.endswith(" patches") for _, _, sens in legende)   # pas de nombre sans métriques


def test_chaque_marque_de_la_legende_a_un_dessin():
    """La légende de l'interface sait dessiner toutes les marques annoncées."""
    from ui.inference.analyse_cube import STYLES_VIGNETTE

    for avec_masque in (True, False):
        for marque, _, _ in gestion.legende_carte(avec_masque):
            assert marque in STYLES_VIGNETTE


def test_description_de_la_carte():
    texte = gestion.description_carte("cube_1", RESULTAT)
    assert "cube_1" in texte and "2088" in texte and "9000" in texte and "23,2 %" in texte


def test_nom_du_fichier_de_la_carte():
    assert gestion.nom_fichier_carte("UseCase_1_(Avoine1)_L9_8") == "carte_UseCase_1__Avoine1__L9_8.png"
    assert gestion.nom_fichier_carte("mon cube.v2") == "carte_mon_cube.v2.png"


# ---------------------------------------------------------------------------
# Journal
# ---------------------------------------------------------------------------

def test_lire_le_journal_du_cube(tmp_path):
    (tmp_path / gestion.NOM_JOURNAL_CUBE).write_text("[INFO] Lecture du cube\nbruit de bibliothèque\n[ERREUR] oups\n")
    (tmp_path / "eval.log").write_text("[INFO] journal d'une évaluation\n")

    cube = gestion_evaluation.lire_journal(tmp_path, nom_journal=gestion.NOM_JOURNAL_CUBE)
    assert cube.splitlines() == ["[INFO] Lecture du cube", "[ERREUR] oups"]
    # Sans le paramètre, c'est toujours le journal de l'évaluation
    assert "évaluation" in gestion_evaluation.lire_journal(tmp_path)
