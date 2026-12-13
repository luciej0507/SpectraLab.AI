"""
tests/jobs/test_gestion_evaluation.py : tests de
modules/apprentissage/gestion_evaluation.py (évaluation d'un modèle : demande à
l'API, suivi et liste des modèles).

Aucune connexion réelle à MongoDB : on remplace la collection par la fausse
collection "jobs" (mongomock). Aucun script n'est lancé : ici, on joue le rôle
de l'API en créant les jobs, en changeant leur état et en écrivant status.json
à la main.
"""

from datetime import datetime

import pytest

from modules import jobs as file_jobs
from modules.apprentissage import gestion_evaluation as gestion
from modules.apprentissage.evaluation import evaluer_mlflow
from modules.apprentissage.gestion_entrainement import ecrire_json


@pytest.fixture(autouse=True)
def decor(monkeypatch, jobs):
    """Le module utilise la fausse collection au lieu de MongoDB."""
    monkeypatch.setattr(gestion, "get_jobs_collection", lambda: jobs)


def deposer(run_id, etape):
    """Crée un job d'évaluation "en attente", comme un job laissé par l'ancien worker."""
    parametres = {"run_id": run_id, "etape": etape, "fraction_test": 100}
    return file_jobs.creer_job(
        gestion.get_jobs_collection(), file_jobs.TYPE_EVALUATION, parametres,
        cle=gestion.cle_job(run_id, etape),
    )


def demarrer(jobs):
    """Fait comme le worker : réserve le prochain job (il passe "en cours")."""
    return file_jobs.reserver_prochain_job(jobs)


def ecrire_statut(dossier, **contenu):
    """Écrit le status.json d'une évaluation, comme le fait le script."""
    dossier.mkdir(exist_ok=True)
    ecrire_json(dossier / "status.json", contenu)


# ---------------------------------------------------------------------------
# Lancement
# ---------------------------------------------------------------------------

def test_les_etapes_sont_les_memes_que_dans_le_script():
    """gestion_evaluation et le script evaluer_mlflow.py doivent parler des mêmes étapes."""
    assert gestion.ETAPE_SEUIL == evaluer_mlflow.ETAPE_SEUIL
    assert gestion.ETAPE_TEST == evaluer_mlflow.ETAPE_TEST
    assert gestion.FRACTION_TEST_PAR_DEFAUT == evaluer_mlflow.FRACTION_TEST_PAR_DEFAUT


# ---------------------------------------------------------------------------
# Suivi
# ---------------------------------------------------------------------------

def test_lire_evaluation_sans_job_renvoie_none():
    """Une étape jamais lancée n'a pas de suivi."""
    assert gestion.lire_evaluation("run1", "seuil") is None
    assert gestion.lire_derniere_reussite("run1", "seuil") is None


def test_une_evaluation_en_attente(jobs):
    """Tant que le worker n'a pas démarré le job, l'état est "en_attente"."""
    deposer("run1", "seuil")

    evaluation = gestion.lire_evaluation("run1", "seuil")

    assert evaluation["en_attente"] is True
    assert evaluation["vivant"] is True
    assert evaluation["dossier"] is None
    assert gestion.etat_de_l_evaluation(evaluation) == "en_attente"


def test_une_evaluation_qui_demarre_puis_tourne(jobs, tmp_path):
    """L'état suit status.json : "starting" donne "demarrage", "running" donne "en_cours"."""
    deposer("run1", "seuil")
    demarrer(jobs)
    dossier = tmp_path / "20261202_100000_seuil"
    file_jobs.mettre_a_jour(jobs, jobs.find_one({})["_id"], dossier=str(dossier))

    ecrire_statut(dossier, state="starting")
    assert gestion.etat_de_l_evaluation(gestion.lire_evaluation("run1", "seuil")) == "demarrage"

    ecrire_statut(dossier, state="running", traites=1280, total=5000)
    evaluation = gestion.lire_evaluation("run1", "seuil")
    assert gestion.etat_de_l_evaluation(evaluation) == "en_cours"
    assert evaluation["statut"]["traites"] == 1280


def test_une_evaluation_terminee_donne_son_resultat(jobs, tmp_path):
    """Une fois terminée, le résultat du script est dans le statut."""
    job_id = deposer("run1", "seuil")
    demarrer(jobs)
    dossier = tmp_path / "eval"
    ecrire_statut(dossier, state="done", resultat={"seuil": -0.42, "f1": 0.8})
    file_jobs.mettre_a_jour(jobs, job_id, dossier=str(dossier))
    file_jobs.terminer_job(jobs, job_id, file_jobs.TERMINE)

    evaluation = gestion.lire_evaluation("run1", "seuil")

    assert gestion.etat_de_l_evaluation(evaluation) == "termine"
    assert evaluation["statut"]["resultat"]["seuil"] == -0.42


def test_une_evaluation_en_erreur_garde_le_message_du_script(jobs, tmp_path):
    """Le message écrit par le script (par exemple "seuil pas calculé") est conservé."""
    job_id = deposer("run1", "test")
    demarrer(jobs)
    dossier = tmp_path / "eval"
    ecrire_statut(dossier, state="error", message="Le seuil de ce modèle n'est pas encore calculé")
    file_jobs.mettre_a_jour(jobs, job_id, dossier=str(dossier))
    file_jobs.terminer_job(jobs, job_id, file_jobs.ERREUR, "Le script s'est arrêté (code 1)")

    evaluation = gestion.lire_evaluation("run1", "test")

    assert gestion.etat_de_l_evaluation(evaluation) == "erreur"
    assert "seuil" in evaluation["statut"]["message"]


def test_un_plantage_sans_status_donne_le_message_du_job(jobs):
    """Si le script a disparu sans rien écrire, le message du worker est utilisé."""
    job_id = deposer("run1", "seuil")
    demarrer(jobs)
    file_jobs.terminer_job(jobs, job_id, file_jobs.ERREUR, "Le script s'est arrêté (code 137)")

    evaluation = gestion.lire_evaluation("run1", "seuil")

    assert gestion.etat_de_l_evaluation(evaluation) == "erreur"
    assert "137" in evaluation["statut"]["message"]


def test_une_evaluation_annulee_est_arretee(jobs):
    """Une évaluation annulée a l'état "arrete"."""
    job_id = deposer("run1", "seuil")
    file_jobs.terminer_job(jobs, job_id, file_jobs.ANNULE)

    evaluation = gestion.lire_evaluation("run1", "seuil")
    assert evaluation["etat_job"] == file_jobs.ANNULE
    assert gestion.etat_de_l_evaluation(evaluation) == "arrete"


def test_un_arret_demande_pendant_le_calcul(jobs):
    """Pendant le calcul, l'arrêt demandé est noté ; l'API arrêtera le script."""
    job_id = deposer("run1", "seuil")
    demarrer(jobs)
    file_jobs.demander_arret(jobs, job_id)

    evaluation = gestion.lire_evaluation("run1", "seuil")
    assert evaluation["arret_demande"] is True
    assert evaluation["vivant"] is True


def test_la_derniere_reussite_survit_a_un_nouvel_echec(jobs, tmp_path):
    """Si un nouveau calcul échoue, le dernier bon résultat reste disponible."""
    # Un premier calcul réussi
    premier = deposer("run1", "seuil")
    demarrer(jobs)
    dossier = tmp_path / "bon"
    ecrire_statut(dossier, state="done", resultat={"seuil": -0.42})
    file_jobs.mettre_a_jour(jobs, premier, dossier=str(dossier))
    file_jobs.terminer_job(jobs, premier, file_jobs.TERMINE)

    # Un second calcul qui échoue
    second = deposer("run1", "seuil")
    demarrer(jobs)
    file_jobs.terminer_job(jobs, second, file_jobs.ERREUR, "plus de mémoire GPU")

    assert gestion.lire_evaluation("run1", "seuil")["job_id"] == second
    reussite = gestion.lire_derniere_reussite("run1", "seuil")
    assert reussite["job_id"] == premier
    assert reussite["statut"]["resultat"]["seuil"] == -0.42


# ---------------------------------------------------------------------------
# Journal
# ---------------------------------------------------------------------------

def test_lire_journal_vue_epuree_et_brute(tmp_path):
    """La vue épurée ne garde que les lignes du script ; la vue brute garde tout."""
    (tmp_path / "eval.log").write_text(
        "UserWarning: quelque chose d'inutile\n"
        "[11:00:00] [INFO] Chargement du modèle du run run1\n"
        "Traceback (most recent call last):\n"
        "[11:00:05] [ERREUR] ValueError : seuil absent\n"
    )

    epure = gestion.lire_journal(tmp_path)
    assert epure.splitlines() == [
        "[11:00:00] [INFO] Chargement du modèle du run run1",
        "[11:00:05] [ERREUR] ValueError : seuil absent",
    ]
    assert "Traceback" in gestion.lire_journal(tmp_path, brut=True)


def test_lire_journal_sans_dossier_ou_sans_fichier(tmp_path):
    """Pas de dossier (job pas démarré) ou pas de journal : texte vide, sans erreur."""
    assert gestion.lire_journal(None) == ""
    assert gestion.lire_journal(tmp_path) == ""


def test_lire_journal_garde_les_dernieres_lignes(tmp_path):
    """Seul le nombre de lignes demandé est renvoyé, les plus récentes."""
    lignes = [f"[10:00:{i:02d}] [INFO] ligne {i}" for i in range(30)]
    (tmp_path / "eval.log").write_text("\n".join(lignes))

    resultat = gestion.lire_journal(tmp_path, nb_lignes=3).splitlines()

    assert resultat == lignes[-3:]


# ---------------------------------------------------------------------------
# Modèles à évaluer
# ---------------------------------------------------------------------------

def entrainement(jobs, tmp_path, nom, utilisateur="alice", etat=file_jobs.TERMINE, run_id="run-a",
                 statut=None, modele="Fastflow", dataset="/data/avoine"):
    """
    Crée un entraînement dans l'état voulu, avec son dossier et son status.json.

    statut : contenu de status.json (None : un entraînement fini, avec un run MLflow)
    """
    config = {
        "dataset": dataset, "modele": modele, "format_patches": "w1_h100_sl1_sc80",
        "fraction_csv": 40, "split": "train", "parametres_generaux": {"validation": False},
    }
    job_id = file_jobs.creer_job(
        jobs, file_jobs.TYPE_ENTRAINEMENT, {"dataset": dataset, "config": config},
        utilisateur=utilisateur, gpu=0,
    )
    dossier = tmp_path / nom
    if statut is None:
        statut = {"state": "done", "run_id": run_id, "experiment_id": "1", "epoch": 5}
    if statut is not False:
        ecrire_statut(dossier, **statut)
        ecrire_json(dossier / "config.json", config)
    file_jobs.mettre_a_jour(jobs, job_id, dossier=str(dossier), demarre_le=datetime(2026, 12, 2, 9, 30))
    file_jobs.terminer_job(jobs, job_id, etat)
    return job_id


def test_lister_modeles_renvoie_les_entrainements_termines(jobs, tmp_path):
    """Un entraînement terminé est proposé, avec ce qu'il faut pour l'afficher."""
    job_id = entrainement(jobs, tmp_path, "run_a", run_id="abc123")

    modeles = gestion.lister_modeles("alice")

    assert len(modeles) == 1
    assert modeles[0]["run_id"] == "abc123"
    assert modeles[0]["job_id"] == job_id
    assert modeles[0]["modele"] == "Fastflow"
    assert modeles[0]["dataset"] == "avoine"
    assert modeles[0]["format_patches"] == "w1_h100_sl1_sc80"
    assert modeles[0]["fraction_csv"] == 40
    assert modeles[0]["termine"] is True


def test_lister_modeles_ne_montre_que_ceux_de_l_utilisateur(jobs, tmp_path):
    """Comme sur la page d'accueil, on ne voit jamais les modèles des autres."""
    entrainement(jobs, tmp_path, "run_a", utilisateur="alice", run_id="a")
    entrainement(jobs, tmp_path, "run_b", utilisateur="bob", run_id="b")

    assert [m["run_id"] for m in gestion.lister_modeles("alice")] == ["a"]
    assert [m["run_id"] for m in gestion.lister_modeles("bob")] == ["b"]
    assert gestion.lister_modeles(None) == []
    assert gestion.lister_modeles("") == []


def test_lister_modeles_du_plus_recent_au_plus_ancien(jobs, tmp_path):
    """Le dernier entraînement est en tête de liste."""
    entrainement(jobs, tmp_path, "run_a", run_id="ancien")
    entrainement(jobs, tmp_path, "run_b", run_id="recent")

    assert [m["run_id"] for m in gestion.lister_modeles("alice")] == ["recent", "ancien"]


def test_lister_modeles_ignore_ce_qui_n_est_pas_evaluable(jobs, tmp_path):
    """En erreur, en cours, sans run MLflow ou arrêté trop tôt : rien à évaluer."""
    # En erreur
    entrainement(jobs, tmp_path, "run_err", etat=file_jobs.ERREUR, run_id="erreur")
    # En cours
    en_cours = entrainement(jobs, tmp_path, "run_cours", run_id="en-cours")
    jobs.update_one({"_id": en_cours}, {"$set": {"etat": file_jobs.EN_COURS}})
    # Terminé mais sans run_id dans status.json
    entrainement(jobs, tmp_path, "run_sans_id", statut={"state": "done", "epoch": 5})
    # Arrêté avant la fin de la première époque : pas encore de modèle
    entrainement(
        jobs, tmp_path, "run_tot", etat=file_jobs.ANNULE,
        statut={"state": "running", "run_id": "trop-tot", "epoch": 0},
    )
    # Annulé avant de démarrer : pas de dossier du tout
    entrainement(jobs, tmp_path, "run_jamais", etat=file_jobs.ANNULE, statut=False)
    # Un job d'un autre type
    file_jobs.creer_job(jobs, file_jobs.TYPE_PATCHING, {}, utilisateur="alice")

    assert gestion.lister_modeles("alice") == []


def test_lister_modeles_inclut_un_entrainement_arrete_apres_une_epoque(jobs, tmp_path):
    """Un entraînement arrêté à la main est proposé : son meilleur modèle est déjà dans MLflow."""
    entrainement(
        jobs, tmp_path, "run_arrete", etat=file_jobs.ANNULE,
        statut={"state": "running", "run_id": "arrete-1", "epoch": 3},
    )

    modeles = gestion.lister_modeles("alice")

    assert [m["run_id"] for m in modeles] == ["arrete-1"]
    assert modeles[0]["termine"] is False


def test_libelle_modele(jobs, tmp_path):
    """Le texte de la liste de choix donne la date, le modèle, le dataset, le format et la fraction."""
    entrainement(jobs, tmp_path, "run_a")
    entrainement(
        jobs, tmp_path, "run_b", run_id="b", etat=file_jobs.ANNULE,
        statut={"state": "running", "run_id": "b", "epoch": 2},
    )

    arrete, termine = gestion.lister_modeles("alice")

    # 09:30 en UTC, soit 10:30 à Paris en décembre
    assert gestion.libelle_modele(termine) == (
        "02/12/2026 10:30 | Fastflow | avoine | w1_h100_sl1_sc80 | 40 %"
    )
    assert gestion.libelle_modele(arrete).endswith("| 40 % (arrêté)")


# ---------------------------------------------------------------------------
# Affichage des résultats
# ---------------------------------------------------------------------------

def test_lister_modeles_donne_l_experience_mlflow(jobs, tmp_path):
    """L'identifiant de l'expérience sert à construire le lien vers le run."""
    entrainement(jobs, tmp_path, "run_a", run_id="abc")

    assert gestion.lister_modeles("alice")[0]["experiment_id"] == "1"


def test_lignes_resultat_du_seuil():
    """Le résultat du seuil est mis en forme avec 4 décimales."""
    resultat = {"seuil": -0.42, "f1": 0.8, "precision": 0.75, "rappel": 0.85,
                "auc": 0.9, "degenere": False, "nb_patches": 1200}

    lignes = dict(gestion.lignes_resultat("seuil", resultat))

    assert lignes["Seuil"] == "-0.4200"
    assert lignes["F1"] == "0.8000"
    assert lignes["AUC (val)"] == "0.9000"
    assert lignes["Patches évalués"] == "1200"


def test_lignes_resultat_du_test():
    """Le résultat du test contient l'accuracy et l'AUC du test."""
    resultat = {"seuil": -0.42, "accuracy": 0.91, "f1": 0.8, "precision": 0.75,
                "rappel": 0.85, "auc": 0.95, "vp": 10, "fp": 2, "vn": 30, "fn": 3,
                "nb_patches": 45}

    lignes = dict(gestion.lignes_resultat("test", resultat))

    assert lignes["Accuracy"] == "0.9100"
    assert lignes["AUC (test)"] == "0.9500"
    assert lignes["Patches évalués"] == "45"


def test_lignes_resultat_vide():
    """Sans résultat, il n'y a rien à afficher."""
    assert gestion.lignes_resultat("seuil", None) == []
    assert gestion.lignes_resultat("test", {}) == []


def test_demander_calcul_passe_par_l_api(monkeypatch):
    """Streamlit ne dépose plus de job : il demande le calcul à l'API."""
    appels = []
    monkeypatch.setattr(
        gestion.api_client, "lancer_evaluation",
        lambda utilisateur, run_id, etape, fraction: appels.append((utilisateur, run_id, etape, fraction)) or {},
    )
    gestion.demander_calcul("run1", "test", "alice", fraction_test=40)
    assert appels == [("alice", "run1", "test", 40)]


@pytest.mark.parametrize("run_id, etape, fraction", [("", "seuil", 100), ("run1", "autre", 100), ("run1", "test", 55)])
def test_demander_calcul_refuse_une_demande_invalide(run_id, etape, fraction):
    with pytest.raises(ValueError):
        gestion.demander_calcul(run_id, etape, "alice", fraction_test=fraction)


def test_demander_arret_calcul(monkeypatch):
    appels = []
    monkeypatch.setattr(
        gestion.api_client, "arreter_evaluation",
        lambda utilisateur, run_id, etape: appels.append((utilisateur, run_id, etape)) or {},
    )
    gestion.demander_arret_calcul("run1", "seuil", "alice")
    assert appels == [("alice", "run1", "seuil")]

