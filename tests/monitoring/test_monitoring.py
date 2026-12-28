"""
tests/monitoring/test_monitoring.py : tests des métriques et des alertes
(modules/monitoring.py).

Aucun serveur n'est nécessaire : MongoDB est remplacé par mongomock, et les
fichiers status.json sont écrits dans un dossier temporaire.
"""

import json
from datetime import timedelta

import mongomock
import pytest

from modules import monitoring
from modules.jobs import creer_job, maintenant, terminer_job


@pytest.fixture
def jobs():
    """Collection "jobs" factice et vide."""
    return mongomock.MongoClient().db.jobs


def calcul(etat="termine", duree_s=60, par_api=True, age_jours=0):
    """Fabrique un calcul, comme ceux renvoyés par lire_calculs."""
    date = maintenant() - timedelta(days=age_jours)
    return {"etat": etat, "duree_s": duree_s, "par_api": par_api, "date": date}


def requete(statut, duree_ms=10):
    """Fabrique une requête du journal."""
    return {"methode": "GET", "route": "/test", "statut": statut, "duree_ms": duree_ms}


def analyses(*taux, run_id="modele1"):
    """Fabrique des analyses de cubes d'un modèle, à partir de leurs taux d'anomalies."""
    return [
        {"run_id": run_id, "taux": t, "cube": f"cube{i}", "dataset": "ble", "date": maintenant()}
        for i, t in enumerate(taux)
    ]


# ---------------------------------------------------------------------------
# Alertes sur les calculs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nb_echecs, alerte_attendue", [(2, False), (3, True)])
def test_alerte_echecs(nb_echecs, alerte_attendue):
    """L'alerte apparaît seulement au-delà de 2 échecs."""
    calculs = [calcul("erreur")] * nb_echecs + [calcul()] * 5
    assert bool(monitoring.alerte_echecs(calculs)) == alerte_attendue


def test_calcul_arrete_par_l_utilisateur_ignore():
    """Un calcul arrêté par l'utilisateur n'est pas un échec."""
    assert monitoring.alerte_echecs([calcul("annule")] * 5) == []


@pytest.mark.parametrize("minutes, par_api, alerte_attendue", [
    (25, True, False),    # durée normale
    (75, True, True),     # calcul de l'API trop long
    (300, False, False),  # un entraînement long est normal
])
def test_alerte_durees(minutes, par_api, alerte_attendue):
    """Seuls les calculs de l'API de plus de 60 minutes déclenchent l'alerte."""
    calculs = [calcul(duree_s=minutes * 60, par_api=par_api)]
    assert bool(monitoring.alerte_durees(calculs)) == alerte_attendue


def test_alerte_ancienne_disparait():
    """Un calcul long fini depuis plus de 7 jours n'est plus signalé."""
    ancien = calcul(duree_s=75 * 60, age_jours=8)
    assert monitoring.alerte_durees([ancien]) == []
    # Mais un calcul encore en cours reste signalé
    en_cours = calcul("en cours", duree_s=8 * 24 * 3600, age_jours=8)
    assert len(monitoring.alerte_durees([en_cours])) == 1


def test_alerte_lue_masquee_puis_reaffichee():
    """Une alerte lue est masquée, jusqu'à ce qu'un nouveau cas se produise."""
    collection = mongomock.MongoClient().db.alertes_lues
    ancienne = monitoring.alerte_durees([calcul(duree_s=75 * 60, age_jours=2)])
    monitoring.marquer_lue(collection, ancienne[0], "admin")
    assert monitoring.alertes_non_lues(ancienne, collection) == []

    nouvelle = monitoring.alerte_durees([calcul(duree_s=75 * 60)])
    assert monitoring.alertes_non_lues(nouvelle, collection) == nouvelle


# ---------------------------------------------------------------------------
# Requêtes de l'API
# ---------------------------------------------------------------------------

def test_resume_separe_les_erreurs_et_les_refus():
    """Les codes 500 sont des erreurs, les codes 400 des refus."""
    resume = monitoring.resumer_requetes(
        [requete(200, 10), requete(403, 20), requete(500, 90), requete(202, 30)]
    )
    assert resume["erreurs"] == 1
    assert resume["refus"] == 1
    assert resume["taux_erreur"] == 0.25
    assert resume["latence_mediane_ms"] == 25
    assert resume["latence_max_ms"] == 90


@pytest.mark.parametrize("nb_erreurs, nb_reussites, alerte_attendue", [
    (5, 5, False),   # trop peu de requêtes pour juger
    (1, 19, False),  # 5 % : à la limite, pas d'alerte
    (2, 18, True),   # 10 % : alerte
])
def test_alerte_erreurs_api(nb_erreurs, nb_reussites, alerte_attendue):
    """L'alerte demande au moins 20 requêtes et plus de 5 % d'erreurs."""
    requetes = [requete(500)] * nb_erreurs + [requete(200)] * nb_reussites
    resume = monitoring.resumer_requetes(requetes)
    assert bool(monitoring.alerte_erreurs_api(resume)) == alerte_attendue


def test_lire_requetes_ne_garde_que_les_dernieres_24_heures():
    """Une requête vieille de deux jours n'est pas comptée."""
    journal = mongomock.MongoClient().db.journal_api
    journal.insert_one({**requete(200), "date": maintenant()})
    journal.insert_one({**requete(500), "date": maintenant() - timedelta(days=2)})
    assert [r["statut"] for r in monitoring.lire_requetes(journal)] == [200]


# ---------------------------------------------------------------------------
# Alerte sur le taux d'anomalies
# ---------------------------------------------------------------------------

def test_alerte_anomalies_taux_inhabituel():
    """Un dernier cube très différent des précédents déclenche une alerte prudente."""
    messages = monitoring.alertes_anomalies(analyses(0.10, 0.11, 0.12, 0.50))
    assert len(messages) == 1
    assert "à vérifier" in messages[0]["titre"]
    assert "cube3" in messages[0]["titre"]


def test_pas_d_alerte_anomalies_si_le_taux_est_proche():
    """Un écart de moins de 15 points est considéré comme normal."""
    assert monitoring.alertes_anomalies(analyses(0.10, 0.11, 0.12, 0.20)) == []


def test_pas_d_alerte_anomalies_sans_assez_de_cubes():
    """Il faut au moins 3 cubes précédents pour comparer."""
    assert monitoring.alertes_anomalies(analyses(0.10, 0.11, 0.90)) == []


def test_alerte_anomalies_modeles_separes():
    """Les cubes d'un modèle ne sont pas comparés à ceux d'un autre."""
    liste = analyses(0.10, 0.11, 0.12) + analyses(0.90, run_id="modele2")
    assert monitoring.alertes_anomalies(liste) == []


def test_alerte_api_arretee():
    """Si l'API ne répond pas, c'est signalé."""
    resume = monitoring.resumer_requetes([])
    messages = monitoring.calculer_alertes([], resume, [], False)
    assert len(messages) == 1
    assert messages[0]["titre"] == "L'API ne répond pas"
    assert monitoring.calculer_alertes([], resume, [], True) == []


# ---------------------------------------------------------------------------
# Lecture des résultats
# ---------------------------------------------------------------------------

def creer_analyse(jobs, dossier, statut):
    """Crée un job d'analyse de cube terminé, avec son fichier status.json."""
    dossier.mkdir()
    (dossier / "status.json").write_text(json.dumps(statut))
    job_id = creer_job(
        jobs, "inference_cube",
        {"run_id": "modele1", "dataset": "/donnees/ble", "split": "test", "nom_cube": "cube1"},
        utilisateur="alice", demarre=True,
    )
    terminer_job(jobs, job_id, "termine")
    jobs.update_one({"_id": job_id}, {"$set": {"dossier": str(dossier)}})


def test_lire_analyses_cubes(jobs, tmp_path):
    """Le taux d'anomalies est calculé à partir de status.json."""
    creer_analyse(jobs, tmp_path / "calcul", {
        "state": "done",
        "resultat": {"nb_patches": 200, "nb_anormaux_predits": 50, "metriques": None},
    })
    analyse = monitoring.lire_analyses_cubes(jobs)[0]
    assert analyse["taux"] == 0.25
    assert analyse["cube"] == "cube1"
    # Sans masque annoté, il n'y a pas de métriques
    assert analyse["f1"] is None


def test_analyse_sans_resultat_ignoree(jobs, tmp_path):
    """Un fichier status.json sans résultat ne fait pas planter la lecture."""
    creer_analyse(jobs, tmp_path / "calcul", {"state": "error"})
    assert monitoring.lire_analyses_cubes(jobs) == []


def test_lire_calculs(jobs):
    """Chaque calcul est lu avec son état, sa durée et son origine."""
    job_id = creer_job(jobs, "evaluation", {}, utilisateur="alice", executeur="api", demarre=True)
    debut = maintenant() - timedelta(minutes=5)
    jobs.update_one({"_id": job_id}, {"$set": {"demarre_le": debut}})

    ligne = monitoring.lire_calculs(jobs)[0]
    assert ligne["etat"] == "en cours"
    assert ligne["par_api"] is True
    # Un calcul en cours : la durée va jusqu'à maintenant (environ 300 secondes)
    assert 299 <= ligne["duree_s"] <= 330


def test_resume_par_route():
    """La route la plus appelée est en premier."""
    autre = {**requete(200), "route": "/autre"}
    lignes = monitoring.resumer_par_route([autre, requete(200), requete(500)])
    assert [ligne["route"] for ligne in lignes] == ["GET /test", "GET /autre"]
    assert lignes[0]["erreurs"] == 1


def test_dernieres_erreurs():
    """Les pannes et les refus sont gardés, la plus récente en premier."""
    ancienne = {**requete(500), "date": maintenant() - timedelta(hours=2)}
    recente = {**requete(503), "date": maintenant()}
    refus = {**requete(403), "date": maintenant()}
    erreurs = monitoring.dernieres_erreurs([ancienne, refus, recente])
    assert [e["statut"] for e in erreurs] == [403, 503, 500]