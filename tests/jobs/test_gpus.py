"""
tests/jobs/test_gpus.py : tests de l'état des GPU (modules/etat_gpus.py) et de
sa publication par le worker.

Aucun vrai nvidia-smi n'est lancé et aucune connexion à MongoDB n'est ouverte :
la commande est remplacée par un faux résultat, et la collection par une
fausse collection mongomock.
"""

import subprocess
from datetime import datetime, timedelta, timezone

import pytest
from pymongo.errors import PyMongoError

import worker
from ui.apprentissage.etape4_lancement import gpu_recommande
from modules import etat_gpus

SORTIE_DEUX_GPU = "0, 12, 2048, 24576, 45\n1, 87, 20480, 24576, 72\n"


@pytest.fixture
def etat(jobs):
    """La collection "etat_worker" factice, dans la même base que "jobs"."""
    return jobs.database[etat_gpus.NOM_COLLECTION_ETAT_WORKER]


# ---------------------------------------------------------------------------
# Lecture de nvidia-smi
# ---------------------------------------------------------------------------

def test_analyser_la_sortie_convertit_les_mo_en_go():
    """Chaque ligne devient un GPU, avec la mémoire en Go et la température en °C."""
    gpus = etat_gpus.analyser_sortie_nvidia_smi(SORTIE_DEUX_GPU)

    assert gpus == [
        {"index": 0, "utilisation": 12, "memoire_utilisee": 2.0,
         "memoire_totale": 24.0, "temperature": 45},
        {"index": 1, "utilisation": 87, "memoire_utilisee": 20.0,
         "memoire_totale": 24.0, "temperature": 72},
    ]


def test_analyser_une_sortie_vide_donne_une_liste_vide():
    """Sans ligne, il n'y a aucun GPU."""
    assert etat_gpus.analyser_sortie_nvidia_smi("") == []
    assert etat_gpus.analyser_sortie_nvidia_smi("\n") == []


def test_analyser_une_ligne_mal_formee_leve_une_erreur():
    """Une ligne incomplète ou illisible n'est pas ignorée en silence."""
    with pytest.raises(ValueError):
        etat_gpus.analyser_sortie_nvidia_smi("0, 12, 2048")
    # Ancien format sans la température : il manque une colonne
    with pytest.raises(ValueError):
        etat_gpus.analyser_sortie_nvidia_smi("0, 12, 2048, 24576")
    with pytest.raises(ValueError):
        etat_gpus.analyser_sortie_nvidia_smi("zero, douze, beaucoup, enormement, chaud")


def test_interroger_gpus_sans_nvidia_smi_renvoie_une_liste_vide(monkeypatch):
    """Sur une machine sans GPU, nvidia-smi n'existe pas : pas d'erreur, juste aucun GPU."""
    def introuvable(commande, **options):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(etat_gpus.subprocess, "run", introuvable)

    assert etat_gpus.interroger_gpus() == []


def test_interroger_gpus_nvidia_smi_en_erreur_ou_trop_lent(monkeypatch):
    """Une erreur ou un délai dépassé donnent aussi une liste vide."""
    def en_erreur(commande, **options):
        raise subprocess.CalledProcessError(9, commande)

    def trop_lent(commande, **options):
        raise subprocess.TimeoutExpired(commande, 5)

    monkeypatch.setattr(etat_gpus.subprocess, "run", en_erreur)
    assert etat_gpus.interroger_gpus() == []

    monkeypatch.setattr(etat_gpus.subprocess, "run", trop_lent)
    assert etat_gpus.interroger_gpus() == []


    
    


# ---------------------------------------------------------------------------
# Publication et lecture
# ---------------------------------------------------------------------------

GPUS = [{"index": 0, "utilisation": 12, "memoire_utilisee": 2.0,
         "memoire_totale": 24.0, "temperature": 45}]


def test_publier_puis_lire_renvoie_les_gpu(etat):
    """Ce que le worker publie est ce que l'application lit."""
    etat_gpus.publier_etat_gpus(etat, GPUS)

    releve = etat_gpus.lire_etat_gpus(etat)

    assert releve["gpus"] == GPUS
    assert releve["worker_actif"] is True
    assert releve["age_secondes"] <= 2


def test_un_releve_trop_ancien_signale_un_worker_arrete(etat):
    """
    Si le worker ne publie plus depuis longtemps, il est considéré arrêté, et
    les GPU connus ne sont plus renvoyés (l'état ne serait plus fiable).
    """
    etat_gpus.publier_etat_gpus(etat, GPUS)
    trop_vieux = datetime.now(timezone.utc) - timedelta(seconds=etat_gpus.DELAI_WORKER_ACTIF + 30)
    etat.update_one({"_id": etat_gpus.ID_DOCUMENT_GPUS}, {"$set": {"maj_le": trop_vieux}})

    releve = etat_gpus.lire_etat_gpus(etat)

    assert releve["worker_actif"] is False
    assert releve["gpus"] == []
    assert releve["age_secondes"] >= etat_gpus.DELAI_WORKER_ACTIF


# ---------------------------------------------------------------------------
# Publication par le worker
# ---------------------------------------------------------------------------

@pytest.fixture
def releves(monkeypatch):
    """
    Remplace nvidia-smi par un faux relevé, compte les appels, et remet à zéro
    la mémoire du dernier relevé du worker (chaque test repart de "jamais").
    """
    compteur = []

    def faux_interroger():
        compteur.append(1)
        return GPUS

    monkeypatch.setattr(worker, "interroger_gpus", faux_interroger)
    monkeypatch.setattr(worker, "_derniere_publication", float("-inf"))
    return compteur


def test_le_worker_ne_publie_pas_plus_d_une_fois_par_intervalle(jobs, releves):
    """Appelée à chaque tour de boucle, la publication n'interroge nvidia-smi qu'à intervalle régulier."""
    worker.publier_gpus_si_necessaire(jobs)
    worker.publier_gpus_si_necessaire(jobs)
    worker.publier_gpus_si_necessaire(jobs)

    assert len(releves) == 1


def test_une_panne_de_mongodb_n_interrompt_pas_le_worker(releves, capsys):
    """Si MongoDB ne répond pas, la publication échoue en silence (un message est affiché)."""
    class CollectionEnPanne:
        @property
        def database(self):
            raise PyMongoError("MongoDB injoignable")

    worker.publier_gpus_si_necessaire(CollectionEnPanne())

    assert "non publié" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Cartes GPU de la page Apprentissage
# ---------------------------------------------------------------------------

def test_le_gpu_recommande_evite_un_gpu_occupe():
    gpus = [
        {"index": 0, "utilisation": 5, "memoire_utilisee": 1.0},
        {"index": 1, "utilisation": 40, "memoire_utilisee": 8.0},
    ]

    assert gpu_recommande(gpus) == 0
    assert gpu_recommande(gpus, occupes={0}) == 1
    # Tous occupés : on recommande quand même le moins chargé
    assert gpu_recommande(gpus, occupes={0, 1}) == 0
