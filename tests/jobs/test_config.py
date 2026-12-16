"""
tests/jobs/test_config.py : tests de modules/config.py et de son usage.

Le module config lit ses valeurs au moment de l'import. Pour tester
plusieurs valeurs de .env sans toucher au vrai module, on le charge à
chaque fois sous un autre nom (voir charger_config).
"""

import importlib.util

import pytest

from modules import config
from modules.apprentissage import etape_lancement_suivi, gestion_entrainement

# Variables lues par modules/config.py
VARIABLES = (
    "DOSSIER_DONNEES_APP",
    "MLFLOW_URL_INTERNE",
    "MLFLOW_URL_PUBLIQUE",
    "MLFLOW_DEMARRAGE_AUTO",
)


@pytest.fixture
def charger_config(monkeypatch):
    """
    Fournit une fonction qui charge une copie neuve de modules/config.py.

    Le vrai fichier .env est ignoré (load_dotenv ne fait rien) et les
    variables du test sont retirées de l'environnement avant chaque
    chargement : seules celles passées en paramètre existent.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: None)

    def _charger(**valeurs):
        for nom in VARIABLES:
            monkeypatch.delenv(nom, raising=False)
        for nom, valeur in valeurs.items():
            monkeypatch.setenv(nom, valeur)
        spec = importlib.util.spec_from_file_location("config_de_test", config.__file__)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return _charger


# ------------------------------------------------------------ valeurs par défaut


def test_racine_du_projet_contient_worker_py():
    assert (config.RACINE_PROJET / "worker.py").is_file()


# ---------------------------------------------------------- usage dans l'appli


def test_le_lien_mlflow_utilise_l_adresse_publique(monkeypatch):
    monkeypatch.setattr(etape_lancement_suivi, "MLFLOW_URL_PUBLIQUE", "http://serveur-ecole:5000")
    statut = {"run_id": "abc", "experiment_id": "7"}
    assert etape_lancement_suivi.url_mlflow(statut) == (
        "http://serveur-ecole:5000/#/experiments/7/runs/abc"
    )


def test_les_dossiers_de_travail_sont_sous_le_dossier_de_donnees():
    assert gestion_entrainement.DOSSIER_ENTRAINEMENTS == config.DOSSIER_DONNEES_APP / "entrainements"
    assert gestion_entrainement.DOSSIER_RUNS == gestion_entrainement.DOSSIER_ENTRAINEMENTS / "runs"
