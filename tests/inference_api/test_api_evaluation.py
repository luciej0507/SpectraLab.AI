"""
tests/inference_api/test_api_evaluation.py : tests des routes de calcul de l'API
(lancer, arrêter, figure). Aucun calcul n'est lancé : les fonctions qui font le
vrai travail sont remplacées par de faux résultats.
"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api.auth import creer_token
from api.calculs import CalculEnCours
from api.crud import modeles
from api.main import app
from modules.apprentissage.evaluation import mlflow_run, scores

client = TestClient(app)


def faux_run(monkeypatch, parametres):
    """Remplace le run MLflow par un faux run qui a ces paramètres."""
    run = SimpleNamespace(data=SimpleNamespace(params=parametres))
    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: run)


@pytest.fixture(autouse=True)
def preparer(monkeypatch, tmp_path):
    monkeypatch.setenv("JWT_SECRET", "cle_de_test_assez_longue_pour_hs256_32_octets")
    monkeypatch.setattr(modeles, "verifier_proprietaire", lambda run_id, utilisateur: None)
    # Par défaut : le dataset du modèle est autorisé pour l'utilisateur
    dataset = str(tmp_path / "dataset_a")
    monkeypatch.setattr(scores, "DATASETS_PATH", str(tmp_path))
    faux_run(monkeypatch, {"dataset": dataset})
    monkeypatch.setattr(modeles, "chemins_datasets_autorises", lambda utilisateur: {"dataset_a": dataset})


@pytest.fixture
def entete():
    return {"Authorization": f"Bearer {creer_token('alice')}"}


def test_lancer_repond_202(monkeypatch, entete):
    recu = {}
    monkeypatch.setattr(
        modeles.calculs, "lancer_calcul",
        lambda run_id, etape, fraction, utilisateur: recu.update(
            run_id=run_id, etape=etape, fraction=fraction, utilisateur=utilisateur) or "j1",
    )
    monkeypatch.setattr(mlflow_run, "lire_seuil_stocke", lambda run_id: {"seuil": 1.0})

    reponse = client.post("/evaluation/abc/test", json={"fraction_test": 40}, headers=entete)

    assert reponse.status_code == 202
    assert reponse.json()["job_id"] == "j1"
    assert recu == {"run_id": "abc", "etape": "test", "fraction": 40, "utilisateur": "alice"}


def test_lancer_sans_corps_prend_100(monkeypatch, entete):
    recu = {}
    monkeypatch.setattr(
        modeles.calculs, "lancer_calcul",
        lambda run_id, etape, fraction, utilisateur: recu.update(fraction=fraction) or "j1",
    )
    assert client.post("/evaluation/abc/seuil", headers=entete).status_code == 202
    assert recu["fraction"] == 100


def test_lancer_sans_jeton():
    assert client.post("/evaluation/abc/seuil").status_code == 401


def test_lancer_le_test_sans_seuil_donne_422(monkeypatch, entete):
    monkeypatch.setattr(mlflow_run, "lire_seuil_stocke", lambda run_id: None)
    reponse = client.post("/evaluation/abc/test", headers=entete)
    assert reponse.status_code == 422
    assert "seuil" in reponse.json()["detail"]


def test_lancer_calcul_deja_en_cours_donne_409(monkeypatch, entete):
    def occupe(*arguments):
        raise CalculEnCours("Un calcul est déjà en cours.")

    monkeypatch.setattr(modeles.calculs, "lancer_calcul", occupe)
    assert client.post("/evaluation/abc/seuil", headers=entete).status_code == 409


def test_lancer_etape_inconnue_donne_422(entete):
    assert client.post("/evaluation/abc/autre", headers=entete).status_code == 422


def test_lancer_modele_d_un_autre_utilisateur_donne_403(monkeypatch, entete):
    def refuse(run_id, utilisateur):
        raise PermissionError("Ce modèle appartient à un autre utilisateur.")

    monkeypatch.setattr(modeles, "verifier_proprietaire", refuse)
    assert client.post("/evaluation/abc/seuil", headers=entete).status_code == 403


def verifier_refus(monkeypatch, entete, etape):
    """Lance l'étape et vérifie : réponse 403, message clair et aucun calcul lancé."""
    lances = []
    monkeypatch.setattr(modeles.calculs, "lancer_calcul", lambda *arguments: lances.append(arguments))

    reponse = client.post(f"/evaluation/abc/{etape}", headers=entete)

    assert reponse.status_code == 403
    assert "plus accès au dataset" in reponse.json()["detail"]
    assert lances == []


@pytest.mark.parametrize("etape", ["seuil", "test"])
def test_lancer_apres_retrait_de_l_acces_au_dataset_donne_403(monkeypatch, entete, etape):
    monkeypatch.setattr(modeles, "chemins_datasets_autorises", lambda utilisateur: {})
    verifier_refus(monkeypatch, entete, etape)


def test_lancer_avec_seulement_un_autre_dataset_autorise_donne_403(monkeypatch, entete, tmp_path):
    autre = str(tmp_path / "dataset_b")
    monkeypatch.setattr(modeles, "chemins_datasets_autorises", lambda utilisateur: {"dataset_b": autre})
    verifier_refus(monkeypatch, entete, "seuil")


def test_lancer_un_modele_sans_dataset_donne_403(monkeypatch, entete):
    faux_run(monkeypatch, {})
    verifier_refus(monkeypatch, entete, "seuil")


def test_lancer_avec_un_dataset_hors_du_dossier_donne_403(monkeypatch, entete):
    faux_run(monkeypatch, {"dataset": "/etc"})
    verifier_refus(monkeypatch, entete, "seuil")


def test_arreter(monkeypatch, entete):
    monkeypatch.setattr(modeles.calculs, "arreter_calcul", lambda run_id, etape: True)
    reponse = client.post("/evaluation/abc/seuil/arreter", headers=entete)
    assert reponse.status_code == 200
    assert reponse.json()["arret_demande"] is True


def test_arreter_sans_calcul_donne_404(monkeypatch, entete):
    monkeypatch.setattr(modeles.calculs, "arreter_calcul", lambda run_id, etape: False)
    assert client.post("/evaluation/abc/seuil/arreter", headers=entete).status_code == 404


def test_figure(monkeypatch, entete):
    monkeypatch.setattr(mlflow_run, "lire_figure", lambda run_id, etape: b"png")
    reponse = client.get("/evaluation/abc/figure/test", headers=entete)
    assert reponse.status_code == 200
    assert reponse.headers["content-type"] == "image/png"
    assert reponse.content == b"png"


def test_figure_introuvable_ne_donne_aucun_detail_interne(monkeypatch, entete):
    def absente(run_id, etape):
        raise FileNotFoundError("/chemin/secret/du/serveur")

    monkeypatch.setattr(mlflow_run, "lire_figure", absente)
    reponse = client.get("/evaluation/abc/figure/seuil", headers=entete)
    assert reponse.status_code == 404
    assert "secret" not in reponse.text
