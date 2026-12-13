"""
tests/inference_api/test_api_inference_cube.py : tests des routes d'analyse d'un
cube (lancer, arrêter, carte) et de la vérification du cube.

Aucun calcul n'est lancé : les fonctions qui font le vrai travail sont
remplacées par de faux résultats.
"""

import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.auth import creer_token
from api.calculs import CalculEnCours
from api.crud import modeles
from api.main import app
from modules.apprentissage.evaluation import mlflow_run

client = TestClient(app)

# La vraie fonction, gardée avant que la fixture "preparer" ne la remplace
verifier_cube_reelle = modeles.verifier_cube

DEMANDE = {"dataset": "Avoine", "split": "test", "nom_cube": "UseCase_1_(Avoine1)_Anomaly_Easy_L9_8"}


@pytest.fixture(autouse=True)
def preparer(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "cle_de_test_assez_longue_pour_hs256_32_octets")
    monkeypatch.setattr(modeles, "verifier_proprietaire", lambda run_id, utilisateur: None)
    monkeypatch.setattr(mlflow_run, "lire_seuil_stocke", lambda run_id: {"seuil": 1.0})
    monkeypatch.setattr(modeles, "verifier_cube", lambda utilisateur, dataset, split, nom_cube: "/datasets/Avoine")


@pytest.fixture
def entete():
    return {"Authorization": f"Bearer {creer_token('alice')}"}


# ---------------------------------------------------------------------------
# Lancer
# ---------------------------------------------------------------------------

def test_lancer_repond_202(monkeypatch, entete):
    recu = {}
    monkeypatch.setattr(
        modeles.calculs, "lancer_inference_cube",
        lambda run_id, dataset, split, nom_cube, utilisateur: recu.update(
            run_id=run_id, dataset=dataset, split=split, nom_cube=nom_cube, utilisateur=utilisateur) or "j1",
    )

    reponse = client.post("/inference/cube/abc", json=DEMANDE, headers=entete)

    assert reponse.status_code == 202
    assert reponse.json() == {"job_id": "j1", "run_id": "abc", **DEMANDE}
    # Le dataset transmis au calcul est le chemin complet trouvé par la vérification, pas le nom donné
    assert recu == {
        "run_id": "abc", "dataset": "/datasets/Avoine", "split": "test",
        "nom_cube": DEMANDE["nom_cube"], "utilisateur": "alice",
    }


def test_lancer_prend_le_split_test_par_defaut(monkeypatch, entete):
    recu = {}
    monkeypatch.setattr(
        modeles.calculs, "lancer_inference_cube",
        lambda run_id, dataset, split, nom_cube, utilisateur: recu.update(split=split) or "j1",
    )
    corps = {"dataset": "Avoine", "nom_cube": "cube"}
    assert client.post("/inference/cube/abc", json=corps, headers=entete).status_code == 202
    assert recu["split"] == "test"


def test_lancer_sans_jeton():
    assert client.post("/inference/cube/abc", json=DEMANDE).status_code == 401


def test_lancer_dataset_non_autorise_donne_403(monkeypatch, entete):
    def refuse(utilisateur, dataset, split, nom_cube):
        raise PermissionError("Ce dataset n'est pas autorisé pour cet utilisateur.")

    lances = []
    monkeypatch.setattr(modeles, "verifier_cube", refuse)
    monkeypatch.setattr(modeles.calculs, "lancer_inference_cube", lambda *arguments: lances.append(1))
    assert client.post("/inference/cube/abc", json=DEMANDE, headers=entete).status_code == 403
    assert lances == []


def test_lancer_modele_d_un_autre_utilisateur_donne_403(monkeypatch, entete):
    def refuse(run_id, utilisateur):
        raise PermissionError("Ce modèle appartient à un autre utilisateur.")

    monkeypatch.setattr(modeles, "verifier_proprietaire", refuse)
    assert client.post("/inference/cube/abc", json=DEMANDE, headers=entete).status_code == 403


def test_lancer_sans_seuil_donne_422(monkeypatch, entete):
    monkeypatch.setattr(mlflow_run, "lire_seuil_stocke", lambda run_id: None)
    reponse = client.post("/inference/cube/abc", json=DEMANDE, headers=entete)
    assert reponse.status_code == 422
    assert "seuil" in reponse.json()["detail"]


def test_lancer_calcul_deja_en_cours_donne_409(monkeypatch, entete):
    def occupe(*arguments):
        raise CalculEnCours("Un calcul est déjà en cours.")

    monkeypatch.setattr(modeles.calculs, "lancer_inference_cube", occupe)
    assert client.post("/inference/cube/abc", json=DEMANDE, headers=entete).status_code == 409


def test_lancer_cube_introuvable_ne_donne_aucun_detail_interne(monkeypatch, entete):
    def absent(utilisateur, dataset, split, nom_cube):
        raise FileNotFoundError("/chemin/secret/du/serveur")

    monkeypatch.setattr(modeles, "verifier_cube", absent)
    reponse = client.post("/inference/cube/abc", json=DEMANDE, headers=entete)
    assert reponse.status_code == 404
    assert "secret" not in reponse.text


@pytest.mark.parametrize("corps", [
    {"dataset": "Avoine", "split": "autre", "nom_cube": "cube"},      # split inconnu
    {"dataset": "Avoine", "split": "test"},                           # cube absent
    {"split": "test", "nom_cube": "cube"},                            # dataset absent
    {"dataset": "", "split": "test", "nom_cube": "cube"},             # dataset vide
    {"dataset": "../secret", "split": "test", "nom_cube": "cube"},    # remontée de dossier
    {"dataset": "x" * 301, "split": "test", "nom_cube": "cube"},      # dataset trop long
    {"dataset": "Avoine", "split": "test", "nom_cube": ""},           # cube vide
    {"dataset": "Avoine", "split": "test", "nom_cube": "../secret"},  # remontée de dossier
    {"dataset": "Avoine", "split": "test", "nom_cube": "a..b"},       # deux points de suite
    {"dataset": "Avoine", "split": "test", "nom_cube": "dossier/cube"},   # chemin
    {"dataset": "Avoine", "split": "test", "nom_cube": "cube\\autre"},    # chemin Windows
    {"dataset": "Avoine", "split": "test", "nom_cube": "x" * 201},        # trop long
])
def test_lancer_refuse_une_demande_incorrecte(entete, corps):
    assert client.post("/inference/cube/abc", json=corps, headers=entete).status_code == 422


# ---------------------------------------------------------------------------
# Liste des cubes
# ---------------------------------------------------------------------------

def test_lister_les_cubes(monkeypatch, entete):
    recu = []
    datasets = [{"dataset": "Avoine", "modele": True, "cubes": [{"split": "test", "nom_cube": "c1", "role": "test"}]}]
    monkeypatch.setattr(
        modeles, "lister_cubes_autorises",
        lambda run_id, utilisateur: recu.append((run_id, utilisateur)) or datasets,
    )
    reponse = client.get("/inference/cube/abc/cubes", headers=entete)
    assert reponse.status_code == 200
    assert reponse.json() == {"run_id": "abc", "datasets": datasets}
    assert recu == [("abc", "alice")]


def test_lister_les_cubes_sans_jeton():
    assert client.get("/inference/cube/abc/cubes").status_code == 401


def test_lister_les_cubes_d_un_modele_d_un_autre_utilisateur_donne_403(monkeypatch, entete):
    def refuse(run_id, utilisateur):
        raise PermissionError("Ce modèle appartient à un autre utilisateur.")

    monkeypatch.setattr(modeles, "verifier_proprietaire", refuse)
    assert client.get("/inference/cube/abc/cubes", headers=entete).status_code == 403


def test_lister_les_cubes_introuvable_ne_donne_aucun_detail_interne(monkeypatch, entete):
    def absent(run_id, utilisateur):
        raise FileNotFoundError("/chemin/secret/du/serveur")

    monkeypatch.setattr(modeles, "lister_cubes_autorises", absent)
    reponse = client.get("/inference/cube/abc/cubes", headers=entete)
    assert reponse.status_code == 404
    assert "secret" not in reponse.text


# ---------------------------------------------------------------------------
# Arrêter
# ---------------------------------------------------------------------------

def test_arreter(monkeypatch, entete):
    monkeypatch.setattr(modeles.calculs, "arreter_inference_cube", lambda run_id: True)
    reponse = client.post("/inference/cube/abc/arreter", headers=entete)
    assert reponse.status_code == 200
    assert reponse.json()["arret_demande"] is True


def test_arreter_sans_calcul_donne_404(monkeypatch, entete):
    monkeypatch.setattr(modeles.calculs, "arreter_inference_cube", lambda run_id: False)
    assert client.post("/inference/cube/abc/arreter", headers=entete).status_code == 404


def test_arreter_modele_d_un_autre_utilisateur_donne_403(monkeypatch, entete):
    def refuse(run_id, utilisateur):
        raise PermissionError("Ce modèle appartient à un autre utilisateur.")

    monkeypatch.setattr(modeles, "verifier_proprietaire", refuse)
    assert client.post("/inference/cube/abc/arreter", headers=entete).status_code == 403


# ---------------------------------------------------------------------------
# Carte
# ---------------------------------------------------------------------------

def test_carte(monkeypatch, entete):
    monkeypatch.setattr(modeles.calculs, "lire_carte_cube", lambda run_id: b"png")
    reponse = client.get("/inference/cube/abc/carte", headers=entete)
    assert reponse.status_code == 200
    assert reponse.headers["content-type"] == "image/png"
    assert reponse.content == b"png"


def test_carte_introuvable_ne_donne_aucun_detail_interne(monkeypatch, entete):
    def absente(run_id):
        raise FileNotFoundError("/chemin/secret/du/serveur")

    monkeypatch.setattr(modeles.calculs, "lire_carte_cube", absente)
    reponse = client.get("/inference/cube/abc/carte", headers=entete)
    assert reponse.status_code == 404
    assert "secret" not in reponse.text


def test_carte_sans_jeton():
    assert client.get("/inference/cube/abc/carte").status_code == 401


# ---------------------------------------------------------------------------
# Vérification du cube (la vraie fonction modeles.verifier_cube)
# ---------------------------------------------------------------------------

@pytest.fixture
def cube_du_dataset(monkeypatch):
    """
    Un run MLflow factice, deux datasets autorisés et une liste de cubes factice
    (data_utils charge torch, absent de la CI). Renvoie la liste des appels à lister_cubes.
    """
    class Run:
        class data:
            params = {"dataset": "/datasets/Avoine"}

    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: Run)
    monkeypatch.setattr(modeles, "dataset_autorise", lambda dataset: Path(dataset).resolve())
    monkeypatch.setattr(
        modeles, "chemins_datasets_autorises",
        lambda utilisateur: {"Avoine": "/datasets/Avoine", "Blé": "/datasets/Blé"},
    )

    appels = []
    faux = types.ModuleType("modules.apprentissage.patching.data_utils")
    faux.lister_cubes = lambda dataset, split: appels.append((dataset, split)) or (
        ["cube_1", "cube_2"] if split == "test" else []
    )
    monkeypatch.setitem(sys.modules, "modules.apprentissage.patching.data_utils", faux)
    return appels


def test_lister_les_cubes_autorises_de_tous_les_datasets(cube_du_dataset):
    datasets = modeles.lister_cubes_autorises("run1", "alice")

    assert [element["dataset"] for element in datasets] == ["Avoine", "Blé"]
    avoine, ble = datasets
    # Le dataset du modèle est repéré, et ses cubes ont un rôle
    assert avoine["modele"] is True
    assert avoine["cubes"] == [
        {"split": "test", "nom_cube": "cube_1", "role": "test"},
        {"split": "test", "nom_cube": "cube_2", "role": "test"},
    ]
    # Un autre dataset autorisé : pas de rôle
    assert ble["modele"] is False
    assert {cube["role"] for cube in ble["cubes"]} == {None}


def test_le_role_des_cubes_suit_le_split(monkeypatch, cube_du_dataset):
    faux = sys.modules["modules.apprentissage.patching.data_utils"]
    faux.lister_cubes = lambda dataset, split: [f"cube_{split}"]

    avoine = modeles.lister_cubes_autorises("run1", "alice")[0]
    roles = {cube["split"]: cube["role"] for cube in avoine["cubes"]}
    assert roles == {"train": "entrainement", "val": "validation", "test": "test"}


def test_un_run_sans_dataset_valide_n_a_aucun_dataset_modele(monkeypatch, cube_du_dataset):
    class Run:
        class data:
            params = {}

    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: Run)
    datasets = modeles.lister_cubes_autorises("run1", "alice")
    assert [element["modele"] for element in datasets] == [False, False]


def test_verifier_cube_accepte_un_cube_d_un_dataset_autorise(cube_du_dataset):
    # Renvoie le chemin complet du dataset choisi (pas celui du modèle)
    assert verifier_cube_reelle("alice", "Blé", "test", "cube_2") == "/datasets/Blé"
    assert cube_du_dataset == [("/datasets/Blé", "test")]


def test_verifier_cube_refuse_un_dataset_non_autorise(cube_du_dataset):
    with pytest.raises(PermissionError):
        verifier_cube_reelle("alice", "Orge", "test", "cube_1")
    # Aucun dossier n'a été lu pour ce nom
    assert cube_du_dataset == []


def test_verifier_cube_refuse_un_chemin_a_la_place_d_un_nom(cube_du_dataset):
    with pytest.raises(PermissionError):
        verifier_cube_reelle("alice", "/datasets/Avoine", "test", "cube_1")


def test_verifier_cube_refuse_un_cube_inconnu(cube_du_dataset):
    with pytest.raises(FileNotFoundError):
        verifier_cube_reelle("alice", "Avoine", "test", "cube_3")


def test_lancer_inference_cube_verifie_le_cube_avant_de_lancer(monkeypatch, entete):
    """Un cube inconnu est refusé (404) sans qu'aucun calcul ne soit lancé."""
    lances = []
    monkeypatch.setattr(modeles.calculs, "lancer_inference_cube", lambda *arguments: lances.append(1))

    def absent(utilisateur, dataset, split, nom_cube):
        raise FileNotFoundError("cube")

    monkeypatch.setattr(modeles, "verifier_cube", absent)
    assert client.post("/inference/cube/abc", json=DEMANDE, headers=entete).status_code == 404
    assert lances == []
