"""
tests/evaluation/test_mlflow_run.py : tests de la lecture et de l'écriture
des résultats dans un run MLflow (modules/apprentissage/evaluation/mlflow_run.py).

Aucun serveur MLflow : le run et le client sont remplacés par de faux objets.
"""

from types import SimpleNamespace

import pytest

from modules.apprentissage.evaluation import mlflow_run


def faux_run(metriques=None, parametres=None, tags=None):
    """Fabrique un faux run MLflow, avec ses métriques, ses paramètres et ses tags."""
    return SimpleNamespace(
        data=SimpleNamespace(
            metrics=metriques or {}, params=parametres or {}, tags=tags or {}
        )
    )


class FauxClient:
    """Faux client MLflow : note ce qu'on lui demande d'enregistrer."""

    def __init__(self):
        self.metriques = {}
        self.tags = {}
        self.artefacts = []     # (nom du fichier, dossier dans les artefacts, contenu)
        self.figures = []       # (figure, chemin dans les artefacts)

    def log_metric(self, run_id, nom, valeur):
        self.metriques[nom] = valeur

    def set_tag(self, run_id, nom, valeur):
        self.tags[nom] = valeur

    def log_artifact(self, run_id, chemin, artifact_path=None):
        # Le fichier est temporaire : on lit son contenu tout de suite
        with open(chemin) as fichier:
            self.artefacts.append((chemin.split("/")[-1], artifact_path, fichier.read()))

    def log_figure(self, run_id, figure, artifact_file):
        self.figures.append((figure, artifact_file))


@pytest.fixture
def client(monkeypatch):
    """Remplace le client MLflow par un faux client."""
    faux = FauxClient()
    monkeypatch.setattr(mlflow_run, "client_mlflow", lambda: faux)
    return faux


# ---------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------

def test_lire_seuil_stocke_renvoie_le_seuil(monkeypatch):
    """Le seuil et ses métriques sont lus dans le run."""
    run = faux_run({"seuil_optimal": -0.42, "seuil_f1": 0.8,
                    "seuil_precision": 0.7, "seuil_rappel": 0.9})
    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: run)

    assert mlflow_run.lire_seuil_stocke("run1") == {
        "seuil": -0.42, "f1": 0.8, "precision": 0.7, "rappel": 0.9,
    }


def test_lire_evaluation_stockee_seuil_et_test(monkeypatch):
    """Le seuil et le test sont lus dans le run, les tags (texte) sont remis en nombres."""
    run = faux_run(
        {"seuil_optimal": -0.42, "seuil_f1": 0.8, "seuil_precision": 0.7,
         "seuil_rappel": 0.9, "seuil_auc": 0.95,
         "test_accuracy": 0.91, "test_f1": 0.85, "test_auc": 0.97, "test_vp": 10.0},
        tags={"seuil_degenere": "non", "test_seuil": "-0.42",
              "test_fraction": "40", "test_nb_patches": "4500"},
    )
    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: run)

    resultat = mlflow_run.lire_evaluation_stockee("run1")

    assert resultat["run_id"] == "run1"
    assert resultat["seuil"] == {
        "seuil": -0.42, "f1": 0.8, "precision": 0.7, "rappel": 0.9,
        "auc": 0.95, "seuil_degenere": False,
    }
    assert resultat["test"] == {
        "accuracy": 0.91, "f1": 0.85, "auc": 0.97, "vp": 10.0,
        "seuil_utilise": -0.42, "fraction": 40, "nb_patches": 4500,
    }


def test_lire_evaluation_stockee_run_sans_evaluation(monkeypatch):
    """Un run jamais évalué renvoie seuil et test à None."""
    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: faux_run({"loss": 0.3}))

    assert mlflow_run.lire_evaluation_stockee("run1") == {
        "run_id": "run1", "seuil": None, "test": None,
    }


def test_lire_evaluation_stockee_run_introuvable(monkeypatch):
    """Un run inconnu lève FileNotFoundError (l'API en fait une erreur 404)."""
    def lecture(run_id):
        raise FileNotFoundError("Run MLflow introuvable")

    monkeypatch.setattr(mlflow_run, "lire_run", lecture)

    with pytest.raises(FileNotFoundError):
        mlflow_run.lire_evaluation_stockee("inconnu")


def test_preparer_csv_train_parametre_manquant(monkeypatch):
    """Un run sans le paramètre "dataset" est refusé avec un message clair."""
    monkeypatch.setattr(
        mlflow_run, "lire_run",
        lambda run_id: faux_run(parametres={"format_patches": "w1_h100_sl1_sc80"}),
    )
    with pytest.raises(ValueError, match="dataset"):
        mlflow_run.preparer_csv_train("run1")


@pytest.fixture
def faux_chemins(monkeypatch, tmp_path):
    """Remplace la vérification du dataset et la recherche des CSV, et note les demandes."""
    demandes = []

    def faux_chemin_csv(dossier, split, format_patches, fraction):
        demandes.append((split, format_patches, fraction))
        return tmp_path / f"{fraction}%_{split}.csv"

    monkeypatch.setattr(mlflow_run, "verifier_dataset", lambda dataset: tmp_path / "dataset")
    monkeypatch.setattr(mlflow_run, "chemin_csv", faux_chemin_csv)
    monkeypatch.setattr(mlflow_run, "csv_absolu", lambda csv, racine: tmp_path / "absolu.csv")
    return demandes


def test_preparer_csv_train_prend_la_fraction_du_run(monkeypatch, faux_chemins):
    """Pour le train, la fraction est celle utilisée par l'entraînement (fraction_csv)."""
    parametres = {"dataset": "/d", "format_patches": "w1_h100_sl1_sc80", "fraction_csv": "40.0"}
    monkeypatch.setattr(mlflow_run, "lire_run", lambda run_id: faux_run(parametres=parametres))

    mlflow_run.preparer_csv_train("run1")

    assert faux_chemins == [("train", "w1_h100_sl1_sc80", 40)]


# ---------------------------------------------------------------------------
# Écriture
# ---------------------------------------------------------------------------

def test_ecrire_seuil_enregistre_metriques_et_tags(client):
    """Le seuil est écrit dans le run, avec l'origine du calcul en tags."""
    resultat = {"seuil": -0.42, "f1": 0.8, "precision": 0.7, "rappel": 0.9}

    mlflow_run.ecrire_seuil("run1", resultat, "/chemin/train.csv", 1000)

    assert client.metriques == {"seuil_optimal": -0.42, "seuil_f1": 0.8,
                                "seuil_precision": 0.7, "seuil_rappel": 0.9}
    assert client.tags == {"seuil_csv": "/chemin/train.csv", "seuil_nb_patches": "1000"}


def test_ecrire_scores_enregistre_un_csv(client):
    """Les scores bruts sont enregistrés en CSV (score, label) dans le dossier "evaluation"."""
    mlflow_run.ecrire_scores("run1", [0.1, 0.9], [0, 1], "scores_test.csv")

    nom, dossier, contenu = client.artefacts[0]
    assert nom == "scores_test.csv"
    assert dossier == "evaluation"
    assert contenu.splitlines() == ["score,label", "0.1,0", "0.9,1"]
