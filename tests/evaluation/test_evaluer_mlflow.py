"""
tests/evaluation/test_evaluer_mlflow.py : tests du script lancé par l'API
(modules/apprentissage/evaluation/evaluer_mlflow.py).

Aucun modèle, aucun GPU et aucun serveur MLflow : le calcul des scores et tout
ce qui est enregistré dans MLflow sont remplacés par de faux objets, qui
notent ce qu'on leur demande.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from modules.apprentissage.evaluation import evaluer_mlflow as evaluer

# Un petit cas calculable à la main (voir test_metriques.py) : seuil optimisé = 0.6
SCORES = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
LABELS = np.array([0, 0, 1, 0, 1])


@pytest.fixture
def appels(monkeypatch):
    """
    Remplace MLflow, le chargement du modèle et le calcul des scores.

    Renvoie un dictionnaire où sont notés les appels faits par le script.
    """
    notes = {
        "csv": [],          # (split, fraction) demandés
        "modeles": [],      # run_id des modèles chargés
        "seuil": None,      # résultat enregistré par ecrire_seuil
        "metriques": [],    # (préfixe, métriques) enregistrées
        "tags": [],
        "scores": [],       # noms des fichiers de scores enregistrés
        "figures": [],      # noms des figures enregistrées
    }

    def faux_csv(run_id, split, fraction=None):
        notes["csv"].append((split, fraction))
        return f"/abs/{split}.csv", f"/{split}.csv"

    def faux_modele(run_id):
        notes["modeles"].append(run_id)
        return "faux modèle"

    monkeypatch.setattr(evaluer, "preparer_csv", faux_csv)
    monkeypatch.setattr(evaluer, "charger_modele_mlflow", faux_modele)
    monkeypatch.setattr(evaluer, "scores_dataset", lambda modele, csv, progression: (SCORES, LABELS))
    monkeypatch.setattr(evaluer, "lire_seuil_stocke", lambda run_id: {"seuil": 0.6})
    monkeypatch.setattr(
        evaluer, "ecrire_seuil",
        lambda run_id, resultat, csv, nb: notes.update(seuil=resultat),
    )
    monkeypatch.setattr(
        evaluer, "ecrire_metriques",
        lambda run_id, metriques, prefixe="": notes["metriques"].append((prefixe, metriques)),
    )
    monkeypatch.setattr(evaluer, "ecrire_tags", lambda run_id, tags: notes["tags"].append(tags))
    monkeypatch.setattr(
        evaluer, "ecrire_scores",
        lambda run_id, scores, labels, nom: notes["scores"].append(nom),
    )
    monkeypatch.setattr(
        evaluer, "ecrire_figure",
        lambda run_id, figure, nom: notes["figures"].append(nom),
    )
    # Fausses figures : ces tests ne dépendent pas de matplotlib
    monkeypatch.setattr(
        evaluer, "figures",
        SimpleNamespace(figure_seuil=lambda *args: "figure", figure_test=lambda *args: "figure"),
    )
    return notes


def preparer_dossier(tmp_path, **config):
    """Crée un dossier d'évaluation avec son config.json."""
    config = {"run_id": "run1", **config}
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def lire_statut(dossier):
    """Lit status.json, comme le fait Streamlit."""
    return json.loads((dossier / "status.json").read_text())


# ---------------------------------------------------------------------------
# Étape "seuil"
# ---------------------------------------------------------------------------

def test_etape_seuil_enregistre_le_seuil(tmp_path, appels):
    """Le seuil est calculé sur le CSV val, enregistré, et le statut passe à "done"."""
    dossier = preparer_dossier(tmp_path, etape="seuil")

    resultat = evaluer.executer(dossier)

    assert resultat["seuil"] == 0.6
    assert resultat["degenere"] is False
    assert resultat["nb_patches"] == 5
    assert appels["csv"] == [("val", None)]
    assert appels["seuil"]["seuil"] == 0.6
    # L'AUC du val est enregistrée à part
    assert appels["metriques"][0][0] == ""
    assert appels["metriques"][0][1]["seuil_auc"] == pytest.approx(5 / 6)
    assert appels["tags"] == [{"seuil_degenere": "non"}]
    assert appels["scores"] == ["scores_val.csv"]
    assert appels["figures"] == ["seuil_val.png"]

    statut = lire_statut(dossier)
    assert statut["state"] == "done"
    assert statut["etape"] == "seuil"
    assert statut["resultat"]["seuil"] == 0.6


def test_etape_seuil_degenere_est_signale(tmp_path, appels, monkeypatch):
    """Si le meilleur seuil déclare tout anormal, c'est écrit dans le tag et le statut."""
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    labels = np.array([1, 0, 1, 0])
    monkeypatch.setattr(evaluer, "scores_dataset", lambda modele, csv, progression: (scores, labels))
    dossier = preparer_dossier(tmp_path, etape="seuil")

    evaluer.executer(dossier)

    assert appels["tags"] == [{"seuil_degenere": "oui"}]
    assert lire_statut(dossier)["resultat"]["degenere"] is True


def test_progression_ecrite_dans_le_statut(tmp_path, appels, monkeypatch):
    """Pendant le calcul, status.json indique le nombre de patches traités."""
    dossier = preparer_dossier(tmp_path, etape="seuil")
    vu = {}

    def scores_avec_progression(modele, csv, progression):
        progression(2, 5)
        vu.update(lire_statut(dossier))
        return SCORES, LABELS

    monkeypatch.setattr(evaluer, "scores_dataset", scores_avec_progression)

    evaluer.executer(dossier)

    assert vu["state"] == "running"
    assert (vu["traites"], vu["total"]) == (2, 5)
    assert vu["run_id"] == "run1"


def test_scores_et_figures_non_essentiels(tmp_path, appels, monkeypatch):
    """Si l'enregistrement des scores échoue, le seuil reste enregistré et le job réussit."""
    def echec(*args):
        raise RuntimeError("disque plein")

    monkeypatch.setattr(evaluer, "ecrire_scores", echec)
    dossier = preparer_dossier(tmp_path, etape="seuil")

    evaluer.executer(dossier)

    assert appels["seuil"]["seuil"] == 0.6
    assert lire_statut(dossier)["state"] == "done"


# ---------------------------------------------------------------------------
# Étape "test"
# ---------------------------------------------------------------------------

def test_etape_test_enregistre_les_metriques(tmp_path, appels):
    """Les métriques du test sont enregistrées avec le préfixe "test_" et le seuil du run."""
    dossier = preparer_dossier(tmp_path, etape="test", fraction_test=40)

    resultat = evaluer.executer(dossier)

    # Le CSV test est lu avec la fraction demandée
    assert appels["csv"] == [("test", 40)]
    assert resultat["seuil"] == 0.6
    assert resultat["accuracy"] == pytest.approx(0.8)
    assert resultat["auc"] == pytest.approx(5 / 6)

    prefixe, metriques = appels["metriques"][0]
    assert prefixe == "test_"
    assert metriques["f1"] == pytest.approx(0.8)
    assert appels["tags"][0]["test_seuil"] == 0.6
    assert appels["tags"][0]["test_fraction"] == 40
    assert appels["scores"] == ["scores_test.csv"]
    assert appels["figures"] == ["test_metriques.png"]
    assert lire_statut(dossier)["state"] == "done"


def test_etape_test_fraction_par_defaut(tmp_path, appels):
    """Sans fraction dans la configuration, le test utilise 100 % du CSV."""
    evaluer.executer(preparer_dossier(tmp_path, etape="test"))
    assert appels["csv"] == [("test", 100)]


def test_etape_test_sans_seuil(tmp_path, appels, monkeypatch):
    """Sans seuil calculé, l'étape test échoue tout de suite, sans charger le modèle."""
    monkeypatch.setattr(evaluer, "lire_seuil_stocke", lambda run_id: None)
    dossier = preparer_dossier(tmp_path, etape="test")

    with pytest.raises(ValueError, match="seuil"):
        evaluer.executer(dossier)

    assert appels["modeles"] == []
    statut = lire_statut(dossier)
    assert statut["state"] == "error"
    assert "seuil" in statut["message"]


# ---------------------------------------------------------------------------
# Erreurs
# ---------------------------------------------------------------------------

def test_etape_inconnue(tmp_path, appels):
    """Une étape autre que "seuil" ou "test" est refusée."""
    dossier = preparer_dossier(tmp_path, etape="autre")

    with pytest.raises(ValueError, match="Étape inconnue"):
        evaluer.executer(dossier)

    assert lire_statut(dossier)["state"] == "error"


def test_erreur_du_calcul(tmp_path, appels, monkeypatch):
    """Si le calcul des scores échoue, l'erreur est écrite dans le statut puis relancée."""
    def echec(modele, csv, progression):
        raise RuntimeError("plus de mémoire GPU")

    monkeypatch.setattr(evaluer, "scores_dataset", echec)
    dossier = preparer_dossier(tmp_path, etape="seuil")

    with pytest.raises(RuntimeError):
        evaluer.executer(dossier)

    statut = lire_statut(dossier)
    assert statut["state"] == "error"
    assert "mémoire GPU" in statut["message"]
    assert appels["seuil"] is None