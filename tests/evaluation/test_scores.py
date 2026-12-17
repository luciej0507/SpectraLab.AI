"""
tests/evaluation/test_scores.py : tests des fonctions de
modules/apprentissage/evaluation/scores.py qui n'ont pas besoin de torch.

Aucun modèle, aucun GPU et aucun serveur MLflow.
"""

import pytest

from modules.apprentissage.evaluation import scores


def test_verifier_dataset_accepte_un_dossier_autorise(monkeypatch, tmp_path):
    """Un dataset situé dans DATASETS_PATH est accepté."""
    monkeypatch.setattr(scores, "DATASETS_PATH", str(tmp_path))
    dataset = tmp_path / "mon_dataset"
    assert scores.verifier_dataset(dataset) == dataset.resolve()


def test_verifier_dataset_refuse_un_dossier_interdit(monkeypatch, tmp_path):
    """Un chemin hors de DATASETS_PATH est refusé."""
    autorise = tmp_path / "datasets"
    autorise.mkdir()
    monkeypatch.setattr(scores, "DATASETS_PATH", str(autorise))
    with pytest.raises(ValueError):
        scores.verifier_dataset("/etc")


def test_verifier_dataset_refuse_le_retour_en_arriere(monkeypatch, tmp_path):
    """Le piège "../" pour sortir du dossier autorisé est refusé."""
    autorise = tmp_path / "datasets"
    autorise.mkdir()
    monkeypatch.setattr(scores, "DATASETS_PATH", str(autorise))
    with pytest.raises(ValueError):
        scores.verifier_dataset(autorise / ".." / "secret")
