"""
tests/inference_api/conftest.py : réglages communs aux tests de l'API.

Le journal des requêtes écrit dans MongoDB. Pendant les tests, on le remplace
par une fausse collection en mémoire.
"""

import mongomock
import pytest

from modules import journal_api


@pytest.fixture(autouse=True)
def journal_factice(monkeypatch):
    """Avant chaque test : une collection "journal_api" factice et vide."""
    collection = mongomock.MongoClient().db.journal_api
    monkeypatch.setattr(journal_api, "get_journal_collection", lambda: collection)
    return collection
