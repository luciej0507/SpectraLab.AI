"""
tests/comptes/test_db_mongo.py : tests de modules/db_mongo.py.

Seule la création de l'index sur "username" est testée ici. Aucune connexion
réelle n'est ouverte : on utilise une fausse collection mongomock.
"""

import mongomock
import pytest

from modules import db_mongo


@pytest.fixture(autouse=True)
def tentative_remise_a_zero(monkeypatch):
    """
    Remet à False le drapeau "index déjà tenté" avant chaque test.
    Sans cela, seul le premier test de la session créerait l'index.
    monkeypatch remet la valeur d'origine à la fin du test.
    """
    monkeypatch.setattr(db_mongo, "_index_username_tente", False)


def test_creer_index_username_cree_un_index_unique():
    """Sur une collection neuve, l'index unique sur username est créé."""
    collection = mongomock.MongoClient().db.users

    db_mongo._creer_index_username(collection)

    index = collection.index_information()
    assert "username_1" in index
    assert index["username_1"]["unique"] is True
