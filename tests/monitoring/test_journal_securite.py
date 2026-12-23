"""
tests/monitoring/test_journal_securite.py : tests de modules/journal_securite.py.

La collection MongoDB est remplacée par une fausse (voir tests/conftest.py).
"""

from datetime import timedelta

from modules import journal_securite
from modules.jobs import maintenant


def test_noter_ajoute_une_ligne(journal_securite_factice):
    journal_securite.noter("compte_cree", "admin1", "alice")

    ligne = journal_securite_factice.find_one({})
    assert ligne["evenement"] == "compte_cree"
    assert ligne["auteur"] == "admin1"
    assert ligne["cible"] == "alice"


def test_noter_coupe_les_textes_trop_longs(journal_securite_factice):
    journal_securite.noter("connexion_echec", "x" * 500)

    assert len(journal_securite_factice.find_one({})["auteur"]) == 50


def test_noter_ne_plante_pas_si_la_base_est_en_panne(monkeypatch):
    def en_panne():
        raise RuntimeError("MongoDB ne répond pas")

    monkeypatch.setattr(journal_securite, "get_journal_securite_collection", en_panne)

    journal_securite.noter("connexion_ok", "alice")  # ne doit pas lever d'erreur


def test_lire_evenements_du_plus_recent_au_plus_ancien(journal_securite_factice):
    journal_securite.noter("connexion_ok", "a")
    journal_securite.noter("connexion_echec", "b")

    evenements = journal_securite.lire_evenements()

    assert [e["auteur"] for e in evenements] == ["b", "a"]


def test_compter_echecs_ignore_les_vieux_evenements_et_les_succes(journal_securite_factice):
    journal_securite.noter("connexion_echec", "a")
    journal_securite.noter("connexion_bloquee", "a")
    journal_securite.noter("connexion_ok", "a")
    journal_securite_factice.insert_one(
        {"date": maintenant() - timedelta(days=3), "evenement": "connexion_echec"}
    )

    assert journal_securite.compter_echecs(24) == 2
