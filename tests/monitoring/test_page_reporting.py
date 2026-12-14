"""
tests/monitoring/test_page_reporting.py : test de la page Reporting.

La page est exécutée avec AppTest (outil de test de Streamlit). MongoDB et
l'API sont remplacés par de faux objets.
"""

from pathlib import Path

import mongomock
import pytest
from streamlit.testing.v1 import AppTest

import ui.sidebar
import ui.topnav
from modules import api_client, journal_api, jobs

PAGE = str(Path(__file__).resolve().parents[2] / "pages" / "3c_reporting.py")


@pytest.fixture(autouse=True)
def faux_services(monkeypatch):
    """Base vide, API arrêtée, et pas de menus (inutiles pour ce test)."""
    base = mongomock.MongoClient().db
    monkeypatch.setattr(jobs, "get_jobs_collection", lambda: base.jobs)
    monkeypatch.setattr(journal_api, "get_journal_collection", lambda: base.journal_api)
    monkeypatch.setattr(api_client, "api_disponible", lambda: False)
    monkeypatch.setattr(ui.topnav, "configurer_page", lambda titre: None)
    monkeypatch.setattr(ui.topnav, "render_topnav", lambda page: None)
    monkeypatch.setattr(ui.sidebar, "render_sidebar", lambda *arguments: None)


def ouvrir_page(role):
    """Ouvre la page avec un utilisateur connecté qui a ce rôle."""
    page = AppTest.from_file(PAGE, default_timeout=30)
    page.session_state["logged_in"] = True
    page.session_state["username"] = "test"
    page.session_state["role"] = role
    return page.run()


def test_admin_voit_les_alertes():
    """L'administrateur voit le tableau de bord et l'alerte sur l'API."""
    page = ouvrir_page("admin")
    assert not page.exception
    assert page.title[0].value == "Reporting"
    assert page.warning[0].value.startswith("L'API ne répond pas.")


def test_utilisateur_refuse():
    """Un compte "user" n'a pas accès à la page."""
    page = ouvrir_page("user")
    assert page.error[0].value.startswith("Accès refusé")
    assert len(page.title) == 0
