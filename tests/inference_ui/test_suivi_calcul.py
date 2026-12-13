"""
tests/inference_ui/test_suivi_calcul.py : tests de l'interface des cartes 1 (seuil)
et 2 (test) de la page Inférence (ui/inference/suivi_calcul.py), avec AppTest.

L'API et MongoDB sont remplacés par de faux résultats : on regarde seulement
ce que les cartes affichent.
"""

import io
from datetime import datetime, timezone

from streamlit.testing.v1 import AppTest

RESULTAT_SEUIL = {"seuil": -0.2735, "f1": 0.8042, "precision": 0.7625, "rappel": 0.8507, "auc": 0.9151, "nb_patches": 899}
RESULTAT_TEST = {
    "seuil": -0.2735, "accuracy": 0.8822, "f1": 0.7798, "precision": 0.7712, "rappel": 0.7885,
    "auc": 0.9227, "nb_patches": 18000, "vp": 3755, "fp": 1114, "vn": 12124, "fn": 1007,
}


def fabriquer_png():
    from PIL import Image

    tampon = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(tampon, format="PNG")
    return tampon.getvalue()


def reussite(resultat):
    return {
        "statut": {"state": "done", "resultat": resultat},
        "termine_le": datetime(2026, 12, 10, 21, 36, tzinfo=timezone.utc),
        "etat_job": "termine",
    }


def page(scenario):
    """Le script joué par AppTest : une carte (seuil ou test), avec de fausses dépendances."""
    from ui.inference import suivi_calcul as suivi

    etape = scenario["etape"]
    resultats = scenario["resultats"]
    suivi.lire_evaluation = lambda run_id, e: None
    suivi.lire_derniere_reussite = lambda run_id, e: resultats.get(e)
    suivi.charger_figure = lambda utilisateur, run_id, e, date: scenario["png"]
    suivi.lire_journal = lambda dossier, **options: ""
    suivi.carte_calcul("run1", etape)


def jouer(etape, resultats):
    scenario = {"etape": etape, "resultats": resultats, "png": fabriquer_png()}
    at = AppTest.from_function(page, args=(scenario,), default_timeout=20)
    at.session_state["username"] = "alice"
    return at.run()


def textes(at):
    elements = list(at.markdown) + list(at.caption) + list(at.warning) + list(at.error)
    return "\n".join(element.value for element in elements)


def test_carte_du_seuil_chiffres_et_figure_telechargeable():
    at = jouer("seuil", {"seuil": reussite(RESULTAT_SEUIL)})
    assert not at.exception
    texte = textes(at)
    assert "-0.2735" in texte and "0.8042" in texte and "899" in texte
    assert len(at.get("image")) == 1
    assert len(at.get("download_button")) == 1
    assert at.get("download_button")[0].proto.label == "Télécharger la figure (PNG)"
    assert not at.metric                                 # pas de tuiles pour le seuil


def test_carte_du_test_cinq_tuiles_sans_doublon():
    at = jouer("test", {"seuil": reussite(RESULTAT_SEUIL), "test": reussite(RESULTAT_TEST)})
    assert not at.exception
    assert [m.label for m in at.metric] == ["Accuracy", "F1", "Précision", "Rappel", "AUC (test)"]
    assert [m.value for m in at.metric] == ["0.8822", "0.7798", "0.7712", "0.7885", "0.9227"]

    # Chaque métrique n'est écrite qu'une fois : la liste de texte a disparu
    texte = textes(at)
    assert "Accuracy" not in texte and "0.8822" not in texte
    # Le seuil et le nombre de patches restent, sur une ligne chacun
    assert "-0.2735" in texte and "18000" in texte


def test_carte_du_test_tableau_des_vrais_et_faux_positifs_en_texte():
    at = jouer("test", {"seuil": reussite(RESULTAT_SEUIL), "test": reussite(RESULTAT_TEST)})
    texte = textes(at)
    assert "| Vrais positifs | Faux positifs | Vrais négatifs | Faux négatifs |" in texte
    assert "| 3755 | 1114 | 12124 | 1007 |" in texte


def test_carte_du_test_figure_telechargeable_et_decrite():
    at = jouer("test", {"seuil": reussite(RESULTAT_SEUIL), "test": reussite(RESULTAT_TEST)})
    assert len(at.get("download_button")) == 1
    # Description de la figure (alternative textuelle), écrite sous l'image
    assert "Courbe ROC" in at.get("image")[0].proto.imgs[0].caption


def test_sans_resultat_rien_a_telecharger():
    at = jouer("seuil", {})
    assert not at.exception
    assert "Aucun résultat pour le moment" in textes(at)
    assert not at.get("download_button")
    assert not at.get("image")
