"""
tests/inference_ui/test_analyse_cube.py : tests de l'interface de la carte d'analyse d'un cube
(ui/inference/analyse_cube.py), avec l'outil de test de Streamlit (AppTest).

La page est jouée sans navigateur. L'API et MongoDB sont remplacés par de
faux résultats : on regarde seulement ce que la carte affiche et ce qu'elle demande.
"""

import io
from datetime import datetime, timezone

import pytest
from streamlit.testing.v1 import AppTest

from modules.api_client import ErreurApi

MODELE = {"run_id": "run1", "format_patches": "w1_h100_sl1_sc100", "experiment_id": "1"}

RESULTAT = {
    "nb_patches": 9000, "nb_anormaux_predits": 2088, "seuil": -0.1798,
    "hauteur": 1000, "largeur": 900, "pixels_non_couverts": 0, "avec_masque": True,
    "metriques": {"accuracy": 0.859, "f1": 0.74, "precision": 0.86, "rappel": 0.65, "auc": 0.926,
                  "vp": 1799, "fp": 289, "vn": 5936, "fn": 976},
    "duree_secondes": 237.5,
}


# Deux datasets autorisés : celui du modèle (avec des rôles) et un autre
DATASETS = [
    {"dataset": "Orge", "modele": False, "cubes": [
        {"split": "test", "nom_cube": "cube_orge", "role": None},
    ]},
    {"dataset": "Avoine", "modele": True, "cubes": [
        {"split": "test", "nom_cube": "cube_1", "role": "test"},
        {"split": "val", "nom_cube": "cube_v", "role": "validation"},
        {"split": "train", "nom_cube": "cube_t", "role": "entrainement"},
    ]},
]


def fabriquer_png():
    """Une toute petite image PNG valide."""
    from PIL import Image

    tampon = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(tampon, format="PNG")
    return tampon.getvalue()


def calcul(etat_job="termine", statut=None, vivant=False, arret=False, resultat=None):
    """Un dictionnaire comme celui de lire_inference_cube."""
    statut = dict(statut or {})
    if resultat is not None:
        # Comme le script, qui écrit "done" avec le résultat
        statut.update(state="done", resultat=resultat)
    return {
        "job_id": "j1", "run_id": "run1", "dataset": "/datasets/Avoine", "split": "test",
        "nom_cube": "cube_1", "dossier": None,
        "vivant": vivant, "en_attente": False, "arret_demande": arret, "etat_job": etat_job,
        "statut": statut, "utilisateur": "alice", "cree_le": None, "demarre_le": None,
        "termine_le": datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc),
    }


def page(scenario):
    """Le script joué par AppTest : la carte 3, avec de fausses dépendances."""
    from ui.inference import analyse_cube as carte

    appels = scenario["appels"]
    carte.lire_inference_cube = lambda run_id: scenario.get("courant")
    carte.lire_derniere_reussite_cube = lambda run_id: scenario.get("reussite")
    carte.lire_derniere_reussite = lambda run_id, etape: scenario.get("seuil", {"seuil": 1})
    carte.un_calcul_tourne = lambda jobs: scenario.get("autre_calcul", False)
    carte.get_jobs_collection = lambda: None
    carte.lire_journal = lambda dossier, nom_journal=None: "[INFO] journal"
    carte.charger_cubes = lambda utilisateur, run_id: scenario["datasets"]
    carte.charger_carte = lambda utilisateur, run_id, date: scenario["png"]
    carte.demander_analyse = lambda *arguments: appels.append(("analyser", arguments))
    carte.demander_arret_analyse = lambda *arguments: appels.append(("arreter", arguments))
    carte.carte_cube(scenario["modele"])


def jouer(**options):
    scenario = {"modele": MODELE, "appels": [], "png": fabriquer_png(), "datasets": DATASETS, **options}
    at = AppTest.from_function(page, args=(scenario,), default_timeout=20)
    at.session_state["username"] = "alice"
    return at.run(), scenario


def bouton(at, debut):
    return next(b for b in at.button if b.label.startswith(debut))


def textes(at):
    """Tous les textes affichés (markdown, légendes, messages)."""
    elements = list(at.markdown) + list(at.caption) + list(at.info) + list(at.warning) + list(at.error)
    return "\n".join(element.value for element in elements)


def test_carte_neuve_propose_le_choix_et_un_bouton_actif():
    at, _ = jouer()
    assert not at.exception
    assert [s.label for s in at.selectbox] == ["Dataset", "Cube"]
    assert bouton(at, "Analyser ce cube").disabled is False
    assert "Aucun résultat pour le moment" in textes(at)


def test_le_dataset_du_modele_est_propose_en_premier_et_signale():
    at, _ = jouer()
    dataset = at.selectbox[0]
    assert dataset.options == ["Avoine (dataset du modèle)", "Orge"]
    assert dataset.value == "Avoine"


def test_les_cubes_du_dataset_du_modele_indiquent_leur_role():
    at, _ = jouer()
    assert at.selectbox[1].options == ["cube_1 (test)", "cube_v (validation)", "cube_t (entraînement)"]


def test_changer_de_dataset_propose_ses_cubes_sans_role():
    at, _ = jouer()
    at.selectbox[0].select("Orge")
    at = at.run()
    assert at.selectbox[1].options == ["cube_orge"]


def test_un_cube_d_entrainement_donne_un_avertissement():
    at, _ = jouer()
    assert not at.warning
    at.selectbox[1].select("cube_t (entraînement)")
    at = at.run()
    assert any("a servi à entraîner le modèle" in avertissement.value for avertissement in at.warning)


def test_un_cube_de_validation_est_signale_sans_avertissement():
    at, _ = jouer()
    at.selectbox[1].select("cube_v (validation)")
    at = at.run()
    assert not at.warning
    assert "calculer le seuil" in textes(at)


def test_la_note_explique_le_decoupage_avec_le_format_du_modele():
    at, _ = jouer()
    texte = textes(at)
    assert "de la même taille que ceux utilisés pour entraîner le modèle" in texte
    assert "1 ligne sur 100 colonnes" in texte
    assert "seuil du modèle (carte 1)" in texte
    assert "selon le format de patches" in texte
    assert "sans recouvrement" not in texte          # l'ancien texte technique a disparu


def test_lancer_envoie_le_dataset_le_split_et_le_cube_choisis():
    at, scenario = jouer()
    at.selectbox[1].select("cube_v (validation)")
    at = at.run()
    at = bouton(at, "Analyser ce cube").click().run()
    assert not at.exception
    assert scenario["appels"] == [("analyser", ("run1", "Avoine", "val", "cube_v", "alice"))]


def test_lancer_sur_un_autre_dataset():
    at, scenario = jouer()
    at.selectbox[0].select("Orge")
    at = at.run()
    at = bouton(at, "Analyser ce cube").click().run()
    assert scenario["appels"] == [("analyser", ("run1", "Orge", "test", "cube_orge", "alice"))]


def test_une_erreur_de_l_api_est_affichee(monkeypatch):
    scenario = {"modele": MODELE, "appels": [], "png": fabriquer_png(), "datasets": DATASETS}

    def page_en_erreur(scenario):
        from modules.api_client import ErreurApi
        from ui.inference import analyse_cube as carte

        def refuse(*arguments):
            raise ErreurApi("Un calcul est déjà en cours. (code 409)")

        carte.lire_inference_cube = lambda run_id: None
        carte.lire_derniere_reussite_cube = lambda run_id: None
        carte.lire_derniere_reussite = lambda run_id, etape: {"seuil": 1}
        carte.un_calcul_tourne = lambda jobs: False
        carte.get_jobs_collection = lambda: None
        carte.charger_cubes = lambda utilisateur, run_id: scenario["datasets"]
        carte.demander_analyse = refuse
        carte.carte_cube(scenario["modele"])

    at = AppTest.from_function(page_en_erreur, args=(scenario,), default_timeout=20)
    at.session_state["username"] = "alice"
    at = at.run()
    at = bouton(at, "Analyser ce cube").click().run()
    assert any("déjà en cours" in erreur.value for erreur in at.error)


@pytest.mark.parametrize("options, morceau", [
    ({"modele": {**MODELE, "format_patches": "w1_h100_sl1_sc50"}}, "se recouvrent"),
    ({"modele": {**MODELE, "format_patches": "w100_h100_sl100_sc100"}}, "patches de 100 lignes"),
    ({"seuil": None}, "Calculez d'abord le seuil"),
    ({"autre_calcul": True}, "en cours sur le serveur"),
    ({"datasets": []}, "Aucun dataset autorisé"),
    ({"datasets": [{"dataset": "Avoine", "modele": True, "cubes": []}]}, "Aucun cube dans ce dataset"),
])
def test_le_bouton_est_bloque_avec_une_explication(options, morceau):
    at, _ = jouer(**options)
    assert not at.exception
    assert bouton(at, "Analyser ce cube").disabled is True
    assert morceau in textes(at)


def test_calcul_en_cours_montre_la_progression_et_l_arret():
    courant = calcul("en cours", {"state": "running", "traites": 3000, "total": 9000}, vivant=True)
    at, scenario = jouer(courant=courant)
    assert not at.exception
    assert [b.label for b in at.button] == ["Arrêter le calcul"]
    assert not at.selectbox                                # plus de choix pendant le calcul
    assert len(at.get("progress")) == 1
    assert "cube_1" in textes(at) and "Avoine" in textes(at)
    at = at.button[0].click().run()
    assert scenario["appels"] == [("arreter", ("run1", "alice"))]


def test_arret_demande_cache_le_bouton_d_arret():
    courant = calcul("en cours", {"state": "running", "traites": 1, "total": 9000}, vivant=True, arret=True)
    at, _ = jouer(courant=courant)
    assert not at.button
    assert "Arrêt demandé" in textes(at)


def test_resultat_avec_masque_montre_chiffres_legende_et_telechargement():
    reussite = calcul(resultat=RESULTAT)
    at, _ = jouer(courant=reussite, reussite=reussite)
    assert not at.exception
    assert not at.error
    texte = textes(at)
    # Les trois chiffres clés sont dans des tuiles, et ne sont pas répétés dans le texte
    assert [m.value for m in at.metric] == ["9000", "2088 (23,2 %)", "3 min 57 s"]
    assert "2088 (23,2 %)" not in texte and "Durée du calcul" not in texte
    assert "Taille du cube" in texte and "1000 lignes, 900 colonnes" in texte
    assert "Métriques sur les patches" in texte and "0.8590" in texte
    assert "| 1799 | 289 | 5936 | 976 |" in texte
    # Légende en toutes lettres, avec le masque
    assert "Bonne détection</b> (bleu dans un contour jaune" in texte and ": 1799 patches" in texte
    assert "Anomalie manquée</b> (contour jaune sans bleu" in texte and ": 976 patches" in texte
    assert "Fausse alerte</b> (bleu sans contour" in texte and ": 289 patches" in texte
    assert "Zone non analysée</b> (hachures grises" in texte
    assert len(at.get("image")) == 1
    assert [b.label for b in at.button] == ["Analyser un autre cube"]
    assert len(at.get("download_button")) == 1


def test_resultat_sans_masque_n_affiche_pas_de_metriques():
    resultat = {**RESULTAT, "avec_masque": False, "metriques": None}
    reussite = calcul(resultat=resultat)
    at, _ = jouer(courant=reussite, reussite=reussite)
    assert not at.exception
    texte = textes(at)
    assert "pas de masque annoté" in texte
    assert "Métriques sur les patches" not in texte
    assert "Fausse alerte" not in texte                 # la légende sans masque est plus courte
    assert "contour jaune" not in texte


def test_une_erreur_garde_le_dernier_bon_resultat():
    reussite = calcul(resultat=RESULTAT)
    echec = calcul("erreur", {"state": "error", "message": "Cube introuvable"})
    at, _ = jouer(courant=echec, reussite=reussite)
    assert not at.exception
    assert any("Cube introuvable" in erreur.value for erreur in at.error)
    assert [m.value for m in at.metric][1] == "2088 (23,2 %)"


def test_carte_indisponible_ne_plante_pas():
    reussite = calcul(resultat=RESULTAT)

    def page_sans_carte(scenario):
        from modules.api_client import ErreurApi
        from ui.inference import analyse_cube as carte

        def indisponible(*arguments):
            raise ErreurApi("Carte introuvable (code 404)")

        carte.lire_inference_cube = lambda run_id: scenario["courant"]
        carte.lire_derniere_reussite_cube = lambda run_id: scenario["courant"]
        carte.lire_derniere_reussite = lambda run_id, etape: {"seuil": 1}
        carte.un_calcul_tourne = lambda jobs: False
        carte.get_jobs_collection = lambda: None
        carte.charger_cubes = lambda utilisateur, run_id: scenario["datasets"]
        carte.charger_carte = indisponible
        carte.lire_journal = lambda dossier, nom_journal=None: ""
        carte.carte_cube(scenario["modele"])

    at = AppTest.from_function(page_sans_carte, args=({"modele": MODELE, "courant": reussite, "datasets": DATASETS},), default_timeout=20)
    at.session_state["username"] = "alice"
    at = at.run()
    assert not at.exception
    assert "Carte indisponible" in textes(at)
