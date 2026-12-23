"""
3c_reporting.py : reporting de l'espace administrateur.

Tableau de bord du monitoring : les alertes, toujours visibles, puis trois
onglets (calculs, API, modèles). Tout est affiché en chiffres et en tableaux de
texte (accessibilité).

Les métriques et les seuils d'alerte sont dans modules/monitoring.py.
La page se rafraîchit toute seule.
"""

import pandas as pd
import streamlit as st

from modules import journal_securite, monitoring
from modules.accueil_user import formater_date, formater_duree
from modules.api_client import api_disponible
from modules.comptes.auth import require_role
from modules.config import MLFLOW_URL_PUBLIQUE
from modules.journal_api import get_journal_collection
from modules.jobs import TERMINE, get_jobs_collection
from ui.apprentissage.etape4_lancement import tuile_mlflow
from ui.apprentissage.styles import css_tuile_mlflow
from ui.sidebar import SECTIONS_ADMIN, render_sidebar
from ui.topnav import configurer_page, render_topnav

# Délai (en secondes) entre deux rafraîchissements de la page
INTERVALLE_RAFRAICHISSEMENT = 30

# Nombre maximum de lignes dans un tableau
NB_LIGNES = 20

# Nombre de lignes du journal de sécurité
NB_LIGNES_SECURITE = 50

# Au-delà de NB_LIGNES_SANS_DEFILEMENT lignes, le tableau a une hauteur fixe
# (en pixels) et une barre de défilement
NB_LIGNES_SANS_DEFILEMENT = 8
HAUTEUR_TABLEAU = 350

# Texte d'une case vide. Un simple "-" serait affiché comme une puce dans un tableau.
INCONNU = "n.d."

# Texte affiché à la place de l'adresse de chaque route de l'API
LIBELLES_ROUTES = {
    "GET /evaluation/{run_id}": "Lire les résultats d'un modèle",
    "POST /evaluation/{run_id}/{etape}": "Lancer le seuil ou le test",
    "POST /evaluation/{run_id}/{etape}/arreter": "Arrêter le seuil ou le test",
    "GET /evaluation/{run_id}/figure/{etape}": "Afficher une figure",
    "GET /inference/cube/{run_id}/cubes": "Lister les cubes",
    "POST /inference/cube/{run_id}": "Analyser un cube",
    "POST /inference/cube/{run_id}/arreter": "Arrêter une analyse",
    "GET /inference/cube/{run_id}/carte": "Afficher la carte d'un cube",
}

# Choix du filtre des calculs qui affiche tous les types
TOUS = "Tous"

LIBELLES_TYPES = {
    "patching": "Patching",
    "entrainement": "Entraînement",
    "evaluation": "Seuil ou test",
    "inference_cube": "Analyse d'un cube",
}

LIBELLES_ETATS = {
    "en attente": "En attente",
    "en cours": "En cours",
    "termine": "Terminé",
    "erreur": "Erreur",
    "annule": "Arrêté",
    "interrompu": "Interrompu",
}


# ---------------------------------------------------------------------------
# Petits outils d'affichage
# ---------------------------------------------------------------------------

def texte_nombre(valeur, decimales=4):
    """Renvoie un nombre avec une virgule, ou "n.d." (non disponible) s'il est inconnu."""
    if valeur is None:
        return INCONNU
    return f"{valeur:.{decimales}f}".replace(".", ",")


def tableau(lignes):
    """
    Affiche un tableau en texte (lisible par un lecteur d'écran). Un long
    tableau a une barre de défilement et ses titres restent visibles.
    """
    hauteur = HAUTEUR_TABLEAU if len(lignes) > NB_LIGNES_SANS_DEFILEMENT else "content"
    st.table(pd.DataFrame(lignes), hide_index=True, height=hauteur)


# ---------------------------------------------------------------------------
# Les parties de la page
# ---------------------------------------------------------------------------

def section_alertes(alertes):
    """Affiche les messages d'alerte, ou un message si tout va bien."""
    st.subheader("Alertes")
    if not alertes:
        st.success("Aucune alerte.", icon=":material/check_circle:")
        return
    for message in alertes:
        st.warning(message, icon=":material/warning:")


def section_calculs(calculs):
    """Durée et échecs des derniers calculs."""
    st.subheader("Calculs")
    if not calculs:
        st.info("Aucun calcul pour le moment.")
        return

    finis = monitoring.derniers_calculs_finis(calculs)
    echecs = sum(1 for c in finis if c["etat"] != TERMINE)
    en_cours = sum(1 for c in calculs if c["etat"] == "en cours")

    colonne_echecs, colonne_en_cours = st.columns(2)
    colonne_echecs.metric(f"Échecs sur les {len(finis)} derniers calculs finis", echecs, border=True)
    colonne_en_cours.metric("Calculs en cours", en_cours, border=True)

    # Filtre par type de calcul
    choix = st.segmented_control(
        "Type de calcul", [TOUS, *LIBELLES_TYPES.values()], default=TOUS, key="reporting_type"
    )
    # Si aucun bouton n'est choisi (deuxième clic), on affiche tout
    if choix and choix != TOUS:
        calculs = [c for c in calculs if LIBELLES_TYPES.get(c["type"]) == choix]

    if not calculs:
        st.info("Aucun calcul de ce type.")
        return

    tableau([
        {
            "Date": formater_date(c["date"]),
            "Type": LIBELLES_TYPES.get(c["type"], c["type"]),
            "Utilisateur": c["utilisateur"] or INCONNU,
            "État": LIBELLES_ETATS.get(c["etat"], c["etat"]),
            "Durée": INCONNU if c["duree_s"] is None else formater_duree(c["duree_s"]),
        }
        for c in calculs[:NB_LIGNES]
    ])


def libelle_route(methode_et_route):
    """Renvoie le texte lisible d'une route, ou la route elle-même si elle est inconnue."""
    return LIBELLES_ROUTES.get(methode_et_route, methode_et_route)


def section_api(requetes, resume, api_repond, noms):
    """Nombre de requêtes, erreurs et temps de réponse de l'API."""
    st.subheader("API d'inférence")
    st.caption(f"Requêtes des {monitoring.PERIODE_HEURES} dernières heures.")

    if api_repond:
        st.badge("L'API répond", color="green", icon=":material/check_circle:")
    else:
        st.badge("L'API ne répond pas", color="red", icon=":material/error:")

    if not requetes:
        st.info("Aucune requête sur la période.")
        return

    colonnes = st.columns(4)
    colonnes[0].metric("Requêtes", resume["nombre"], border=True)
    colonnes[1].metric("Erreurs internes (codes 5xx)", resume["erreurs"], border=True)
    colonnes[2].metric("Demandes refusées (codes 4xx)", resume["refus"], border=True)
    colonnes[3].metric(
        "Temps de réponse médian", f"{resume['latence_mediane_ms']:.0f} ms", border=True
    )

    st.markdown("**Dernières erreurs internes**")
    erreurs = monitoring.dernieres_erreurs(requetes)
    if erreurs:
        tableau([
            {
                "Date": formater_date(e["date"]),
                "Action": libelle_route(f"{e['methode']} {e['route']}"),
                "Utilisateur": e.get("utilisateur") or INCONNU,
                "Modèle": (
                    monitoring.nom_modele(noms, e["run_id"]) if e.get("run_id") else INCONNU
                ),
                "Code": e["statut"],
            }
            for e in erreurs
        ])
    else:
        st.success("Aucune erreur interne sur la période.", icon=":material/check_circle:")

    st.markdown("**Détail par action**")
    tableau([
        {
            "Action": libelle_route(r["route"]),
            "Requêtes": r["nombre"],
            "Erreurs": r["erreurs"],
            "Refus": r["refus"],
            "Médiane (ms)": f"{r['latence_mediane_ms']:.0f}",
            "Maximum (ms)": r["latence_max_ms"],
        }
        for r in monitoring.resumer_par_route(requetes)
    ])


def texte_ecart(ecart):
    """Renvoie l'écart avec l'habitude en points, par exemple "+12 points"."""
    if ecart is None:
        return INCONNU
    return f"{ecart * 100:+.0f} points"


def section_anomalies(analyses, noms):
    """Taux de patches anormaux des cubes analysés avec un modèle."""
    st.subheader("Patches anormaux par cube")
    st.caption(
        "Un taux qui change ne veut pas dire que le modèle se dégrade : "
        "le cube peut simplement être différent."
    )
    if not analyses:
        st.info("Aucun cube analysé pour le moment.")
        return

    # Liste des modèles, celui de la dernière analyse en premier
    modeles = []
    for analyse in reversed(analyses):
        if analyse["run_id"] not in modeles:
            modeles.append(analyse["run_id"])

    run_id = st.selectbox(
        "Modèle (date d'entraînement, modèle, dataset, format, utilisateur)",
        modeles,
        format_func=lambda identifiant: monitoring.nom_modele(noms, identifiant),
        key="reporting_modele",
    )
    # La plus récente en premier, comme dans les autres tableaux
    choisies = [a for a in reversed(analyses) if a["run_id"] == run_id][:NB_LIGNES]

    tableau([
        {
            "Date": formater_date(a["date"]),
            "Analysé par": a["utilisateur"] or INCONNU,
            "Dataset": a["dataset"],
            "Cube": a["cube"],
            "Jeu": a["split"],
            "Anormaux": f"{a['nb_anormaux']} sur {a['nb_patches']}",
            "Taux": f"{texte_nombre(a['taux'] * 100, 1)} %",
            "Écart avec l'habitude": texte_ecart(a["ecart"]),
            "F1": texte_nombre(a["f1"]),
            "AUC": texte_nombre(a["auc"]),
        }
        for a in choisies
    ])
    st.caption(
        f"Écart : différence avec les cubes précédents du même modèle (il en faut "
        f"{monitoring.NB_CUBES_PRECEDENTS_MIN} au moins). F1 et AUC : seulement pour les cubes "
        "qui ont un masque annoté. n.d. : non disponible."
    )


def section_evaluations(evaluations, noms):
    """AUC et F1 des derniers calculs du seuil et du test."""
    st.subheader("Performance des modèles (seuil et test)")

    # Le détail de chaque modèle (courbes, figures) reste dans MLflow
    st.html(css_tuile_mlflow())
    colonne_tuile, _ = st.columns([1, 2])
    with colonne_tuile:
        tuile_mlflow(MLFLOW_URL_PUBLIQUE)

    if not evaluations:
        st.info("Aucune évaluation pour le moment.")
        return
    tableau([
        {
            "Date": formater_date(e["date"]),
            "Modèle": monitoring.nom_modele(noms, e["run_id"]),
            "Étape": "Seuil (val)" if e["etape"] == "seuil" else "Test",
            "F1": texte_nombre(e["f1"]),
            "AUC": texte_nombre(e["auc"]),
        }
        for e in evaluations[:NB_LIGNES]
    ])

def section_securite():
    """Échecs de connexion des dernières 24 h, puis derniers événements de sécurité."""
    st.subheader("Journal de sécurité")
    st.metric("Échecs de connexion (24 h)", journal_securite.compter_echecs(24))

    evenements = journal_securite.lire_evenements(NB_LIGNES_SECURITE)
    if not evenements:
        st.info("Aucun événement pour le moment.")
        return
    tableau([
        {
            "Date": formater_date(e["date"]),
            "Événement": journal_securite.EVENEMENTS.get(e["evenement"], e["evenement"]),
            "Auteur": e.get("auteur") or INCONNU,
            "Compte concerné": e.get("cible") or INCONNU,
        }
        for e in evenements
    ])
    st.caption(
        f"Les {NB_LIGNES_SECURITE} derniers événements. "
        f"Les lignes sont gardées {journal_securite.DUREE_CONSERVATION_JOURS} jours."
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

@st.fragment(run_every=INTERVALLE_RAFRAICHISSEMENT)
def tableau_de_bord():
    """
    Lit les données et affiche tout le tableau de bord.

    C'est un fragment : il se rafraîchit tout seul, sans recharger la page.
    """
    jobs = get_jobs_collection()
    calculs = monitoring.lire_calculs(jobs)
    requetes = monitoring.lire_requetes(get_journal_collection())
    resume = monitoring.resumer_requetes(requetes)
    analyses = monitoring.lire_analyses_cubes(jobs)
    evaluations = monitoring.lire_evaluations(jobs)
    noms = monitoring.noms_modeles(jobs)
    api_repond = api_disponible()

    section_alertes(monitoring.calculer_alertes(calculs, resume, analyses, api_repond))

    onglet_calculs, onglet_api, onglet_modeles, onglet_securite = st.tabs(
        ["Calculs", "API", "Modèles", "Sécurité"]
    )
    with onglet_calculs:
        section_calculs(calculs)
    with onglet_api:
        section_api(requetes, resume, api_repond, noms)
    with onglet_modeles:
        section_anomalies(analyses, noms)
        section_evaluations(evaluations, noms)
    with onglet_securite:
        section_securite()


configurer_page("Espace Admin")

render_topnav("Administration")

require_role("admin")

render_sidebar("Reporting", SECTIONS_ADMIN, "Administration")

st.title("Reporting")
st.caption(f"Mise à jour automatique toutes les {INTERVALLE_RAFRAICHISSEMENT} secondes.")

tableau_de_bord()
