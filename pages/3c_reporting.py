"""
3c_reporting.py : reporting de l'espace administrateur.

Tableau de bord du monitoring : les alertes, puis les calculs, les requêtes de
l'API et les résultats des modèles. Chaque graphique est suivi d'un tableau qui
donne les mêmes valeurs en texte (accessibilité).

Les métriques et les seuils d'alerte sont dans modules/monitoring.py.
La page se rafraîchit toute seule.
"""

import pandas as pd
import streamlit as st

from modules import monitoring
from modules.accueil_user import formater_date, formater_duree
from modules.api_client import api_disponible
from modules.comptes.auth import require_role
from modules.config import MLFLOW_URL_PUBLIQUE
from modules.journal_api import get_journal_collection
from modules.jobs import TERMINE, get_jobs_collection
from ui.sidebar import SECTIONS_ADMIN, render_sidebar
from ui.topnav import configurer_page, render_topnav

# Délai (en secondes) entre deux rafraîchissements de la page
INTERVALLE_RAFRAICHISSEMENT = 30

# Nombre de lignes affichées dans les graphiques et les tableaux
NB_LIGNES = 20

# Texte d'une case vide. Un simple "-" serait affiché comme une puce dans un tableau.
INCONNU = "n.d."

# Une seule couleur pour les barres. Le rouge de l'application n'est pas
# utilisé : il ferait penser à une erreur.
COULEUR_BARRES = "#2a78d6"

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


def graphique_barres(titre, lignes, colonne_x, colonne_y, horizontal=False):
    """
    Affiche un titre et un graphique à barres, dans l'ordre des lignes données.

    horizontal : barres couchées, pour que les noms longs restent lisibles.
    """
    st.markdown(f"**{titre}**")
    st.bar_chart(
        pd.DataFrame(lignes), x=colonne_x, y=colonne_y, color=COULEUR_BARRES, sort=False,
        horizontal=horizontal,
    )


def tableau(lignes):
    """Affiche un tableau en texte (lisible par un lecteur d'écran)."""
    st.table(pd.DataFrame(lignes), hide_index=True)


# ---------------------------------------------------------------------------
# Les quatre parties de la page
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

    # Les plus anciens en premier dans le graphique, les plus récents dans le tableau
    recents = calculs[:NB_LIGNES]
    barres = [
        {"Calcul": formater_date(c["date"]), "Durée (minutes)": round(c["duree_s"] / 60, 1)}
        for c in reversed(recents)
        if c["duree_s"] is not None
    ]
    if barres:
        graphique_barres("Durée des derniers calculs", barres, "Calcul", "Durée (minutes)")

    tableau([
        {
            "Date": formater_date(c["date"]),
            "Type": LIBELLES_TYPES.get(c["type"], c["type"]),
            "Utilisateur": c["utilisateur"] or INCONNU,
            "État": LIBELLES_ETATS.get(c["etat"], c["etat"]),
            "Durée": INCONNU if c["duree_s"] is None else formater_duree(c["duree_s"]),
        }
        for c in recents
    ])


def section_api(requetes, resume, api_repond):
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

    routes = monitoring.resumer_par_route(requetes)
    # Les noms des routes sont trop longs pour le graphique : on les numérote,
    # et le tableau donne le nom qui correspond à chaque numéro
    graphique_barres(
        "Temps de réponse médian par route (numéros du tableau)",
        [
            {"Route": f"Route {i}", "Millisecondes": r["latence_mediane_ms"]}
            for i, r in enumerate(routes, start=1)
        ],
        "Route",
        "Millisecondes",
        horizontal=True,
    )
    tableau([
        {
            "N°": i,
            "Route": r["route"],
            "Requêtes": r["nombre"],
            "Erreurs": r["erreurs"],
            "Refus": r["refus"],
            "Médiane (ms)": f"{r['latence_mediane_ms']:.0f}",
            "Maximum (ms)": r["latence_max_ms"],
        }
        for i, r in enumerate(routes, start=1)
    ])


def section_anomalies(analyses):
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
        "Modèle", modeles, format_func=lambda identifiant: identifiant[:8], key="reporting_modele"
    )
    choisies = [a for a in analyses if a["run_id"] == run_id][-NB_LIGNES:]

    graphique_barres(
        "Part des patches anormaux, du cube le plus ancien au plus récent",
        [
            {
                "Cube": f"{i}. {a['cube']}",
                "Patches anormaux (%)": round(a["taux"] * 100, 1),
            }
            for i, a in enumerate(choisies, start=1)
        ],
        "Cube",
        "Patches anormaux (%)",
        horizontal=True,
    )
    tableau([
        {
            "N°": i,
            "Date": formater_date(a["date"]),
            "Utilisateur": a["utilisateur"] or INCONNU,
            "Dataset": a["dataset"],
            "Cube": a["cube"],
            "Split": a["split"],
            "Anormaux": f"{a['nb_anormaux']} sur {a['nb_patches']}",
            "Taux": f"{texte_nombre(a['taux'] * 100, 1)} %",
            "F1": texte_nombre(a["f1"]),
            "AUC": texte_nombre(a["auc"]),
        }
        for i, a in enumerate(choisies, start=1)
    ])
    st.caption(
        "F1 et AUC : seulement pour les cubes qui ont un masque annoté "
        "(n.d. : non disponible)."
    )


def section_evaluations(evaluations):
    """AUC et F1 des derniers calculs du seuil et du test."""
    st.subheader("Performance des modèles (seuil et test)")

    # Le détail de chaque modèle (courbes, figures) reste dans MLflow
    st.link_button("Ouvrir MLflow", MLFLOW_URL_PUBLIQUE, icon=":material/open_in_new:")

    if not evaluations:
        st.info("Aucune évaluation pour le moment.")
        return
    tableau([
        {
            "Date": formater_date(e["date"]),
            "Utilisateur": e["utilisateur"] or INCONNU,
            "Modèle": (e["run_id"] or INCONNU)[:8],
            "Étape": "Seuil (val)" if e["etape"] == "seuil" else "Test",
            "F1": texte_nombre(e["f1"]),
            "AUC": texte_nombre(e["auc"]),
        }
        for e in evaluations[:NB_LIGNES]
    ])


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
    api_repond = api_disponible()

    section_alertes(monitoring.calculer_alertes(calculs, resume, analyses, api_repond))
    section_calculs(calculs)
    section_api(requetes, resume, api_repond)
    section_anomalies(analyses)
    section_evaluations(evaluations)


configurer_page("Espace Admin")

render_topnav("Administration")

require_role("admin")

render_sidebar("Reporting", SECTIONS_ADMIN, "Administration")

st.title("Reporting")
st.caption(f"Mise à jour automatique toutes les {INTERVALLE_RAFRAICHISSEMENT} secondes.")

tableau_de_bord()
