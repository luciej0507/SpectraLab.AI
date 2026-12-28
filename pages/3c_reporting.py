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

from modules import espace_disque, journal_securite, monitoring
from modules.accueil_user import formater_date, formater_duree
from modules.api_client import api_disponible
from modules.comptes.auth import require_role
from modules.config import MLFLOW_URL_PUBLIQUE
from modules.journal_api import get_journal_collection
from modules.jobs import TERMINE, get_jobs_collection
from modules.monitoring import LIBELLES_ETATS, LIBELLES_TYPES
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
    """Affiche une carte par alerte, ou un message si tout va bien."""
    st.subheader("Alertes")
    if not alertes:
        st.success("Aucune alerte.", icon=":material/check_circle:")
        return

    for alerte in alertes:
        with st.container(border=True):
            titre = alerte["titre"]
            if alerte["date"] is not None:
                titre += f" (dernier cas : {formater_date(alerte['date'])})"
            st.warning(titre, icon=":material/warning:")

            if alerte["lignes"]:
                tableau(alerte["lignes"])
            st.caption(f"À faire : {alerte['conseil']}")

            # Une panne en cours (sans date) ne peut pas être marquée comme lue
            if alerte["date"] is not None and st.button(
                "Marquer comme lue", key=f"alerte_{alerte['cle']}"
            ):
                monitoring.marquer_lue(
                    monitoring.get_alertes_collection(),
                    alerte,
                    st.session_state.get("username"),
                )
                st.rerun(scope="fragment")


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


# Explication en clair des codes de réponse de l'API
MOTIFS = {
    401: "Session expirée ou absente",
    403: "Droits insuffisants",
    404: "Élément introuvable",
    405: "Action non autorisée à cette adresse",
    409: "Impossible pour le moment (par exemple : calcul déjà en cours)",
    422: "Demande incomplète ou incorrecte",
}


def motif(requete):
    """Explique en clair pourquoi une requête a échoué."""
    if requete["statut"] >= 500:
        return "Problème interne de l'API"
    if requete["route"] == "inconnue":
        return "Adresse inexistante"
    return MOTIFS.get(requete["statut"], "Demande refusée")


def libelle_route(methode_et_route):
    """Renvoie le texte lisible d'une route, ou la route elle-même si elle est inconnue."""
    # "inconnue" : l'adresse demandée n'existe pas dans l'API
    if methode_et_route.endswith(" inconnue"):
        return "Adresse inexistante"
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
    colonnes[1].metric("Pannes de l'API", resume["erreurs"], border=True)
    colonnes[2].metric("Demandes refusées", resume["refus"], border=True)
    colonnes[3].metric(
        "Temps de réponse médian", f"{resume['latence_mediane_ms']:.0f} ms", border=True
    )

    st.info(
        "**Comment lire ces chiffres ?**\n"
        "- **Panne** : l'API a rencontré un problème et n'a pas pu répondre. "
        "À vérifier dans le journal (`docker compose logs api`).\n"
        "- **Refus** : l'API fonctionne, mais n'a pas accepté la demande (session expirée, "
        "droits insuffisants, élément introuvable...). En général, il n'y a rien à faire.\n"
        "- **Temps de réponse médian** : la moitié des demandes ont reçu une réponse "
        "plus vite que ce temps.",
        icon=":material/help:",
    )

    st.markdown("**Dernières pannes et demandes refusées**")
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
                "Nature": "Panne" if e["statut"] >= 500 else "Refus",
                "Motif": motif(e),
            }
            for e in erreurs
        ])
    else:
        st.success("Aucune panne ni demande refusée sur la période.", icon=":material/check_circle:")

    st.markdown("**Détail par action**")
    tableau([
        {
            "Action": libelle_route(r["route"]),
            "Requêtes": r["nombre"],
            "Pannes": r["erreurs"],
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
            "Fait par": e.get("auteur") or INCONNU,
            # Case vide si l'action ne concerne pas un autre compte (une connexion)
            "Compte concerné": e.get("cible") or "",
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

# Le détail est gardé une heure : parcourir tous les fichiers peut être long
@st.cache_data(ttl=3600, show_spinner="Calcul de l'espace utilisé...")
def analyser_espace():
    """Renvoie le détail de l'espace occupé par les datasets et les modèles."""
    return espace_disque.analyser_espace(get_jobs_collection())


def demander_detail_espace():
    """Retient que l'administrateur veut voir le détail de l'espace disque."""
    st.session_state["voir_espace"] = True


def section_espace():
    """Place libre sur le serveur, puis détail par dataset et par modèle."""
    st.subheader("Espace disque")
    disque = espace_disque.lire_disque()
    if disque is None:
        st.warning("Le dossier des datasets est inaccessible.", icon=":material/warning:")
        return

    taille = espace_disque.formater_taille
    colonnes = st.columns(3)
    colonnes[0].metric("Capacité totale", taille(disque["total"]), border=True)
    colonnes[1].metric("Utilisé", taille(disque["utilise"]), border=True)
    colonnes[2].metric("Libre", taille(disque["libre"]), border=True)
    # Une partie du disque peut être réservée au système : on calcule la part
    # utilisée sur l'espace réellement utilisable
    part = disque["utilise"] / (disque["utilise"] + disque["libre"])
    st.progress(part, text=f"{part * 100:.0f} % du disque utilisé")

    # Le détail n'est calculé que si l'administrateur le demande
    if not st.session_state.get("voir_espace"):
        st.button("Calculer le détail", on_click=demander_detail_espace)
        return

    if st.button("Actualiser le détail", icon=":material/refresh:"):
        analyser_espace.clear()
    detail = analyser_espace()
    st.caption("Détail gardé pendant une heure. Du plus gros au plus petit.")

    st.markdown("**Datasets**")
    if detail["datasets"]:
        tableau([
            {
                "Dataset": d["nom"],
                "Données d'origine": taille(d["origine"]),
                "Patches": taille(d["patches"]),
                "Total": taille(d["total"]),
            }
            for d in detail["datasets"]
        ])
    else:
        st.info("Aucun dataset.")

    st.markdown("**Modèles**")
    if detail["modeles"]:
        tableau([
            {
                "Date": m["date"],
                "Modèle": m["modele"],
                "Dataset": m["dataset"],
                "Lancé par": m["utilisateur"],
                "Taille": taille(m["total"]),
            }
            for m in detail["modeles"]
        ])
    else:
        st.info("Aucun modèle.")

    st.caption(
        "Autres fichiers des entraînements (base MLflow, seuils et tests, cubes analysés) : "
        f"{taille(detail['reste_entrainements'])}."
    )
    if detail["autres"] is not None:
        st.caption(
            "Autres fichiers du disque (hors application, par exemple d'autres personnes) : "
            f"{taille(detail['autres'])}."
        )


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

    alertes = monitoring.calculer_alertes(calculs, resume, analyses, api_repond, noms)
    section_alertes(
        monitoring.alertes_non_lues(alertes, monitoring.get_alertes_collection())
    )

    onglet_calculs, onglet_api, onglet_modeles, onglet_securite, onglet_espace = st.tabs(
        ["Calculs", "API", "Modèles", "Sécurité", "Espace disque"]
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
    with onglet_espace:
        section_espace()


configurer_page("Espace Admin")

render_topnav("Administration")

require_role("admin")

render_sidebar("Reporting", SECTIONS_ADMIN, "Administration")

st.title("Reporting")
st.caption(f"Mise à jour automatique toutes les {INTERVALLE_RAFRAICHISSEMENT} secondes.")

tableau_de_bord()