"""Navigation de la page Apprentissage : frise, bandeau du dataset, dernier entraînement et retour."""

import streamlit as st

from modules.accueil_user import formater_date
from modules.apprentissage.etape_lancement_suivi import etat_du_run
from modules.apprentissage.frise import ETAPES, etape_accessible, libelle_etape
from modules.apprentissage.gestion_entrainement import oublier_run
from modules.datasets.chemins import DATASETS_PATH
from modules.datasets.exploration_dataset import chemin_relatif
from ui.apprentissage import etat
from ui.apprentissage.styles import css_etapes_validees


def frise(validees):
    """Affiche la frise : un bouton par étape, sur une seule ligne.

    L'étape active est en couleur, une étape validée est en vert. Une étape
    est désactivée tant que les étapes précédentes ne sont pas validées.
    """
    # Injection du CSS des étapes validées (rien à injecter sinon)
    css = css_etapes_validees(validees)
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    colonnes = st.columns(len(ETAPES))
    for index, colonne in enumerate(colonnes):
        actif = st.session_state[etat.ETAPE] == index
        clic = colonne.button(
            libelle_etape(index, validees[index]),
            key=f"frise_{index}",
            type="primary" if actif else "secondary",
            disabled=not etape_accessible(index, validees),
            width="stretch",
        )
        # Clic sur une étape : on la rend active et on recharge la page
        if clic:
            st.session_state[etat.ETAPE] = index
            st.rerun()


def bandeau_dataset(run):
    """Affiche sous la frise le nom du dataset concerné (dès la 2e étape).

    run est le dernier entraînement de l'utilisateur, ou None. A l'étape 4,
    s'il y en a un, on affiche son dataset : il peut être différent de celui
    choisi ensuite à l'étape 1.
    """
    etape = st.session_state[etat.ETAPE]
    # A l'étape 1, on est en train de choisir : pas de bandeau
    if etape == 0:
        return

    if etape == etat.ETAPE_LANCEMENT and run is not None:
        texte = "Dataset de l'entraînement"
        chemin = run["dataset"]
    else:
        texte = "Dataset sélectionné"
        chemin = st.session_state[etat.DATASET]

    # Aucun dataset connu (session perdue par exemple) : rien à afficher
    if chemin is None:
        return

    with st.container(border=True):
        st.markdown(f"{texte} : **{chemin_relatif(DATASETS_PATH, chemin)}**")


def message_entrainement(run):
    """Signale le dernier entraînement, avec son état et sa date.

    Un entraînement fini peut être masqué : ses fichiers et son run MLflow
    sont conservés.
    """
    # "vivant" : l'entraînement attend son tour ou est en train de tourner
    if run["vivant"]:
        # Pas encore de date de fin : on affiche la date de la demande
        date = formater_date(run["cree_le"])
        st.info(f"Un entraînement est en cours, lancé le {date}.")
    else:
        libelles = {
            "termine": "terminé le",
            "arrete": "arrêté le",
            "erreur": "en erreur depuis le",
        }
        texte_etat = libelles.get(etat_du_run(run), "terminé le")
        date = formater_date(run["termine_le"])
        st.info(f"Dernier entraînement {texte_etat} {date}.")

    colonne_voir, colonne_masquer, _ = st.columns([2, 1, 3])
    if colonne_voir.button("Voir le suivi de l'entraînement", width="stretch"):
        st.session_state[etat.ETAPE] = etat.ETAPE_LANCEMENT
        st.rerun()
    # Un entraînement en cours ne peut pas être masqué
    if not run["vivant"] and colonne_masquer.button("Masquer", width="stretch"):
        oublier_run(st.session_state.get("username"))
        st.rerun()


def bouton_retour():
    """Affiche un bouton pour revenir à l'étape précédente (dès la 2e étape).

    Revenir en arrière ne réinitialise rien : seule l'étape active change,
    comme lors d'un clic sur la frise.
    """
    etape = st.session_state[etat.ETAPE]
    # Pas de retour possible depuis la première étape
    if etape == 0:
        return

    st.divider()
    if st.button("Retour à l'étape précédente", key="bouton_retour"):
        st.session_state[etat.ETAPE] = etape - 1
        st.rerun()