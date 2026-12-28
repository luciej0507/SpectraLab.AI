"""
Page Inférence : section de l'espace de travail (rôle user).

Permet, pour un modèle entraîné, de calculer le seuil optimisé (sur le CSV
val), de mesurer ses performances sur le CSV test, puis d'analyser un cube
entier et de voir les zones anormales sur la photo RGB. Les calculs sont
exécutés par l'API d'inférence, sur le processeur : la page ne fait que les
demander et afficher leur avancement. Ce fichier ne fait qu'assembler la page :
l'interface est dans ui/inference/ et la logique métier dans
modules/apprentissage/gestion_evaluation.py (seuil et test) et
modules/apprentissage/gestion_inference_cube.py (cube).
"""

import streamlit as st

from modules.comptes.auth import require_role
from ui.inference.analyse_cube import carte_cube
from ui.inference.suivi_calcul import carte_calcul, choisir_modele
from ui.sidebar import render_sidebar
from ui.topnav import configurer_page, render_topnav


# Onglets plus visibles : texte plus grand et en gras, cadre autour de chaque
# onglet et fond rouge clair pour l'onglet actif (en plus du soulignement)
STYLE_ONGLETS = """
<style>
[data-testid="stTab"] {
    padding: 0.5rem 1.5rem;
    border: 1px solid rgba(128, 128, 128, 0.45);
    border-radius: 0.5rem 0.5rem 0 0;
}
[data-testid="stTab"] p {
    font-size: 1.2rem;
    font-weight: 700;
}
[data-testid="stTab"][aria-selected="true"] {
    background-color: rgba(200, 16, 46, 0.08);
}
</style>
"""


def main():
    """Assemble l'en-tête commun, le choix du modèle et les deux onglets : évaluation (seuil, test) et cube."""
    # Configuration de la page (doit être la première commande Streamlit).
    configurer_page("Inférence")

    # En-tête, contrôle d'accès (rôle user) et menu latéral.
    render_topnav("Mon Espace")
    require_role("user")
    render_sidebar("Inférence")

    st.title("Inférence")
    st.write(
        "Choisissez un modèle entraîné, calculez son seuil, mesurez ses "
        "performances sur le dataset test, puis analysez un cube entier."
    )

    modele = choisir_modele()
    if modele is None:
        return

    # Deux parties : l'évaluation du modèle, puis l'analyse d'un cube
    st.markdown(STYLE_ONGLETS, unsafe_allow_html=True)
    onglet_evaluation, onglet_cube = st.tabs(["Évaluation du modèle", "Analyse d'un cube"])
    with onglet_evaluation:
        st.info(
            "Le seuil et les métriques sont à calculer une seule fois par modèle : "
            "les résultats sont enregistrés dans MLflow. Selon la quantité de "
            "données, chaque calcul peut prendre plusieurs dizaines de minutes."
        )
        carte_calcul(modele["run_id"], "seuil")
        carte_calcul(modele["run_id"], "test")
    with onglet_cube:
        carte_cube(modele)


main()