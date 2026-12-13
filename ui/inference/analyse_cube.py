"""Interface de la page Inférence : analyse d'un cube entier (carte 3).

Logique métier dans modules/apprentissage/gestion_inference_cube.py.

Le modèle est appliqué à tous les patches d'un cube choisi par l'utilisateur,
puis les zones déclarées anormales sont superposées à la photo RGB du cube.

Le calcul est fait par l'API, sur le processeur. La carte affiche l'état du
calcul, sa progression, son résultat, la carte et le journal. Tant que le
calcul est actif, la carte se rafraîchit toute seule (comme les cartes 1 et 2).
"""

from html import escape

import streamlit as st

from modules.accueil_user import formater_date
from modules.api_client import ErreurApi
from modules.apprentissage.gestion_evaluation import (
    ETAPE_SEUIL,
    etat_de_l_evaluation,
    lire_derniere_reussite,
    lire_journal,
)
from modules.apprentissage.gestion_inference_cube import (
    AVERTISSEMENT_ENTRAINEMENT,
    NOM_JOURNAL_CUBE,
    decrire_format,
    demander_analyse,
    demander_arret_analyse,
    description_carte,
    etiquette_cube,
    format_gere,
    legende_carte,
    lignes_metriques_cube,
    lignes_resultat_cube,
    lire_carte,
    lire_derniere_reussite_cube,
    lire_inference_cube,
    lister_cubes_disponibles,
    nom_dataset,
    nom_fichier_carte,
    un_calcul_tourne,
)
from modules.jobs import get_jobs_collection
from ui.inference.suivi_calcul import (
    INTERVALLE_SUIVI,
    LIBELLES_ETAT,
    afficher_matrice,
    barre_progression,
    messages_etat,
)

TITRE = "Analyse d'un cube"

EXPLICATION = (
    "Le modèle est appliqué à tous les patches d'un cube, puis les zones "
    "déclarées anormales sont superposées à la photo RGB du cube."
)


def texte_note(format_patches):
    """Renvoie la note qui prévient l'utilisateur de ce que fait l'analyse (le format vient du modèle choisi)."""
    return f"""
**À savoir avant de lancer l'analyse**

Le cube sera découpé en patches, de la même taille que ceux utilisés pour entraîner le modèle (ici : {decrire_format(format_patches)}).
- Un patch est déclaré anormal si son score atteint le seuil du modèle (carte 1).
- Les colonnes qui ne forment pas un patch complet sur le bord droit du cube ne sont pas analysées : elles sont hachurées sur la carte.
- Le calcul peut durer plusieurs minutes, selon le format de patches.
"""


# Couleurs des formes de la légende (les mêmes que sur la carte, voir carte_cube.py)
FOND_VIGNETTE = "#6b5a4a"
BLEU = "rgba(86,180,233,0.6)"
HACHURES = "repeating-linear-gradient(45deg, rgba(128,128,128,0.85) 0 4px, transparent 4px 8px)"
STYLES_VIGNETTE = {
    "remplissage": f"background: linear-gradient({BLEU}, {BLEU}), {FOND_VIGNETTE};",
    "contour": f"background: {FOND_VIGNETTE}; border: 3px solid #F0E442; box-shadow: 0 0 0 1px #000;",
    "les_deux": (
        f"background: linear-gradient({BLEU}, {BLEU}), {FOND_VIGNETTE}; "
        "border: 3px solid #F0E442; box-shadow: 0 0 0 1px #000;"
    ),
    "hachures": f"background: {HACHURES}, {FOND_VIGNETTE};",
    "rien": f"background: {FOND_VIGNETTE};",
}


# ---------------------------------------------------------------------------
# Appels à l'API gardés en mémoire
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False, ttl=60)
def charger_cubes(utilisateur, run_id):
    """
    Demande à l'API les cubes des datasets autorisés (gardés une minute : la page
    se recharge souvent). Une erreur de l'API n'est pas mise en mémoire.
    """
    return lister_cubes_disponibles(run_id, utilisateur)


@st.cache_data(show_spinner=False, max_entries=10)
def charger_carte(utilisateur, run_id, date_calcul):
    """
    Demande à l'API l'image de la carte (octets PNG).

    La date du calcul fait partie de la clé du cache : après un nouveau calcul,
    l'image est redemandée.
    """
    return lire_carte(run_id, utilisateur)


# ---------------------------------------------------------------------------
# Choix du cube et lancement
# ---------------------------------------------------------------------------

def choisir_cube(run_id, utilisateur):
    """
    Affiche le choix du dataset et du cube. Renvoie (dataset, cube) : le nom du
    dataset et le dictionnaire du cube ({"split", "nom_cube", "role"}), le cube
    valant None s'il n'y a rien à proposer.
    """
    try:
        datasets = charger_cubes(utilisateur, run_id)
    except ErreurApi as erreur:
        st.error(f"Liste des cubes indisponible : {erreur}")
        return None, None

    if not datasets:
        st.caption("Aucun dataset autorisé et complet : demandez l'accès à un dataset à l'administrateur.")
        return None, None

    # Le dataset d'entraînement du modèle est proposé en premier
    datasets = sorted(datasets, key=lambda element: not element["modele"])
    colonnes = st.columns(2)
    par_nom = {element["dataset"]: element for element in datasets}
    dataset = colonnes[0].selectbox(
        "Dataset",
        list(par_nom),
        format_func=lambda nom: nom + (" (dataset du modèle)" if par_nom[nom]["modele"] else ""),
        key=f"inf_cube_dataset_{run_id}",
    )

    cubes = par_nom[dataset]["cubes"]
    if not cubes:
        colonnes[1].caption("Aucun cube dans ce dataset.")
        return dataset, None

    # La clé contient le dataset : changer de dataset remet le choix à zéro
    position = colonnes[1].selectbox(
        "Cube",
        range(len(cubes)),
        format_func=lambda i: etiquette_cube(cubes[i]),
        key=f"inf_cube_nom_{run_id}_{dataset}",
    )
    cube = cubes[position]

    # Un cube vu par le modèle donne des résultats trop favorables
    if cube.get("role") == "entrainement":
        st.warning(AVERTISSEMENT_ENTRAINEMENT)
    elif cube.get("role") == "validation":
        st.caption("Ce cube a servi à calculer le seuil du modèle.")
    return dataset, cube


def raison_de_blocage(modele):
    """
    Renvoie le texte qui explique pourquoi l'analyse ne peut pas être lancée,
    ou None si elle peut l'être.
    """
    gere, raison = format_gere(modele["format_patches"])
    if not gere:
        return raison
    if lire_derniere_reussite(modele["run_id"], ETAPE_SEUIL) is None:
        return "Calculez d'abord le seuil (carte 1) pour pouvoir analyser un cube."
    if un_calcul_tourne(get_jobs_collection()):
        return "Un calcul (seuil, test ou cube) est en cours sur le serveur : attendez sa fin."
    return None


def boutons(modele, utilisateur, evaluation, actif):
    """Affiche le choix du cube et le bouton de lancement (ou le bouton d'arrêt si le calcul est actif)."""
    run_id = modele["run_id"]

    if actif:
        st.caption(f"Analyse en cours : {evaluation['nom_cube']} (dataset {nom_dataset(evaluation['dataset'])}).")
        # Une fois l'arrêt demandé, le bouton n'a plus lieu d'être
        if not evaluation["arret_demande"]:
            if st.button("Arrêter le calcul", key=f"inf_cube_arret_{run_id}"):
                try:
                    demander_arret_analyse(run_id, utilisateur)
                except ErreurApi as erreur:
                    st.error(str(erreur))
                else:
                    st.rerun()
        return

    dataset, cube = choisir_cube(run_id, utilisateur)

    raison = raison_de_blocage(modele)
    if raison:
        st.caption(raison)

    deja_fait = evaluation is not None and evaluation["etat_job"] == "termine"
    texte = "Analyser un autre cube" if deja_fait else "Analyser ce cube"
    bloque = raison is not None or cube is None

    if st.button(texte, key=f"inf_cube_lancer_{run_id}", type="primary", disabled=bloque):
        try:
            demander_analyse(run_id, dataset, cube["split"], cube["nom_cube"], utilisateur)
        except (ValueError, ErreurApi) as erreur:
            st.error(f"Impossible de lancer le calcul : {erreur}")
        else:
            # Rechargement de toute la page : la carte se met à se rafraîchir toute seule
            st.rerun()


# ---------------------------------------------------------------------------
# Résultat
# ---------------------------------------------------------------------------

def afficher_legende(resultat):
    """
    Affiche la légende en texte, avec devant chaque ligne une petite vignette qui
    reprend la forme dessinée sur la carte. Le texte dit tout : la vignette ne fait que l'illustrer.
    """
    st.markdown("**Légende**")
    lignes = []
    for marque, nom, sens in legende_carte(resultat["avec_masque"], resultat.get("metriques")):
        vignette = (
            f'<span aria-hidden="true" style="flex: none; width: 22px; height: 22px; '
            f'box-sizing: border-box; margin-top: 2px; {STYLES_VIGNETTE[marque]}"></span>'
        )
        texte = f"<span><b>{escape(nom)}</b> {escape(sens)}</span>"
        lignes.append(f'<div style="display: flex; gap: 0.7rem; margin-bottom: 0.8rem;">{vignette}{texte}</div>')
    st.markdown("".join(lignes), unsafe_allow_html=True)


def afficher_carte(run_id, utilisateur, reussite, resultat):
    """Affiche l'image du dernier cube analysé à gauche, sa légende à droite, et un bouton de téléchargement."""
    try:
        image = charger_carte(utilisateur, run_id, reussite["termine_le"])
    except ErreurApi as erreur:
        st.caption(f"Carte indisponible : {erreur}")
        return

    gauche, droite = st.columns([2, 1], gap="large")
    with gauche:
        st.image(image, caption=description_carte(reussite["nom_cube"], resultat), width="stretch")
        st.download_button(
            "Télécharger la carte (PNG)",
            data=image,
            file_name=nom_fichier_carte(reussite["nom_cube"]),
            mime="image/png",
            key=f"inf_cube_telechargement_{run_id}",
        )
    with droite:
        afficher_legende(resultat)


def afficher_resultat(run_id, utilisateur, reussite):
    """Affiche les chiffres et la carte du dernier calcul réussi, avec sa date."""
    if reussite is None:
        st.caption("Aucun résultat pour le moment.")
        return

    st.markdown("**Dernier résultat**")
    dataset = f"dataset {nom_dataset(reussite['dataset'])}, " if reussite.get("dataset") else ""
    st.caption(
        f"Cube {reussite['nom_cube']} ({dataset}split {reussite['split']}), "
        f"calculé le {formater_date(reussite['termine_le'])}"
    )

    resultat = reussite["statut"].get("resultat")
    if not resultat:
        st.caption("Le résultat de ce calcul n'est pas lisible.")
        return

    # Un bandeau de chiffres clés (patches analysés, déclarés anormaux, durée)
    lignes = lignes_resultat_cube(resultat)
    colonnes = st.columns(3)
    for colonne, (nom, valeur) in zip(colonnes, (lignes[0], lignes[1], lignes[5])):
        colonne.metric(nom, valeur, border=True)
    # Sous les tuiles, seulement les chiffres qu'elles ne montrent pas
    st.markdown("  \n".join(f":gray[{nom}] : **{valeur}**" for nom, valeur in lignes[2:5]))

    # Les métriques existent seulement si le cube avait un masque annoté
    metriques = lignes_metriques_cube(resultat)
    if metriques:
        st.markdown("**Métriques sur les patches** (comparés au masque annoté)")
        st.markdown("  \n".join(f":gray[{nom}] : **{valeur}**" for nom, valeur in metriques))
        afficher_matrice(resultat["metriques"])
    elif resultat["avec_masque"]:
        st.caption("Les métriques ne sont pas calculées : le masque ne contient qu'une seule sorte de patch.")
    else:
        st.caption("Ce cube n'a pas de masque annoté : pas de métriques.")

    afficher_carte(run_id, utilisateur, reussite, resultat)


# ---------------------------------------------------------------------------
# La carte 3
# ---------------------------------------------------------------------------

def contenu_carte(modele, etait_actif):
    """
    Contenu de la carte 3. Cette fonction est un fragment : tant que le calcul
    est actif, elle se relance toute seule sans recharger la page.
    """
    run_id = modele["run_id"]
    utilisateur = st.session_state.get("username")

    evaluation = lire_inference_cube(run_id)
    etat = etat_de_l_evaluation(evaluation) if evaluation else None
    actif = bool(evaluation and evaluation["vivant"])

    # Le calcul vient de se terminer : on recharge toute la page, ce qui arrête
    # le rafraîchissement automatique et met à jour les autres cartes
    if etait_actif and not actif:
        st.rerun()

    st.markdown(f"**{TITRE}**")
    st.caption(EXPLICATION)
    st.info(texte_note(modele["format_patches"]))

    boutons(modele, utilisateur, evaluation, actif)

    if etat is not None:
        libelle, couleur = LIBELLES_ETAT[etat]
        st.badge(libelle, color=couleur)
        messages_etat(evaluation, etat, actif)
        if etat == "en_cours":
            barre_progression(evaluation["statut"])

    # Le dernier bon résultat reste affiché même si un nouveau calcul échoue
    afficher_resultat(run_id, utilisateur, lire_derniere_reussite_cube(run_id))

    if evaluation is not None:
        with st.expander("Journal"):
            journal = lire_journal(evaluation["dossier"], nom_journal=NOM_JOURNAL_CUBE)
            st.code(journal or "Aucune sortie pour le moment.", language=None)


def carte_cube(modele):
    """Affiche la carte 3 du modèle choisi, avec rafraîchissement automatique si le calcul est actif."""
    evaluation = lire_inference_cube(modele["run_id"])
    etait_actif = bool(evaluation and evaluation["vivant"])

    # Rafraîchissement automatique seulement tant que le calcul est actif
    fragment = st.fragment(run_every=INTERVALLE_SUIVI if etait_actif else None)(contenu_carte)
    with st.container(border=True):
        fragment(modele, etait_actif)
