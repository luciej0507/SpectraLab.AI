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
    lire_scores_csv,
    lister_cubes_disponibles,
    nom_dataset,
    nom_fichier_carte,
    nom_fichier_resultat,
    resume_json,
    un_calcul_tourne,
)
from modules.apprentissage.image_legende import carte_avec_legende
from modules.jobs import get_jobs_collection
from ui.inference.suivi_calcul import (
    INTERVALLE_SUIVI,
    LIBELLES_ETAT,
    STYLE_TUILES,
    barre_progression,
    messages_etat,
)

def texte_note(format_patches):
    """Renvoie le texte de l'encadré : le principe de l'analyse, puis ce qu'il faut savoir.

    Le format des patches vient du modèle choisi.
    """
    return f"""
**Principe**

Le modèle examine le cube patch par patch, puis les zones jugées anormales sont mises en évidence sur la photo RGB.

**À savoir**

- Les patches ont la même taille qu'à l'entraînement (ici : {decrire_format(format_patches)}).
- Un patch est anormal si son score atteint le seuil, calculé dans l'onglet « Évaluation du modèle ».
- Sur le bord droit, les colonnes qui ne forment pas un patch complet ne sont pas analysées (hachurées sur la carte).
- Le calcul peut durer plusieurs minutes.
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
        "Datasets disponibles",
        list(par_nom),
        format_func=lambda nom: nom + (" (utilisé pour l'entraînement)" if par_nom[nom]["modele"] else ""),
        key=f"inf_cube_dataset_{run_id}",
    )

    # Étiquette de couleur quand c'est le dataset d'entraînement du modèle
    if par_nom[dataset]["modele"]:
        colonnes[0].badge("Dataset utilisé pour entraîner ce modèle", color="blue")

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
        return "Calculez d'abord le seuil (onglet « Évaluation du modèle ») pour pouvoir analyser un cube."
    if un_calcul_tourne(get_jobs_collection()):
        return "Un calcul (seuil, test ou cube) est en cours sur le serveur : attendez sa fin."
    return None


def boutons(modele, utilisateur, evaluation, actif):
    """Affiche le choix du cube et le bouton de lancement (ou le bouton d'arrêt si le calcul est actif)."""
    run_id = modele["run_id"]

    if actif:
        st.caption(texte_brut(
            f"Analyse en cours : {evaluation['nom_cube']} "
            f"(dataset {nom_dataset(evaluation['dataset'])})."
        ))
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

    # Image à télécharger : quelques informations, la carte puis la légende
    titres = [
        f"Cube : {reussite['nom_cube']} (split {reussite['split']})",
        f"Dataset : {nom_dataset(reussite.get('dataset'))}",
        f"Seuil : {resultat['seuil']:.4f} | Calculé le {formater_date(reussite['termine_le'])}",
    ]
    legende = legende_carte(resultat["avec_masque"], resultat.get("metriques"))
    image_complete = carte_avec_legende(image, titres, legende)

    gauche, droite = st.columns([2, 1], gap="large")
    with gauche:
        st.image(image, caption=description_carte(reussite["nom_cube"], resultat), width="stretch")
        st.download_button(
            "Télécharger la carte et sa légende (PNG)",
            data=image_complete,
            file_name=nom_fichier_carte(reussite["nom_cube"]),
            mime="image/png",
            key=f"inf_cube_telechargement_{run_id}",
        )
    with droite:
        afficher_legende(resultat)


def texte_brut(texte):
    """Empêche Streamlit de prendre les "_" d'un nom de fichier pour de l'italique."""
    return texte.replace("_", "\\_")


def boutons_telechargement(modele, reussite, resultat):
    """Affiche les boutons pour télécharger les scores (CSV) et le résumé (JSON)."""
    run_id = modele["run_id"]
    nom_cube = reussite["nom_cube"]
    gauche, droite = st.columns(2)

    scores = lire_scores_csv(reussite["dossier"])
    if scores is None:
        gauche.caption("Le fichier des scores est introuvable.")
    else:
        # on_click="ignore" : la page n'est pas rechargée au téléchargement
        gauche.download_button(
            "Télécharger les scores (CSV)",
            data=scores,
            file_name=nom_fichier_resultat("scores", nom_cube, "csv"),
            mime="text/csv",
            key=f"inf_cube_scores_{run_id}",
            on_click="ignore",
            width="stretch",
        )

    droite.download_button(
        "Télécharger le résumé (JSON)",
        data=resume_json(modele, reussite, resultat),
        file_name=nom_fichier_resultat("resume", nom_cube, "json"),
        mime="application/json",
        key=f"inf_cube_resume_{run_id}",
        on_click="ignore",
        width="stretch",
    )


def afficher_resultat(modele, utilisateur, reussite):
    """Affiche les chiffres et la carte du dernier calcul réussi, avec sa date."""
    if reussite is None:
        st.caption("Aucun résultat pour le moment.")
        return

    run_id = modele["run_id"]
    st.markdown("**Dernier résultat**")
    dataset = f"dataset {nom_dataset(reussite['dataset'])}, " if reussite.get("dataset") else ""
    st.caption(texte_brut(
        f"Cube {reussite['nom_cube']} ({dataset}split {reussite['split']}), "
        f"calculé le {formater_date(reussite['termine_le'])}"
    ))

    resultat = reussite["statut"].get("resultat")
    if not resultat:
        st.caption("Le résultat de ce calcul n'est pas lisible.")
        return

    # Première ligne de cases : seuil, patches analysés, anormaux et durée
    lignes = dict(lignes_resultat_cube(resultat))
    tuiles = [
        ("Seuil", "tuile-seuil-cube"),
        ("Patches analysés", None),
        ("Patches déclarés anormaux", None),
        ("Durée du calcul", "tuile-duree-cube"),
    ]
    st.markdown(STYLE_TUILES, unsafe_allow_html=True)
    for colonne, (nom, cle) in zip(st.columns(4), tuiles):
        # La clé du conteneur donne la classe CSS des cases en couleur
        with colonne.container(key=cle):
            st.metric(nom, lignes[nom], border=True)

    # Sous les cases, les informations sur le cube. Deux espaces + retour = saut de ligne
    st.markdown("  \n".join(
        f":gray[{nom}] : **{lignes[nom]}**"
        for nom in ("Taille du cube", "Pixels non analysés")
    ))

    # Les métriques existent seulement si le cube avait un masque annoté
    metriques = lignes_metriques_cube(resultat)
    if metriques:
        st.markdown("**Qualité de la détection sur ce cube**")
        st.caption(
            "Mesurée en comparant, patch par patch, la réponse du modèle aux "
            "anomalies réellement présentes sur le cube."
        )
        for colonne, (nom, valeur) in zip(st.columns(len(metriques)), metriques):
            colonne.metric(nom, valeur, border=True)
    elif resultat["avec_masque"]:
        st.caption("Les métriques ne sont pas calculées : le masque ne contient qu'une seule sorte de patch.")
    else:
        st.caption("Ce cube n'a pas de masque annoté : pas de métriques.")

    boutons_telechargement(modele, reussite, resultat)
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

    st.info(texte_note(modele["format_patches"]))

    boutons(modele, utilisateur, evaluation, actif)

    if etat is not None:
        libelle, couleur = LIBELLES_ETAT[etat]
        st.badge(libelle, color=couleur)
        messages_etat(evaluation, etat, actif)
        if etat == "en_cours":
            barre_progression(evaluation["statut"])

    # Le dernier bon résultat reste affiché même si un nouveau calcul échoue
    afficher_resultat(modele, utilisateur, lire_derniere_reussite_cube(run_id))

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