"""
Validation du calcul d'inférence sur un cube (étape 1).

Ce script vérifie, sur un cube du split test, que la chaîne de calcul qui sera
reprise par l'API donne les mêmes scores que l'évaluation déjà faite :

    cube -> patches -> préparation (normalisation) -> modèle -> score

Pour cela, on recalcule les scores de quelques patches du cube, puis on les
compare à ceux enregistrés dans MLflow (fichier scores_test.csv, produit par
l'étape "test" de la page Inférence).

Pré-requis :
  - le seuil et le test ont déjà été calculés pour ce modèle ;
  - le split test est patché au format du modèle (par exemple w1_h100_sl1_sc100) ;
  - ce format n'a pas de recouvrement (stride_lines >= n_lines et
    stride_cols >= patch_size).

Lancement, depuis la racine du projet, dans le conteneur de l'API (qui a
accès à MLflow et aux datasets) :
    docker compose exec api python scripts/valider_cube.py

Les réglages sont à modifier juste en dessous.
"""

import os
import sys
import tempfile
from pathlib import Path

# Aucun GPU, comme dans l'API. À faire avant d'importer torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Permet d'exécuter "python scripts/valider_cube.py" depuis la racine du projet
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from torchvision.io import read_image

from modules.apprentissage.entrainement.dataloader_patches import normalize_cube_per_band
from modules.apprentissage.evaluation import mlflow_run
from modules.apprentissage.evaluation.scores import charger_modele_mlflow, verifier_dataset
from modules.apprentissage.patching.data_utils import (
    chemins_cube,
    extract_patches_HSI,
    get_cube,
    lire_format_personnalise,
    lister_cubes,
)


# ---------------------------------------------------------------------------
# Réglages (à modifier)
# ---------------------------------------------------------------------------

# Identifiant du run MLflow du modèle à tester
RUN_ID = "edb459bb5b21453f8529d7d6597e4a0d"

# Cube du split test à analyser (nom sans extension, comme dans lister_cubes)
SPLIT = "test"
NOM_CUBE = "UseCase_1_(Avoine1)_Anomaly_Easy_L9_8"

# Nombre de patches à recalculer (moitié normaux, moitié anormaux si possible)
NB_PATCHES = 200

# Nombre de patches envoyés ensemble au modèle
TAILLE_LOT = 32

# Écart maximal accepté entre notre score et celui enregistré dans MLflow
TOLERANCE = 1e-4


# ---------------------------------------------------------------------------
# Lecture des informations du modèle
# ---------------------------------------------------------------------------

def lire_infos_du_run(run_id):
    """
    Lit dans MLflow ce dont on a besoin : le dataset, le format des patches,
    la fraction du CSV test utilisée par le test, et le seuil.
    """
    run = mlflow_run.lire_run(run_id)
    parametres = run.data.params
    tags = run.data.tags

    for nom in ("dataset", "format_patches"):
        if nom not in parametres:
            raise ValueError(f"Le run n'a pas le paramètre MLflow « {nom} ».")
    if "test_fraction" not in tags:
        raise ValueError("Le test n'a pas encore été fait pour ce modèle : lancez-le d'abord.")

    seuil = mlflow_run.lire_seuil_stocke(run_id)
    if seuil is None:
        raise ValueError("Le seuil n'a pas encore été calculé pour ce modèle.")

    return {
        "dataset": verifier_dataset(parametres["dataset"]),
        "format": parametres["format_patches"],
        "fraction_test": int(float(tags["test_fraction"])),
        "seuil": seuil["seuil"],
    }


def lire_format(nom_format):
    """
    Lit les paramètres du format à partir de son nom (par exemple w1_h100_sl1_sc100)
    et refuse les cas qu'on ne gère pas encore.
    """
    parametres = lire_format_personnalise(nom_format)

    # Pour l'instant, le modèle ne reçoit que des patches d'une seule ligne
    if parametres["n_lines"] != 1:
        raise ValueError("Seul n_lines = 1 est géré pour l'instant.")

    # Pas de recouvrement : le pas doit être au moins égal à la taille du patch
    if (parametres["stride_lines"] < parametres["n_lines"]
            or parametres["stride_cols"] < parametres["patch_size"]):
        raise ValueError(
            f"Le format {nom_format} a des patches qui se recouvrent : "
            "ce cas n'est pas encore géré."
        )
    return parametres


# ---------------------------------------------------------------------------
# Lecture et découpage du cube
# ---------------------------------------------------------------------------

def charger_cube(dataset, split, nom_cube):
    """Lit le cube HSI et son masque annoté (le masque sert à calculer le label de chaque patch)."""
    cubes = lister_cubes(str(dataset), split)
    if nom_cube not in cubes:
        raise ValueError(f"Cube « {nom_cube} » introuvable. Cubes disponibles : {cubes}")

    chemins = chemins_cube(str(dataset), split, nom_cube)

    # Cube de forme (hauteur, largeur, bandes)
    cube, _ = get_cube(chemins["hdr"])
    cube = torch.tensor(cube, dtype=torch.float32)

    masque = read_image(chemins["masque"])[0]

    # La photo RGB servira plus tard à l'affichage : elle doit avoir la taille du cube
    taille_rgb = tuple(read_image(chemins["rgb"]).shape[-2:])
    if taille_rgb != tuple(cube.shape[:2]):
        print(f"ATTENTION : photo RGB {taille_rgb} différente du cube {tuple(cube.shape[:2])}")

    return cube, masque


def decouper(cube, masque, parametres):
    """
    Découpe le cube en patches, comme pendant le patching du dataset.

    Renvoie les patches (tableau numpy de forme N, bandes, n_lines, colonnes)
    et le label de chaque patch (0 = normal, 1 = anormal).
    """
    patches, labels = extract_patches_HSI(
        cube,
        mask=masque,
        n_lines=parametres["n_lines"],
        patch_size=parametres["patch_size"],
        stride_lines=parametres["stride_lines"],
        stride_cols=parametres["stride_cols"],
        full_width=False,
    )
    return patches.numpy(), np.array(labels)


# ---------------------------------------------------------------------------
# Préparation d'un patch (identique à HSIDataset.__getitem__)
# ---------------------------------------------------------------------------

def preparer_patch(patch):
    """
    Prépare un patch pour le modèle, exactement comme pendant l'entraînement.

    patch : tableau numpy (bandes, n_lines, colonnes), par exemple (300, 1, 100)
    Renvoie un tensor (3, bandes, colonnes), par exemple (3, 300, 100).
    """
    # (300, 1, 100) devient (1, 300, 100)
    tableau = np.transpose(patch, (1, 0, 2))

    # Normalisation min-max, avec la même fonction que le dataloader
    tableau = normalize_cube_per_band(tableau)

    # Un seul canal répété 3 fois, car le modèle attend 3 canaux
    tensor = torch.tensor(tableau, dtype=torch.float32)
    return tensor.repeat(3, 1, 1)


def calculer_scores(modele, patches, numeros):
    """Calcule le score d'anomalie des patches demandés (numeros : positions dans patches)."""
    scores = []
    for debut in range(0, len(numeros), TAILLE_LOT):
        lot = numeros[debut:debut + TAILLE_LOT]
        images = torch.stack([preparer_patch(patches[n]) for n in lot])

        # Pas de calcul de gradient en inférence
        with torch.no_grad():
            sortie = modele(images)

        scores.extend(sortie.pred_score.flatten().cpu().tolist())
        print(f"  {len(scores)} / {len(numeros)} patches calculés")
    return np.array(scores)


# ---------------------------------------------------------------------------
# Mise en correspondance avec le CSV du test
# ---------------------------------------------------------------------------

def trouver_lignes_du_cube(df, nom_cube):
    """
    Cherche dans le CSV du test les lignes qui viennent de ce cube.

    Le CSV donne pour chaque patch : le fichier (.dat), son numéro dans ce
    fichier (index) et son label. Il y a un fichier par cube et par label.
    Renvoie un dictionnaire {(label, index) : numéro de ligne du CSV}.
    """
    nom_fichier = f"{nom_cube}_patches.dat"
    lignes = {}
    for numero_ligne, (chemin, index, label) in enumerate(
        zip(df["path_dat"], df["index"], df["label"])
    ):
        if Path(chemin).name == nom_fichier:
            lignes[(int(label), int(index))] = numero_ligne
    return lignes


def associer_patches(labels, lignes_csv):
    """
    Associe chaque patch du cube à sa ligne dans le CSV.

    Dans le CSV, les patches d'un cube sont rangés par label : le patch
    numéro k d'un label correspond à index = k. Renvoie une liste de
    (numéro du patch dans le cube, numéro de ligne du CSV, label).
    Un patch absent du CSV (fraction du test inférieure à 100 %) est ignoré.
    """
    compteur = {0: 0, 1: 0}
    associations = []
    for numero, label in enumerate(labels):
        label = int(label)
        index = compteur[label]
        compteur[label] += 1
        if (label, index) in lignes_csv:
            associations.append((numero, lignes_csv[(label, index)], label))
    return associations


def choisir_echantillon(associations, nb_patches):
    """
    Garde au plus nb_patches associations, réparties régulièrement, avec
    autant de patches normaux que de patches anormaux quand c'est possible.
    """
    echantillon = []
    for label in (0, 1):
        groupe = [a for a in associations if a[2] == label]
        nb_voulu = nb_patches // 2
        if len(groupe) > nb_voulu:
            positions = np.linspace(0, len(groupe) - 1, nb_voulu).astype(int)
            groupe = [groupe[i] for i in positions]
        echantillon.extend(groupe)
    return echantillon


def lire_scores_mlflow(run_id):
    """Télécharge scores_test.csv (colonnes score et label) depuis les artefacts du run."""
    chemin_artefact = f"{mlflow_run.DOSSIER_ARTEFACTS}/scores_test.csv"
    with tempfile.TemporaryDirectory() as dossier:
        chemin = mlflow_run.client_mlflow().download_artifacts(run_id, chemin_artefact, dossier)
        return pd.read_csv(chemin)


# ---------------------------------------------------------------------------
# Les trois vérifications
# ---------------------------------------------------------------------------

def verifier_ordre(df, scores_mlflow):
    """Vérification 1 : scores_test.csv est dans le même ordre que le CSV du test."""
    meme_taille = len(df) == len(scores_mlflow)
    if not meme_taille:
        print(f"ECHEC : le CSV a {len(df)} lignes, scores_test.csv en a {len(scores_mlflow)}.")
        return False

    memes_labels = np.array_equal(
        df["label"].to_numpy() > 0, scores_mlflow["label"].to_numpy() > 0
    )
    print("OK : mêmes labels, ligne par ligne." if memes_labels
          else "ECHEC : les labels ne sont pas dans le même ordre.")
    return memes_labels


def verifier_patches(df, patches, echantillon, nb_a_verifier=10):
    """Vérification 2 : nos patches sont identiques à ceux enregistrés sur le disque."""
    nb_ok = 0
    for numero, ligne, _ in echantillon[:nb_a_verifier]:
        chemin_dat = df.loc[ligne, "path_dat"]
        forme = tuple(np.load(df.loc[ligne, "path_npy"]))
        enregistres = np.memmap(chemin_dat, dtype="float32", mode="r", shape=forme)
        if np.array_equal(enregistres[int(df.loc[ligne, "index"])], patches[numero]):
            nb_ok += 1
    nb_total = min(nb_a_verifier, len(echantillon))
    print(f"{'OK' if nb_ok == nb_total else 'ECHEC'} : {nb_ok} / {nb_total} patches identiques.")
    return nb_ok == nb_total


def verifier_scores(nos_scores, scores_mlflow, echantillon, seuil):
    """Vérification 3 : nos scores sont égaux à ceux de MLflow, et les décisions aussi."""
    lignes = [ligne for _, ligne, _ in echantillon]
    scores_ref = scores_mlflow["score"].to_numpy()[lignes]

    ecarts = np.abs(nos_scores - scores_ref)
    decisions_differentes = int(np.sum((nos_scores >= seuil) != (scores_ref >= seuil)))

    print(f"Écart maximal : {ecarts.max():.2e} (tolérance {TOLERANCE:.0e})")
    print(f"Écart moyen : {ecarts.mean():.2e}")
    print(f"Décisions différentes avec le seuil {seuil:.4f} : {decisions_differentes}")

    ok = ecarts.max() <= TOLERANCE and decisions_differentes == 0
    print("OK : scores identiques." if ok else "ECHEC : scores différents.")
    return ok


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def main():
    print("1. Lecture des informations du modèle")
    infos = lire_infos_du_run(RUN_ID)
    parametres = lire_format(infos["format"])
    print(f"  Dataset : {infos['dataset']}")
    print(f"  Format : {infos['format']}  (test fait avec {infos['fraction_test']} % du CSV)")
    print(f"  Seuil : {infos['seuil']:.4f}")

    print("2. Lecture et découpage du cube")
    cube, masque = charger_cube(infos["dataset"], SPLIT, NOM_CUBE)
    patches, labels = decouper(cube, masque, parametres)
    hauteur, largeur = cube.shape[0], cube.shape[1]
    colonnes_non_couvertes = largeur % parametres["patch_size"]
    print(f"  Cube : {hauteur} lignes, {largeur} colonnes, {cube.shape[2]} bandes")
    print(f"  {len(patches)} patches ({int(labels.sum())} anormaux)")
    print(f"  Colonnes non couvertes sur le bord droit : {colonnes_non_couvertes}")

    print("3. Mise en correspondance avec le CSV du test")
    csv_absolu, _ = mlflow_run.preparer_csv(RUN_ID, SPLIT, infos["fraction_test"])
    df = pd.read_csv(csv_absolu)
    lignes_csv = trouver_lignes_du_cube(df, NOM_CUBE)
    associations = associer_patches(labels, lignes_csv)
    echantillon = choisir_echantillon(associations, NB_PATCHES)
    print(f"  {len(associations)} patches de ce cube sont dans le CSV, {len(echantillon)} choisis")
    if not echantillon:
        raise ValueError("Aucun patch de ce cube dans le CSV du test.")

    print("4. Vérifications")
    scores_mlflow = lire_scores_mlflow(RUN_ID)
    ordre_ok = verifier_ordre(df, scores_mlflow)
    patches_ok = verifier_patches(df, patches, echantillon)

    print("5. Calcul des scores avec le modèle")
    modele = charger_modele_mlflow(RUN_ID)
    numeros = [numero for numero, _, _ in echantillon]
    nos_scores = calculer_scores(modele, patches, numeros)
    scores_ok = verifier_scores(nos_scores, scores_mlflow, echantillon, infos["seuil"])

    print("Résultat global :", "VALIDE" if (ordre_ok and patches_ok and scores_ok) else "A ANALYSER")


# Le code ci-dessous ne s'exécute que si on lance directement ce fichier
if __name__ == "__main__":
    main()