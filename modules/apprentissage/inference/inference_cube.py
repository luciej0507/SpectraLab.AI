"""
Inférence du modèle sur un cube hyperspectral entier, lancée par l'API.

Utilisation : python inference_cube.py --dossier <dossier_du_calcul>

Le dossier du calcul contient config.json, écrit par l'API :

    {"run_id": "...", "dataset": "...", "split": "test", "nom_cube": "..."}

    run_id   : identifiant du run MLflow qui contient le modèle
    dataset  : chemin du dataset qui contient le cube (celui du modèle si absent)
    split    : split du dataset où se trouve le cube (train, val ou test)
    nom_cube : nom du cube, sans extension (comme dans lister_cubes)

Le format des patches est lu dans les paramètres du run MLflow (format_patches).
Le seuil est celui enregistré par l'étape "seuil". Le cube peut venir d'un autre
dataset que celui de l'entraînement, à condition d'avoir le même nombre de bandes.

Le script :
  1. lit le cube, la photo RGB et le masque annoté s'il existe ;
  2. découpe le cube en patches, sans recouvrement ;
  3. calcule le score de chaque patch et le compare au seuil
     (un patch est ANORMAL si score >= seuil) ;
  4. reconstruit la carte des zones anormales et la superpose à la photo RGB.

Il écrit dans le dossier du calcul :
    status.json : état et avancement (lu par Streamlit)
    scores.csv  : une ligne par patch (position, score, décision, label)
    carte.png   : la photo RGB avec les zones colorées

Carte carte.png (voir carte_cube.py) :
    remplissage bleu ciel : patch déclaré anormal par le modèle
    contour jaune         : anomalie du masque annoté (s'il existe)
    hachures grises       : zones non analysées (bords que les patches ne couvrent pas)

Pour l'instant, seuls les formats avec n_lines = 1 et sans recouvrement
(par exemple w1_h100_sl1_sc100) sont gérés.

Test à la main, depuis la racine du projet, dans le conteneur de l'API :
    mkdir -p /tmp/calcul_cube
    echo '{"run_id": "...", "split": "test", "nom_cube": "..."}' > /tmp/calcul_cube/config.json
    (ajouter "dataset" pour analyser un cube d'un autre dataset que celui du modèle)
    python modules/apprentissage/inference/inference_cube.py --dossier /tmp/calcul_cube
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Aucun GPU : l'inférence se fait sur le processeur. À faire avant d'importer torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Permet de lancer ce fichier directement (la racine du projet doit être
# dans le chemin de Python pour les "import modules...")
sys.path.append(str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
import torch
from torchvision.io import read_image, write_png

from modules.apprentissage.entrainement.dataloader_patches import normalize_cube_per_band
from modules.apprentissage.inference.carte_cube import fabriquer_image
from modules.apprentissage.inference.entete_cube import verifier_meme_nb_bandes
from modules.apprentissage.evaluation import mlflow_run
from modules.apprentissage.evaluation.evaluer_mlflow import (
    creer_progression,
    ecrire_journal,
    ecrire_statut,
)
from modules.apprentissage.evaluation.metriques import calculer_metriques
from modules.apprentissage.evaluation.scores import charger_modele_mlflow, verifier_dataset
from modules.apprentissage.patching.data_utils import (
    chercher_fichier,
    extract_patches_HSI,
    get_cube,
    lire_format_personnalise,
    lister_cubes,
    nom_split,
    resoudre,
)


# ---------------------------------------------------------------------------
# Réglages
# ---------------------------------------------------------------------------

# Nombre de patches envoyés ensemble au modèle
TAILLE_LOT = 32

# Valeur des pixels anormaux dans le masque annoté
VALEUR_ANORMAL = 255


# ---------------------------------------------------------------------------
# Format des patches
# ---------------------------------------------------------------------------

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
# Lecture du cube
# ---------------------------------------------------------------------------

def chemins_du_cube(dataset, split, nom_cube):
    """
    Cherche les fichiers du cube : l'en-tête (.bil.hdr), la photo RGB et le masque.

    C'est la même recherche que chemins_cube (data_utils.py), mais le masque est
    facultatif : sans lui, on affiche seulement les prédictions.
    Lève FileNotFoundError si l'en-tête ou la photo RGB manque.
    Renvoie un dictionnaire (le masque vaut None s'il n'existe pas).
    """
    hdr = chercher_fichier(resoudre(dataset, f"{split}/HSI"), f"{nom_cube}.bil.hdr")
    rgb = chercher_fichier(resoudre(dataset, f"{split}/RGB"), f"{nom_cube}.png")

    masque = None
    for sous_chemin in ("Annotation/PNG", "Annotation"):
        masque = chercher_fichier(resoudre(dataset, f"{split}/{sous_chemin}"), f"{nom_cube}.png")
        if masque is not None:
            break

    if hdr is None:
        raise FileNotFoundError(f"En-tête .bil.hdr introuvable pour le cube {nom_cube}")
    if rgb is None:
        raise FileNotFoundError(f"Photo RGB introuvable pour le cube {nom_cube}")
    return {"hdr": hdr, "rgb": rgb, "masque": masque}


def verifier_bandes(dataset, split, nom_cube, dataset_modele):
    """
    Vérifie que le cube a autant de bandes que les cubes du dataset du modèle.

    Sans cette vérification, un cube d'un autre dataset pourrait faire échouer
    le modèle avec une erreur peu claire. Rien à vérifier si le cube vient du
    dataset du modèle. Lève ValueError si le nombre de bandes diffère.
    """
    if Path(dataset) == Path(dataset_modele):
        return

    # Cube de référence : le premier cube du dataset du modèle
    for split_reference in ("train", "val", "test"):
        cubes = lister_cubes(str(dataset_modele), split_reference)
        if cubes:
            reference = chemins_du_cube(str(dataset_modele), split_reference, cubes[0])
            cube = chemins_du_cube(str(dataset), split, nom_cube)
            verifier_meme_nb_bandes(cube["hdr"], reference["hdr"])
            return


def charger_donnees(dataset, split, nom_cube):
    """
    Lit le cube, la photo RGB et le masque annoté (None s'il n'existe pas).

    Renvoie le cube (tensor hauteur, largeur, bandes), le masque (tensor
    hauteur, largeur, ou None) et la photo (tableau numpy hauteur, largeur, 3).
    """
    # Seuls les cubes listés dans le dataset sont acceptés (pas de chemin libre)
    cubes = lister_cubes(str(dataset), split)
    if nom_cube not in cubes:
        raise FileNotFoundError(f"Cube introuvable : {nom_cube}")

    chemins = chemins_du_cube(str(dataset), split, nom_cube)

    # Cube de forme (hauteur, largeur, bandes)
    cube, _ = get_cube(chemins["hdr"])
    cube = torch.tensor(cube, dtype=torch.float32)
    taille = tuple(cube.shape[:2])

    # Photo RGB : de (3, H, W) à (H, W, 3), pour l'affichage
    rgb = read_image(chemins["rgb"])[:3].permute(1, 2, 0).contiguous().numpy()
    if tuple(rgb.shape[:2]) != taille:
        raise ValueError(f"La photo RGB {rgb.shape[:2]} n'a pas la taille du cube {taille}.")

    masque = None
    if chemins["masque"] is not None:
        masque = read_image(chemins["masque"])[0]
        if tuple(masque.shape) != taille:
            raise ValueError(f"Le masque {tuple(masque.shape)} n'a pas la taille du cube {taille}.")

    return cube, masque, rgb


def decouper(cube, masque, parametres):
    """
    Découpe le cube en patches, comme pendant le patching du dataset.

    Renvoie les patches (tableau numpy N, bandes, n_lines, colonnes) et le label
    de chaque patch (0 = normal, 1 = anormal), ou None sans masque.
    """
    options = {
        "n_lines": parametres["n_lines"],
        "patch_size": parametres["patch_size"],
        "stride_lines": parametres["stride_lines"],
        "stride_cols": parametres["stride_cols"],
        "full_width": False,
    }
    if masque is None:
        return extract_patches_HSI(cube, **options).numpy(), None

    patches, labels = extract_patches_HSI(cube, mask=masque, **options)
    return patches.numpy(), np.array(labels)


# ---------------------------------------------------------------------------
# Calcul des scores
# ---------------------------------------------------------------------------

def preparer_patch(patch):
    """
    Prépare un patch pour le modèle, exactement comme pendant l'entraînement.

    Ces lignes reprennent HSIDataset.__getitem__ (dataloader_patches.py) : si
    l'une change, l'autre doit changer aussi. Le script scripts/valider_cube.py
    permet de vérifier que les scores sont toujours les mêmes que ceux du test.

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


def calculer_scores(modele, patches, progression=None):
    """
    Calcule le score d'anomalie de tous les patches, par lots.

    progression : fonction facultative appelée après chaque lot avec
                  (nombre de patches traités, nombre total de patches)
    """
    scores = []
    total = len(patches)
    for debut in range(0, total, TAILLE_LOT):
        lot = patches[debut:debut + TAILLE_LOT]
        images = torch.stack([preparer_patch(patch) for patch in lot])

        # Pas de calcul de gradient en inférence
        with torch.no_grad():
            sortie = modele(images)

        scores.extend(sortie.pred_score.flatten().cpu().tolist())
        if progression is not None:
            progression(len(scores), total)
    return np.array(scores)


# ---------------------------------------------------------------------------
# Carte des zones anormales
# ---------------------------------------------------------------------------

def positions_des_patches(hauteur, largeur, parametres):
    """
    Renvoie la position (ligne, colonne) du coin supérieur gauche de chaque patch.

    L'ordre est celui de extract_patches_HSI : de gauche à droite, puis de haut
    en bas.
    """
    positions = []
    for y in range(0, hauteur - parametres["n_lines"] + 1, parametres["stride_lines"]):
        for x in range(0, largeur - parametres["patch_size"] + 1, parametres["stride_cols"]):
            positions.append((y, x))
    return positions


def construire_cartes(positions, decisions, hauteur, largeur, parametres):
    """
    Replace la décision de chaque patch à sa position dans l'image.

    Renvoie deux tableaux de booléens (hauteur, largeur) :
      predit : le pixel est dans un patch déclaré anormal
      couvert : le pixel est dans un patch (sinon il n'a pas été analysé)
    """
    predit = np.zeros((hauteur, largeur), dtype=bool)
    couvert = np.zeros((hauteur, largeur), dtype=bool)

    for (y, x), decision in zip(positions, decisions):
        zone = (slice(y, y + parametres["n_lines"]), slice(x, x + parametres["patch_size"]))
        couvert[zone] = True
        if decision:
            predit[zone] = True
    return predit, couvert


def enregistrer_image(image, chemin):
    """Enregistre une image numpy (hauteur, largeur, 3) en PNG."""
    tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    write_png(tensor, str(chemin))


def enregistrer_scores(chemin, positions, scores, decisions, labels):
    """Écrit scores.csv : une ligne par patch (position, score, décision, label)."""
    tableau = pd.DataFrame({
        "patch": range(len(scores)),
        "ligne": [y for y, _ in positions],
        "colonne": [x for _, x in positions],
        "score": scores,
        "anormal_predit": decisions.astype(int),
    })
    if labels is not None:
        tableau["label"] = labels
    tableau.to_csv(chemin, index=False)


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def executer(dossier: Path) -> dict:
    """
    Lit config.json, fait l'inférence sur le cube et tient status.json à jour.

    Renvoie le résultat. En cas d'erreur, écrit l'état "error" dans status.json
    puis relance l'erreur (le script s'arrête avec un code différent de 0).
    """
    fichier_statut = dossier / "status.json"
    config = json.loads((dossier / "config.json").read_text())

    run_id = config["run_id"]
    split = config["split"]
    nom_cube = config["nom_cube"]
    infos = {"run_id": run_id, "split": split, "nom_cube": nom_cube}

    try:
        debut = time.monotonic()
        ecrire_statut(fichier_statut, state="starting", **infos)

        # Informations du modèle, lues dans MLflow
        ecrire_journal(f"[INFO] Lecture du run {run_id}")
        parametres_run = mlflow_run.lire_run(run_id).data.params
        for nom in ("dataset", "format_patches"):
            if nom not in parametres_run:
                raise ValueError(f"Le run {run_id} n'a pas le paramètre MLflow « {nom} ».")

        stocke = mlflow_run.lire_seuil_stocke(run_id)
        if stocke is None:
            raise ValueError("Le seuil de ce modèle n'est pas encore calculé : lancez d'abord le seuil.")
        seuil = stocke["seuil"]

        # Le dataset du cube (celui du modèle si la demande n'en donne pas)
        dataset_modele = verifier_dataset(parametres_run["dataset"])
        dataset = verifier_dataset(config.get("dataset") or parametres_run["dataset"])
        parametres = lire_format(parametres_run["format_patches"])
        verifier_bandes(dataset, split, nom_cube, dataset_modele)

        # Cube et découpage
        ecrire_journal(f"[INFO] Lecture du cube {nom_cube} (split {nom_split(split)})")
        cube, masque, rgb = charger_donnees(dataset, nom_split(split), nom_cube)
        hauteur, largeur = rgb.shape[:2]

        ecrire_journal(f"[INFO] Découpage en patches ({parametres_run['format_patches']})")
        patches, labels = decouper(cube, masque, parametres)
        del cube  # libère la mémoire : les patches contiennent déjà tout le cube

        positions = positions_des_patches(hauteur, largeur, parametres)
        if len(positions) != len(patches):
            raise ValueError(f"{len(patches)} patches pour {len(positions)} positions.")

        # Scores
        ecrire_journal(f"[INFO] Chargement du modèle du run {run_id}")
        modele = charger_modele_mlflow(run_id)

        ecrire_journal(f"[INFO] Calcul des scores de {len(patches)} patches")
        progression = creer_progression(fichier_statut, infos)
        scores = calculer_scores(modele, patches, progression)

        # Décision : un patch est anormal si son score atteint le seuil
        decisions = scores >= seuil
        ecrire_journal(f"[INFO] {int(decisions.sum())} patches anormaux sur {len(scores)} (seuil {seuil:.4f})")

        # Carte et image
        predit, couvert = construire_cartes(positions, decisions, hauteur, largeur, parametres)
        verite = None if masque is None else (masque.numpy() == VALEUR_ANORMAL)
        image = fabriquer_image(rgb, predit, couvert, verite)

        enregistrer_image(image, dossier / "carte.png")
        enregistrer_scores(dossier / "scores.csv", positions, scores, decisions, labels)

        # Métriques des patches, seulement avec un masque contenant les deux classes
        metriques = None
        if labels is not None:
            try:
                metriques = calculer_metriques(scores, labels, seuil)
            except ValueError as erreur:
                ecrire_journal(f"[WARN] Métriques non calculées : {erreur}")

        resultat = {
            "nb_patches": len(scores),
            "nb_anormaux_predits": int(decisions.sum()),
            "seuil": seuil,
            "hauteur": hauteur,
            "largeur": largeur,
            "pixels_non_couverts": int((~couvert).sum()),
            "avec_masque": masque is not None,
            "metriques": metriques,
            "duree_secondes": round(time.monotonic() - debut, 1),
        }
        ecrire_statut(fichier_statut, state="done", resultat=resultat, **infos)
        ecrire_journal("[INFO] Inférence terminée avec succès !")
        return resultat

    except Exception as erreur:
        ecrire_journal(f"[ERREUR] {type(erreur).__name__} : {erreur}")
        ecrire_statut(fichier_statut, state="error", message=str(erreur), **infos)
        raise


def lire_arguments():
    """Lit les arguments de la ligne de commande."""
    lecteur = argparse.ArgumentParser(description="Inférence du modèle sur un cube entier")
    lecteur.add_argument("--dossier", type=str, required=True,
                         help="Dossier du calcul (contient config.json)")
    return lecteur.parse_args()


def main():
    arguments = lire_arguments()
    executer(Path(arguments.dossier))


# Le code ci-dessous ne s'exécute que si on lance directement ce fichier
if __name__ == "__main__":
    main()
