"""
scripts/creer_mini_dataset.py

Fabrique un mini dataset de cubes hyperspectraux ARTIFICIELS, pour la chaîne
de livraison continue du modèle (voir docs/cd_modele.md).

Aucune vraie donnée n'est utilisée : la chaîne tourne sur une machine GitHub,
qui n'a pas accès aux datasets du serveur.

Le dataset a la même arborescence qu'un vrai :

    MiniDataset/
      Train/  Val/  Test/
        HSI/             un cube .bil et son en-tête .bil.hdr
        RGB/             une photo .png
        Annotation/PNG/  un masque .png (255 = anomalie)

Un pixel "normal" a un spectre régulier (une bosse douce). Un pixel "anormal"
a un spectre en dents de scie, très différent.

Utilisation (depuis la racine du projet) :
    python scripts/creer_mini_dataset.py --dossier un_dossier/MiniDataset
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

# Dimensions des cubes artificiels
LIGNES = 40
COLONNES = 64
BANDES = 32

# Nombre de cubes par split
NB_CUBES = {"Train": 3, "Val": 1, "Test": 1}

# Les cubes Val et Test ont une zone anormale : les 20 premières lignes,
# sur la moitié gauche. Les cubes Train sont entièrement normaux.
LIGNES_ANORMALES = 20
COLONNES_ANORMALES = 32


def creer_cube(generateur, avec_anomalie: bool):
    """
    Renvoie un cube (lignes, bandes, colonnes) et son masque (lignes, colonnes).

    generateur    : générateur de nombres aléatoires de numpy
    avec_anomalie : True pour ajouter une zone anormale
    """
    # Spectre normal : une bosse douce le long des bandes
    spectre_normal = 0.2 + 0.6 * np.sin(np.linspace(0, np.pi, BANDES))

    # Le même spectre pour tous les pixels, avec un peu de bruit
    cube = np.tile(spectre_normal[None, :, None], (LIGNES, 1, COLONNES))
    cube = cube + generateur.normal(0, 0.02, cube.shape)

    masque = np.zeros((LIGNES, COLONNES), dtype="uint8")

    if avec_anomalie:
        # Spectre anormal : des dents de scie (haut, bas, haut, bas...)
        spectre_anormal = np.tile([0.1, 0.9], BANDES // 2)
        zone = (LIGNES_ANORMALES, BANDES, COLONNES_ANORMALES)
        bruit = generateur.normal(0, 0.02, zone)
        cube[:LIGNES_ANORMALES, :, :COLONNES_ANORMALES] = spectre_anormal[None, :, None] + bruit
        masque[:LIGNES_ANORMALES, :COLONNES_ANORMALES] = 255

    return cube.astype("float32"), masque


def ecrire_cube(dossier_split: Path, nom_cube: str, cube, masque):
    """Écrit les fichiers d'un cube : .bil, .bil.hdr, photo RGB et masque."""
    dossier_hsi = dossier_split / "HSI"
    dossier_rgb = dossier_split / "RGB"
    dossier_masque = dossier_split / "Annotation" / "PNG"
    for dossier in (dossier_hsi, dossier_rgb, dossier_masque):
        dossier.mkdir(parents=True, exist_ok=True)

    # Le cube : les nombres sont écrits tels quels, dans l'ordre BIL
    cube.tofile(dossier_hsi / f"{nom_cube}.bil")

    # L'en-tête décrit le fichier (data type 4 = nombres décimaux sur 32 bits)
    longueurs_onde = ", ".join(str(400 + 10 * i) for i in range(BANDES))
    entete = (
        "ENVI\n"
        f"samples = {COLONNES}\n"
        f"lines = {LIGNES}\n"
        f"bands = {BANDES}\n"
        "header offset = 0\n"
        "file type = ENVI Standard\n"
        "data type = 4\n"
        "interleave = bil\n"
        "byte order = 0\n"
        f"wavelength = {{{longueurs_onde}}}\n"
    )
    (dossier_hsi / f"{nom_cube}.bil.hdr").write_text(entete)

    # La photo RGB : une image grise (elle ne sert pas à l'entraînement)
    photo = np.full((LIGNES, COLONNES, 3), 120, dtype="uint8")
    Image.fromarray(photo).save(dossier_rgb / f"{nom_cube}.png")

    Image.fromarray(masque).save(dossier_masque / f"{nom_cube}.png")


def creer_mini_dataset(chemin_dataset):
    """Crée le mini dataset complet dans le dossier donné."""
    # Graine fixe : les mêmes données sont fabriquées à chaque exécution
    generateur = np.random.default_rng(0)

    for split, nombre in NB_CUBES.items():
        avec_anomalie = split != "Train"
        for numero in range(1, nombre + 1):
            cube, masque = creer_cube(generateur, avec_anomalie)
            ecrire_cube(Path(chemin_dataset) / split, f"cube{numero}", cube, masque)


def main():
    """Point d'entrée en ligne de commande."""
    parseur = argparse.ArgumentParser(description="Crée un mini dataset artificiel")
    parseur.add_argument("--dossier", required=True, help="Dossier du dataset à créer")
    arguments = parseur.parse_args()

    creer_mini_dataset(arguments.dossier)
    print(f"Mini dataset créé dans {arguments.dossier}")


if __name__ == "__main__":
    main()
