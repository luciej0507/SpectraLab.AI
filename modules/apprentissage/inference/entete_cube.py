"""
modules/apprentissage/inference/entete_cube.py

Lecture du nombre de bandes d'un cube dans son en-tête (.bil.hdr), sans lire le
cube lui-même. Ce fichier n'utilise ni numpy ni torch.

Le nombre de bandes sert à refuser un cube incompatible avec le modèle :
un modèle entraîné sur des cubes de 300 bandes ne sait pas lire un cube de 200 bandes.
"""

import re

# Dans l'en-tête, la ligne ressemble à : bands = 300
MOTIF_BANDES = re.compile(r"^\s*bands\s*=\s*(\d+)\s*$", re.IGNORECASE | re.MULTILINE)


def lire_nb_bandes(chemin_hdr) -> int:
    """
    Renvoie le nombre de bandes d'un cube, lu dans son fichier .bil.hdr.

    Lève ValueError si l'en-tête ne contient pas cette information.
    """
    with open(chemin_hdr, encoding="utf-8", errors="replace") as fichier:
        texte = fichier.read()
    correspondance = MOTIF_BANDES.search(texte)
    if correspondance is None:
        raise ValueError(f"Nombre de bandes introuvable dans {chemin_hdr}")
    return int(correspondance.group(1))


def verifier_meme_nb_bandes(chemin_hdr_cube, chemin_hdr_reference):
    """
    Vérifie que le cube a autant de bandes que le cube de référence (un cube
    du dataset d'entraînement du modèle). Lève ValueError sinon, avec un message clair.
    """
    nb_cube = lire_nb_bandes(chemin_hdr_cube)
    nb_reference = lire_nb_bandes(chemin_hdr_reference)
    if nb_cube != nb_reference:
        raise ValueError(
            f"Ce cube a {nb_cube} bandes, mais le modèle a été entraîné sur des cubes "
            f"de {nb_reference} bandes : il ne peut pas l'analyser."
        )
