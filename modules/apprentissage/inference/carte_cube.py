"""
modules/apprentissage/inference/carte_cube.py

Dessin de la carte d'un cube : les zones analysées sont superposées à la photo RGB.

Ce fichier n'utilise que numpy (pas de torch) : il est donc facile à tester.

Pour que la carte se lise sans distinguer les couleurs, chaque information a
sa propre forme (couleurs de la palette Okabe-Ito, pensée pour le daltonisme) :
    zone déclarée anormale par le modèle : remplissage bleu ciel
    anomalie du masque annoté            : contour jaune (bordé de noir), sans remplissage
    zone non analysée                    : hachures grises

Lecture avec un masque :
    bleu dans un contour jaune : anomalie détectée par le modèle
    contour jaune sans bleu    : anomalie manquée par le modèle
    bleu sans contour          : fausse alerte
"""

import numpy as np

# Couleurs (rouge, vert, bleu)
COULEUR_PREDIT = (86, 180, 233)       # bleu ciel
COULEUR_CONTOUR = (240, 228, 66)      # jaune
COULEUR_LISERE = (0, 0, 0)            # noir, autour du contour jaune
COULEUR_NON_COUVERT = (128, 128, 128)  # gris

# Opacité du remplissage bleu et des hachures grises
OPACITE_PREDIT = 0.45
OPACITE_NON_COUVERT = 0.7

# Épaisseur (en pixels) du contour jaune, et largeur des bandes des hachures
EPAISSEUR_CONTOUR = 4
LARGEUR_HACHURE = 4


def colorier(image, zone, couleur, opacite):
    """Mélange une couleur avec l'image, sur les pixels de la zone (booléens)."""
    melange = opacite * np.array(couleur) + (1 - opacite) * image[zone]
    image[zone] = melange.astype(np.uint8)


def eroder(zone, fois):
    """
    Retire à la zone (booléens) une bordure de `fois` pixels.

    Les bords de l'image comptent comme de la zone : aucune ligne n'est
    tracée le long du bord de l'image.
    """
    for _ in range(fois):
        pad = np.pad(zone, 1, constant_values=True)
        zone = (
            zone & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        )
    return zone


def dilater(zone, fois):
    """Ajoute à la zone (booléens) une bordure de `fois` pixels."""
    for _ in range(fois):
        pad = np.pad(zone, 1, constant_values=False)
        zone = (
            zone | pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
        )
    return zone


def hachures(forme):
    """Renvoie les pixels d'un motif de bandes obliques (booléens), de la forme (hauteur, largeur)."""
    lignes, colonnes = np.indices(forme)
    return ((lignes + colonnes) // LARGEUR_HACHURE) % 2 == 0


def fabriquer_image(rgb, predit, couvert, verite):
    """
    Superpose les zones à la photo RGB et renvoie la nouvelle image (hauteur, largeur, 3).

    rgb     : photo RGB (tableau uint8 hauteur, largeur, 3), non modifiée
    predit  : pixels dans un patch déclaré anormal (booléens)
    couvert : pixels dans un patch analysé (booléens)
    verite  : pixels anormaux d'après le masque (booléens), ou None sans masque
    """
    image = rgb.copy()

    # Zones non analysées : bandes grises obliques
    colorier(image, ~couvert & hachures(couvert.shape), COULEUR_NON_COUVERT, OPACITE_NON_COUVERT)

    # Zones déclarées anormales : remplissage bleu ciel
    colorier(image, predit, COULEUR_PREDIT, OPACITE_PREDIT)

    # Masque annoté : contour jaune, avec un fin liseré noir à l'extérieur
    if verite is not None:
        contour = verite & ~eroder(verite, EPAISSEUR_CONTOUR)
        lisere = dilater(verite, 1) & ~verite
        image[lisere] = COULEUR_LISERE
        image[contour] = COULEUR_CONTOUR
    return image
