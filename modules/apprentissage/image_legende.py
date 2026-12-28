"""
modules/apprentissage/image_legende.py

Fabrique l'image à télécharger de la page Inférence : quelques lignes de titre,
la carte du cube, puis la légende en dessous.

Les formes dessinées devant chaque ligne de la légende sont les mêmes que sur
la page. Ce module n'importe jamais Streamlit.
"""

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Police fournie avec le projet : elle contient les lettres accentuées
# (sa licence est dans assets/LICENSE_DEJAVU.txt)
CHEMIN_POLICE = Path(__file__).resolve().parents[2] / "assets" / "DejaVuSans.ttf"

# Largeur minimale de l'image (en pixels), pour que le texte reste lisible
LARGEUR_MINIMALE = 900
MARGE = 20
TAILLE_TEXTE = 18
TAILLE_VIGNETTE = 22
HAUTEUR_LIGNE = 26

NOIR = (0, 0, 0)
BLANC = (255, 255, 255)
FOND_VIGNETTE = (107, 90, 74)
BLEU = (86, 180, 233)
JAUNE = (240, 228, 66)
GRIS = (128, 128, 128)


def dessiner_vignette(marque: str):
    """
    Renvoie la petite image carrée d'une marque de la légende : "les_deux",
    "contour", "remplissage", "hachures" ou "rien".
    """
    taille = TAILLE_VIGNETTE
    vignette = Image.new("RGB", (taille, taille), FOND_VIGNETTE)

    # Remplissage bleu à 60 % : on mélange le fond avec du bleu
    if marque in ("remplissage", "les_deux"):
        bleu_uni = Image.new("RGB", (taille, taille), BLEU)
        vignette = Image.blend(vignette, bleu_uni, 0.6)

    dessin = ImageDraw.Draw(vignette)

    # Hachures : des traits gris en diagonale
    if marque == "hachures":
        for x in range(-taille, taille, 8):
            dessin.line([(x, taille), (x + taille, 0)], fill=GRIS, width=3)

    # Contour jaune, entouré d'un trait noir pour rester visible sur fond blanc
    if marque in ("contour", "les_deux"):
        dessin.rectangle([0, 0, taille - 1, taille - 1], outline=NOIR, width=1)
        dessin.rectangle([1, 1, taille - 2, taille - 2], outline=JAUNE, width=3)

    return vignette


def couper_en_lignes(texte: str, police, largeur_max: int) -> list:
    """Coupe un texte en plusieurs lignes qui tiennent dans la largeur donnée."""
    lignes = []
    ligne = ""
    for mot in texte.split():
        essai = f"{ligne} {mot}".strip()
        if ligne and police.getlength(essai) > largeur_max:
            lignes.append(ligne)
            ligne = mot
        else:
            ligne = essai
    lignes.append(ligne)
    return lignes


def carte_avec_legende(carte_png: bytes, titres: list, legende: list) -> bytes:
    """
    Renvoie une image PNG : les titres, la carte, puis la légende.

    carte_png : l'image de la carte (contenu du fichier PNG)
    titres    : liste de textes écrits au-dessus de la carte
    legende   : liste de (marque, nom, explication), voir legende_carte
    """
    carte = Image.open(BytesIO(carte_png)).convert("RGB")
    police = ImageFont.truetype(str(CHEMIN_POLICE), TAILLE_TEXTE)
    largeur = max(carte.width + 2 * MARGE, LARGEUR_MINIMALE)

    # On prépare les textes avant de créer l'image, pour connaître sa hauteur
    largeur_titre = largeur - 2 * MARGE
    lignes_titre = []
    for titre in titres:
        lignes_titre += couper_en_lignes(titre, police, largeur_titre)

    x_texte = MARGE + TAILLE_VIGNETTE + 12
    entrees = []
    for marque, nom, explication in legende:
        lignes = couper_en_lignes(f"{nom} {explication}", police, largeur - x_texte - MARGE)
        entrees.append((marque, lignes))

    # Hauteur totale : marges, titres, carte, mot "Légende", puis les entrées
    hauteur = 4 * MARGE + carte.height + HAUTEUR_LIGNE * (len(lignes_titre) + 1)
    for _, lignes in entrees:
        hauteur += HAUTEUR_LIGNE * len(lignes) + 8

    image = Image.new("RGB", (largeur, hauteur), BLANC)
    dessin = ImageDraw.Draw(image)

    y = MARGE
    for ligne in lignes_titre:
        dessin.text((MARGE, y), ligne, font=police, fill=NOIR)
        y += HAUTEUR_LIGNE

    # La carte est centrée
    y += MARGE
    image.paste(carte, ((largeur - carte.width) // 2, y))
    y += carte.height + MARGE

    dessin.text((MARGE, y), "Légende", font=police, fill=NOIR)
    y += HAUTEUR_LIGNE
    for marque, lignes in entrees:
        image.paste(dessiner_vignette(marque), (MARGE, y))
        for ligne in lignes:
            dessin.text((x_texte, y), ligne, font=police, fill=NOIR)
            y += HAUTEUR_LIGNE
        y += 8

    sortie = BytesIO()
    image.save(sortie, format="PNG")
    return sortie.getvalue()