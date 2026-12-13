"""
tests/inference_api/test_carte_cube.py : tests du dessin de la carte d'un cube
(carte_cube.py) et de la lecture du nombre de bandes (entete_cube.py).

Ces deux fichiers n'utilisent ni torch ni MLflow : on les teste avec de petits
tableaux numpy.
"""

import numpy as np
import pytest

from modules.apprentissage.inference import carte_cube as carte
from modules.apprentissage.inference.entete_cube import lire_nb_bandes, verifier_meme_nb_bandes


def photo(hauteur=40, largeur=40):
    """Une photo RGB uniforme (marron)."""
    return np.full((hauteur, largeur, 3), (100, 80, 60), dtype=np.uint8)


def zone(hauteur, largeur, lignes, colonnes):
    """Un tableau de booléens vrai sur les lignes et colonnes données (tranches)."""
    resultat = np.zeros((hauteur, largeur), dtype=bool)
    resultat[lignes, colonnes] = True
    return resultat


# ---------------------------------------------------------------------------
# Érosion et dilatation
# ---------------------------------------------------------------------------

def test_eroder_retire_une_bordure():
    carre = zone(10, 10, slice(2, 8), slice(2, 8))
    assert carre.sum() == 36
    assert carte.eroder(carre, 1).sum() == 16
    assert carte.eroder(carre, 2).sum() == 4


def test_eroder_ne_trace_rien_le_long_du_bord_de_l_image():
    tout = np.ones((10, 10), dtype=bool)
    assert carte.eroder(tout, 3).all()


def test_dilater_ajoute_une_bordure():
    point = zone(10, 10, slice(5, 6), slice(5, 6))
    assert carte.dilater(point, 1).sum() == 5       # croix de 5 pixels
    assert carte.dilater(point, 0).sum() == 1


# ---------------------------------------------------------------------------
# Image finale
# ---------------------------------------------------------------------------

def test_sans_zone_l_image_ne_change_pas():
    rgb = photo()
    tout = np.ones((40, 40), dtype=bool)
    image = carte.fabriquer_image(rgb, np.zeros((40, 40), dtype=bool), tout, None)
    assert (image == rgb).all()


def test_la_photo_d_origine_n_est_pas_modifiee():
    rgb = photo()
    copie = rgb.copy()
    predit = zone(40, 40, slice(0, 20), slice(0, 20))
    carte.fabriquer_image(rgb, predit, np.ones((40, 40), dtype=bool), predit)
    assert (rgb == copie).all()


def test_une_zone_predite_est_remplie_en_bleu_ciel():
    rgb = photo()
    predit = zone(40, 40, slice(10, 20), slice(10, 20))
    image = carte.fabriquer_image(rgb, predit, np.ones((40, 40), dtype=bool), None)

    attendu = carte.OPACITE_PREDIT * np.array(carte.COULEUR_PREDIT) + (1 - carte.OPACITE_PREDIT) * np.array((100, 80, 60))
    assert (image[15, 15] == attendu.astype(np.uint8)).all()
    # Hors de la zone : rien
    assert (image[30, 30] == (100, 80, 60)).all()


def test_les_zones_non_analysees_sont_hachurees_pas_pleines():
    rgb = photo()
    couvert = np.ones((40, 40), dtype=bool)
    couvert[:, 30:] = False                        # bord droit non analysé
    image = carte.fabriquer_image(rgb, np.zeros((40, 40), dtype=bool), couvert, None)

    bande = image[:, 30:]
    modifies = (bande != (100, 80, 60)).any(axis=2)
    # Une partie seulement des pixels est grisée : ce sont des bandes
    assert 0.3 < modifies.mean() < 0.7
    # La zone analysée reste intacte
    assert (image[:, :30] == (100, 80, 60)).all()


def test_le_masque_est_dessine_en_contour_sans_remplissage():
    rgb = photo(60, 60)
    couvert = np.ones((60, 60), dtype=bool)
    verite = zone(60, 60, slice(10, 40), slice(10, 40))
    image = carte.fabriquer_image(rgb, np.zeros((60, 60), dtype=bool), couvert, verite)

    # Le bord intérieur est jaune, le centre est resté la photo
    assert (image[10, 20] == carte.COULEUR_CONTOUR).all()
    assert (image[25, 25] == (100, 80, 60)).all()
    # Un liseré noir entoure le contour, à l'extérieur
    assert (image[9, 20] == carte.COULEUR_LISERE).all()
    # Loin du masque : rien
    assert (image[55, 55] == (100, 80, 60)).all()


def test_anomalie_detectee_manquee_et_fausse_alarme_se_distinguent():
    """Les trois cas ont chacun un aspect différent, sans dépendre de la couleur seule."""
    rgb = photo(60, 120)
    couvert = np.ones((60, 120), dtype=bool)
    # Trois objets du masque côte à côte
    verite = np.zeros((60, 120), dtype=bool)
    verite[10:50, 5:35] = True       # détecté
    verite[10:50, 45:75] = True      # manqué
    predit = np.zeros((60, 120), dtype=bool)
    predit[10:50, 5:35] = True       # détecté : bleu dans le contour
    predit[10:50, 85:115] = True     # fausse alarme : bleu sans contour

    image = carte.fabriquer_image(rgb, predit, couvert, verite)

    centre_detecte, centre_manque, centre_fausse = image[30, 20], image[30, 60], image[30, 100]
    bord_detecte, bord_manque = image[10, 20], image[10, 60]

    bleu = np.array(carte.COULEUR_PREDIT) * carte.OPACITE_PREDIT + np.array((100, 80, 60)) * (1 - carte.OPACITE_PREDIT)
    # Détecté : centre bleu ET bord jaune
    assert (centre_detecte == bleu.astype(np.uint8)).all()
    assert (bord_detecte == carte.COULEUR_CONTOUR).all()
    # Manqué : centre non coloré, bord jaune
    assert (centre_manque == (100, 80, 60)).all()
    assert (bord_manque == carte.COULEUR_CONTOUR).all()
    # Fausse alarme : bleu, sans bord jaune
    assert (centre_fausse == bleu.astype(np.uint8)).all()
    assert not (image[10, 100] == carte.COULEUR_CONTOUR).all()


def test_la_forme_de_l_image_est_conservee():
    rgb = photo(30, 50)
    zone_vide = np.zeros((30, 50), dtype=bool)
    image = carte.fabriquer_image(rgb, zone_vide, np.ones((30, 50), dtype=bool), zone_vide)
    assert image.shape == (30, 50, 3) and image.dtype == np.uint8


def test_les_couleurs_sont_distinguables_en_niveaux_de_gris():
    """Le jaune du contour, le bleu du remplissage et le noir du liseré ont des luminosités éloignées."""
    def luminosite(couleur):
        rouge, vert, bleu = couleur
        return 0.2126 * rouge + 0.7152 * vert + 0.0722 * bleu

    assert abs(luminosite(carte.COULEUR_CONTOUR) - luminosite(carte.COULEUR_PREDIT)) > 40
    assert luminosite(carte.COULEUR_CONTOUR) - luminosite(carte.COULEUR_LISERE) > 150


# ---------------------------------------------------------------------------
# Nombre de bandes
# ---------------------------------------------------------------------------

def entete(dossier, nom, texte):
    chemin = dossier / nom
    chemin.write_text(texte, encoding="utf-8")
    return str(chemin)


def test_lire_le_nombre_de_bandes(tmp_path):
    chemin = entete(tmp_path, "a.bil.hdr", "ENVI\nsamples = 900\nlines   = 1000\nBands = 300\ninterleave = bil\n")
    assert lire_nb_bandes(chemin) == 300


def test_entete_sans_bandes(tmp_path):
    chemin = entete(tmp_path, "a.bil.hdr", "ENVI\nsamples = 900\n")
    with pytest.raises(ValueError):
        lire_nb_bandes(chemin)


def test_meme_nombre_de_bandes_est_accepte(tmp_path):
    a = entete(tmp_path, "a.hdr", "bands = 300\n")
    b = entete(tmp_path, "b.hdr", "bands = 300\n")
    verifier_meme_nb_bandes(a, b)


def test_nombre_de_bandes_different_est_refuse_avec_un_message_clair(tmp_path):
    a = entete(tmp_path, "a.hdr", "bands = 200\n")
    b = entete(tmp_path, "b.hdr", "bands = 300\n")
    with pytest.raises(ValueError, match="200 bandes.*300 bandes"):
        verifier_meme_nb_bandes(a, b)
