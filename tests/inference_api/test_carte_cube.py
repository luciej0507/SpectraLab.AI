"""
tests/inference_api/test_carte_cube.py : deux tests ciblés sur la carte d'un cube :
la photo d'origine n'est jamais modifiée (carte_cube.py) et un cube avec un nombre
de bandes différent de celui du modèle est refusé (entete_cube.py).

Ces deux fichiers n'utilisent ni torch ni MLflow : on les teste avec de petits
tableaux numpy.
"""

import numpy as np
import pytest

from modules.apprentissage.inference import carte_cube as carte
from modules.apprentissage.inference.entete_cube import verifier_meme_nb_bandes


def photo(hauteur=40, largeur=40):
    """Une photo RGB uniforme (marron)."""
    return np.full((hauteur, largeur, 3), (100, 80, 60), dtype=np.uint8)


def zone(hauteur, largeur, lignes, colonnes):
    """Un tableau de booléens vrai sur les lignes et colonnes données (tranches)."""
    resultat = np.zeros((hauteur, largeur), dtype=bool)
    resultat[lignes, colonnes] = True
    return resultat


# ---------------------------------------------------------------------------
# Image finale
# ---------------------------------------------------------------------------


def test_la_photo_d_origine_n_est_pas_modifiee():
    rgb = photo()
    copie = rgb.copy()
    predit = zone(40, 40, slice(0, 20), slice(0, 20))
    carte.fabriquer_image(rgb, predit, np.ones((40, 40), dtype=bool), predit)
    assert (rgb == copie).all()


# ---------------------------------------------------------------------------
# Nombre de bandes
# ---------------------------------------------------------------------------

def entete(dossier, nom, texte):
    chemin = dossier / nom
    chemin.write_text(texte, encoding="utf-8")
    return str(chemin)


def test_nombre_de_bandes_different_est_refuse_avec_un_message_clair(tmp_path):
    a = entete(tmp_path, "a.hdr", "bands = 200\n")
    b = entete(tmp_path, "b.hdr", "bands = 300\n")
    with pytest.raises(ValueError, match="200 bandes.*300 bandes"):
        verifier_meme_nb_bandes(a, b)
