"""
tests/patching/test_data_utils.py : tests du patching des cubes HSI.

Ils vérifient que le script modules/apprentissage/patching/data_utils.py
découpe bien les cubes : bon nombre de patches, bonne taille, bons labels,
bons fichiers CSV, et un message d'erreur clair quand le cube est trop petit.

Ces tests ont besoin de torch. Sans torch (job "tests" de la CI), ils sont
ignorés ; ils s'exécutent dans le job "tests-modele".

Les données sont un mini dataset fabriqué dans un dossier temporaire :
un seul cube de 8 lignes, 10 colonnes et 3 bandes. Aucun vrai dataset n'est lu.
"""

import json

import numpy as np
import pandas as pd
import pytest

# Si torch ou torchvision manquent, tout le fichier est ignoré
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

from modules.apprentissage.patching import data_utils  # noqa: E402

# Dimensions du mini cube
LIGNES = 8
COLONNES = 10
BANDES = 3

# Format de patches utilisé dans les tests : fenêtre de 4 lignes sur 5 colonnes,
# avec des pas égaux à la fenêtre (les patches ne se chevauchent pas).
# Sur un cube de 8 x 10, cela donne 2 patches en hauteur x 2 en largeur = 4.
FORMAT = "w4_h5_sl4_sc5"
NB_PATCHES = 4


# ---------------------------------------------------------------------------
# Fabrication du mini dataset
# ---------------------------------------------------------------------------


def ecrire_cube(dossier_hsi, nom_cube):
    """Écrit un cube .bil et son en-tête .bil.hdr dans le dossier HSI."""
    dossier_hsi.mkdir(parents=True, exist_ok=True)

    # Des valeurs quelconques, au format BIL : (lignes, bandes, colonnes)
    donnees = np.random.default_rng(0).random((LIGNES, BANDES, COLONNES)).astype("float32")
    donnees.tofile(dossier_hsi / f"{nom_cube}.bil")

    # L'en-tête décrit le fichier : data type 4 = nombres décimaux sur 32 bits
    longueurs_donde = ", ".join(str(400 + 10 * i) for i in range(BANDES))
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
        f"wavelength = {{{longueurs_donde}}}\n"
    )
    (dossier_hsi / f"{nom_cube}.bil.hdr").write_text(entete)


def ecrire_images(dossier_split, nom_cube):
    """
    Écrit la photo RGB et le masque d'annotation du cube.

    Le masque vaut 0 partout, sauf un seul pixel à 255 dans le coin en haut
    à gauche : c'est la seule anomalie du cube.
    """
    (dossier_split / "RGB").mkdir(parents=True, exist_ok=True)
    (dossier_split / "Annotation" / "PNG").mkdir(parents=True, exist_ok=True)

    photo = np.full((LIGNES, COLONNES, 3), 120, dtype="uint8")
    Image.fromarray(photo).save(dossier_split / "RGB" / f"{nom_cube}.png")

    masque = np.zeros((LIGNES, COLONNES), dtype="uint8")
    masque[0, 0] = 255
    Image.fromarray(masque).save(dossier_split / "Annotation" / "PNG" / f"{nom_cube}.png")


@pytest.fixture
def dataset(tmp_path):
    """Mini dataset avec un seul cube dans le split Train. Renvoie son chemin."""
    racine = tmp_path / "MiniDataset"
    dossier_train = racine / "Train"
    ecrire_cube(dossier_train / "HSI", "cube1")
    ecrire_images(dossier_train, "cube1")
    return racine


# ---------------------------------------------------------------------------
# Test 1 : nombre, taille et labels des patches
# ---------------------------------------------------------------------------


def test_patches_bon_nombre_bonne_taille_et_bons_labels():
    """Sur une petite image, on obtient le bon nombre de patches, à la bonne taille."""
    cube = torch.rand(LIGNES, COLONNES, BANDES)          # (H, W, C)
    photo = torch.randint(0, 255, (3, LIGNES, COLONNES), dtype=torch.uint8)  # (3, H, W)
    masque = torch.zeros(LIGNES, COLONNES)
    masque[0, 0] = 255                                   # anomalie dans le patch en haut à gauche

    options = {"n_lines": 4, "patch_size": 5, "stride_lines": 4, "stride_cols": 5}

    patches_hsi, labels_hsi = data_utils.extract_patches_HSI(cube, mask=masque, **options)
    patches_rgb, labels_rgb = data_utils.extract_patches_RGB(photo, mask=masque, **options)

    # Nombre et taille : (nombre de patches, bandes, lignes, colonnes)
    assert tuple(patches_hsi.shape) == (NB_PATCHES, BANDES, 4, 5)
    assert tuple(patches_rgb.shape) == (NB_PATCHES, 3, 4, 5)

    # Labels : seul le premier patch (en haut à gauche) contient l'anomalie
    assert labels_hsi == [1, 0, 0, 0]
    assert labels_rgb == labels_hsi


# ---------------------------------------------------------------------------
# Test 2 : fichiers et CSV produits
# ---------------------------------------------------------------------------


def test_patching_du_dataset_produit_les_fichiers_et_les_csv(dataset, tmp_path):
    """Le patching complet écrit les patches, les CSV du dataloader et le suivi."""
    formats = data_utils.choisir_formats({}, [FORMAT], largeur_complete=False)
    fichier_suivi = tmp_path / "suivi.json"

    data_utils.patcher_dataset(str(dataset), ["train"], formats, str(fichier_suivi))

    racine = dataset / data_utils.NOM_DOSSIER_PATCHING

    # Le split est reconnu comme patché (le CSV à 100 % existe)
    assert data_utils.deja_patche(str(racine), "train", FORMAT)

    # Pour HSI et RGB : un fichier de patches par label (normal et anormal)
    for modalite in ("HSI", "RGB"):
        dossier = racine / modalite / "patches" / "train" / FORMAT
        assert (dossier / "normal" / "cube1_patches.dat").exists()
        assert (dossier / "anormal" / "cube1_patches.dat").exists()

    # Le CSV à 100 % a une ligne par patch : 3 normaux et 1 anormal
    dossier_csv = racine / "HSI" / "csv_for_dataloader" / "train" / FORMAT
    complet = pd.read_csv(dossier_csv / f"100%_train_{FORMAT}.csv")
    assert len(complet) == NB_PATCHES
    assert sorted(complet["label"].tolist()) == [0, 0, 0, 1]

    # Les chemins du CSV sont relatifs au dossier de patching
    assert not complet["path_dat"].iloc[0].startswith("/")

    # Un CSV par fraction de données (10, 20, 40, 80 et 100 %)
    for pourcentage in (10, 20, 40, 80, 100):
        assert (dossier_csv / f"{pourcentage}%_train_{FORMAT}.csv").exists()

    # Le fichier de suivi indique que le job est terminé
    suivi = json.loads(fichier_suivi.read_text())
    assert suivi["etat"] == "termine"
    assert suivi["cubes_faits"] == 1


# ---------------------------------------------------------------------------
# Test 3 : cube plus petit que la fenêtre
# ---------------------------------------------------------------------------


def test_cube_plus_petit_que_le_patch_donne_une_erreur_claire(dataset, tmp_path):
    """Si la fenêtre est plus grande que le cube, aucun patch n'est produit et l'erreur est notée."""
    # 20 lignes de fenêtre pour un cube de 8 lignes : impossible
    formats = data_utils.choisir_formats({}, ["w20_h5_sl20_sc5"], largeur_complete=False)
    fichier_suivi = tmp_path / "suivi.json"

    with pytest.raises(FileNotFoundError, match="Aucun patch produit"):
        data_utils.patcher_dataset(str(dataset), ["train"], formats, str(fichier_suivi))

    # L'erreur est inscrite dans le fichier de suivi lu par l'application
    suivi = json.loads(fichier_suivi.read_text())
    assert suivi["etat"] == "erreur"
    assert "Aucun patch produit" in suivi["message"]

    # Le split n'est pas considéré comme patché
    racine = dataset / data_utils.NOM_DOSSIER_PATCHING
    assert not data_utils.deja_patche(str(racine), "train", "w20_h5_sl20_sc5")