"""
tests/modele/test_entree_sortie_modele.py : entrée et sortie du modèle.

On ne lance pas d'entraînement. On vérifie les deux "bords" du modèle :

  - l'entrée : HSIDataset (dataloader_patches.py) transforme un patch du disque
    en une image au format attendu par le modèle ;
  - la sortie : le modèle FastFlow, construit comme dans fastflow_mlflow.py,
    renvoie un score fini par image, au format attendu par le calcul du seuil.

Ces tests ont besoin de torch et d'anomalib. Sans eux (job "tests" de la CI),
ils sont ignorés ; ils s'exécutent dans le job "tests-modele".
Les données sont de petits fichiers fabriqués dans un dossier temporaire.
"""

import numpy as np
import pandas as pd
import pytest

# Si une bibliothèque du modèle manque, tout le fichier est ignoré
torch = pytest.importorskip("torch")
pytest.importorskip("anomalib")

from anomalib.models import Fastflow  # noqa: E402

from modules.apprentissage.entrainement.dataloader_patches import (  # noqa: E402
    HSIDataset,
    normalize_cube_per_band,
)

# Un patch du mini jeu de données : (bandes, lignes, colonnes).
# Comme dans le vrai format w1, un patch fait une seule ligne.
BANDES = 32
LIGNES = 1
COLONNES = 32
NB_PATCHES = 5


@pytest.fixture
def csv_patches(tmp_path):
    """
    Écrit un fichier de patches (.dat et .npy) et le CSV qui les décrit,
    comme le fait le patching. Renvoie le chemin du CSV.

    Les valeurs sont comprises entre 10 et 15 : elles ne sont pas déjà
    entre 0 et 1, ce qui permet de vérifier la normalisation.
    """
    forme = (NB_PATCHES, BANDES, LIGNES, COLONNES)
    patches = (10 + 5 * np.random.default_rng(0).random(forme)).astype("float32")
    patches.tofile(tmp_path / "patches.dat")
    np.save(tmp_path / "forme.npy", forme)

    # HSIDataset ouvre les fichiers tels quels : les chemins du CSV sont complets
    lignes = [
        {
            "path_dat": str(tmp_path / "patches.dat"),
            "path_npy": str(tmp_path / "forme.npy"),
            "index": i,
            "label": 0,
        }
        for i in range(NB_PATCHES)
    ]
    chemin_csv = tmp_path / "train.csv"
    pd.DataFrame(lignes).to_csv(chemin_csv, index=False)
    return chemin_csv


# ---------------------------------------------------------------------------
# Entrée du modèle
# ---------------------------------------------------------------------------


def test_un_patch_devient_une_image_normalisee_a_3_canaux(csv_patches):
    """Chaque patch donne une image (3, bandes, colonnes) en float32, entre 0 et 1."""
    dataset = HSIDataset(csv_file=csv_patches)
    assert len(dataset) == NB_PATCHES

    element = dataset[0]

    # 3 canaux : le modèle attend une image couleur, le canal est répété 3 fois
    assert tuple(element.image.shape) == (3, BANDES, COLONNES)
    assert element.image.dtype == torch.float32

    # Les valeurs (10 à 15 sur le disque) sont ramenées entre 0 et 1
    assert element.image.min().item() == 0.0
    assert element.image.max().item() == 1.0

    # Le label du CSV est conservé
    assert element.gt_label.item() == 0


def test_normalisation_sans_division_par_zero():
    """Un patch dont toutes les valeurs sont égales donne des 0, pas des NaN."""
    constant = np.full((1, 4, 4), 7.0, dtype="float32")

    resultat = normalize_cube_per_band(constant)

    assert np.isfinite(resultat).all()
    assert (resultat == 0).all()


# ---------------------------------------------------------------------------
# Sortie du modèle
# ---------------------------------------------------------------------------


def test_le_modele_accepte_les_images_du_dataset_et_donne_un_score_par_image(csv_patches):
    """Les images préparées par HSIDataset entrent dans le modèle ; un score fini en sort."""
    # Le modèle est construit comme dans fastflow_mlflow.py, sans l'entraîner :
    # le format de sa sortie ne dépend pas de l'entraînement.
    # pre_trained=False : aucun poids à télécharger
    modele = Fastflow(
        backbone="resnet18",
        pre_trained=False,
        flow_steps=2,
        hidden_ratio=1.0,
        conv3x3_only=False,
        visualizer=False,
    )
    modele.eval()

    # Un lot de 5 images, préparées par la vraie chaîne d'entrée
    dataset = HSIDataset(csv_file=csv_patches)
    images = torch.stack([dataset[i].image for i in range(NB_PATCHES)])

    with torch.no_grad():
        sortie = modele(images)

    # Un score par image, sous la forme (5, 1) : scores.py l'aplatit en 5 valeurs
    assert tuple(sortie.pred_score.shape) == (NB_PATCHES, 1)
    scores = sortie.pred_score.flatten()
    assert len(scores) == NB_PATCHES

    # Les scores sont des nombres utilisables (ni NaN ni infini). Ils ne sont
    # pas bornés entre 0 et 1 : le seuil est calculé sur ces scores bruts.
    assert torch.isfinite(scores).all()