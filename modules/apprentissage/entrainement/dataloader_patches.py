from anomalib.data import AnomalibDataset
from anomalib.data import ImageItem
import pandas as pd
import numpy as np
import torch


# Nombre maximum de fichiers de patches gardés ouverts en même temps dans un
# processus. Au-delà, on vide la mémoire des fichiers ouverts pour ne pas
# dépasser la limite de fichiers ouverts du système.
MAX_FICHIERS_OUVERTS = 256


# fonction extraite de dataloader.py pour normaliser les cubes par bande
def normalize_cube_per_band(cube):
    """
    cube shape: (B, H, W)
    Normalisation min-max par bande entre 0 et 1
    """

    # min et max calculés sur chaque bande (sur axes H et W)
    min_vals = cube.min(axis=(1, 2), keepdims=True)  # shape (B,1,1)
    max_vals = cube.max(axis=(1, 2), keepdims=True)  # shape (B,1,1)

    denom = max_vals - min_vals
    denom[denom == 0] = 1  # éviter division par zéro ()

    cube_norm = (cube - min_vals) / denom   # chaque valeur est ramenée entre 0 et 1

    return cube_norm.astype(np.float32)     # et non float64 : c'est ce qui est attendu par PyTorch



# Dataloader personnalisé pour les patches, compatible avec anomalib
class HSIDataset(AnomalibDataset):
    def __init__(self, csv_file, transform=None):
        super().__init__()
        self.transform = transform
        self.label_map = {'normal': 0, 'anormal': 1}

        df = pd.read_csv(csv_file)
        # Colonnes obligatoires pour AnomalibDataset
        df['image_path'] = df['path_dat']
        df['split'] = 'train'
        df['label_index'] = df['label']
        self.samples = df

        # Le CSV est lu une seule fois : on garde les colonnes utiles dans de
        # simples tableaux numpy. C'est beaucoup plus rapide que de relire une
        # ligne du tableau pandas (df.iloc) pour chaque patch.
        self.chemins_dat = df['path_dat'].to_numpy()
        self.chemins_npy = df['path_npy'].to_numpy()
        self.index_patches = df['index'].to_numpy()
        self.labels = df['label'].to_numpy()

        # Fichiers de patches déjà ouverts : {chemin_dat : tableau memmap}.
        # Il reste vide ici et se remplit au fur et à mesure des lectures.
        # Chaque processus de chargement (worker) a sa propre copie.
        self.memmaps_ouverts = {}


    def __len__(self):
        return len(self.samples)


    def _ouvrir_fichier(self, path_dat, path_npy):
        """
        Renvoie le tableau memmap d'un fichier de patches.

        Le fichier n'est ouvert qu'à la première demande : les patches suivants
        du même fichier réutilisent le tableau déjà ouvert.
        """
        if path_dat not in self.memmaps_ouverts:
            # Trop de fichiers ouverts : on repart de zéro
            if len(self.memmaps_ouverts) >= MAX_FICHIERS_OUVERTS:
                self.memmaps_ouverts.clear()

            # Lecture de la forme du tableau depuis le .npy
            patches_shape = tuple(np.load(path_npy))

            # memmap : lecture sans tout charger en RAM
            self.memmaps_ouverts[path_dat] = np.memmap(
                path_dat, dtype='float32', mode='r', shape=patches_shape
            )

        return self.memmaps_ouverts[path_dat]


    def __getitem__(self, idx):
        # Informations du patch (lues dans les tableaux numpy)
        path_dat = self.chemins_dat[idx]
        path_npy = self.chemins_npy[idx]
        index_in_tensor = int(self.index_patches[idx])
        label = int(self.labels[idx])

        # Fichier de patches (ouvert une seule fois, puis réutilisé)
        patches_memmap = self._ouvrir_fichier(path_dat, path_npy)

        # Extraction du patch voulu : (300, 1, 100) dans le fichier,
        # np.array en fait une vraie copie en mémoire (une seule lecture du disque)
        tensor = np.array(patches_memmap[index_in_tensor])

        # Réorganisation des axes : (300, 1, 100) devient (1, 300, 100)
        tensor = np.transpose(tensor, (1, 0, 2))

        tensor = normalize_cube_per_band(tensor)

        # Transformations optionnelles
        if self.transform:
            tensor = self.transform(tensor)

        # Conversion numpy en tensor torch, prêt pour le modèle
        tensor = torch.tensor(tensor, dtype=torch.float32)       # shape: (1, 300, 100)

        # Passage de 1 à 3 canaux (on répète le canal)
        # pour compatibilité avec les modèles pré-entraînés qui attendent 3 canaux RGB
        tensor = tensor.repeat(3, 1, 1)           # shape: (3, 300, 100)

        # Anomalib attend un objet ImageItem (et non un tuple)
        return ImageItem(
            image = tensor,
            gt_label = torch.tensor(label, dtype=torch.long),
            image_path = path_dat,
        )