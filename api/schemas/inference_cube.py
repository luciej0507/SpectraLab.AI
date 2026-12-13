"""
api/schemas/inference_cube.py

La demande envoyée par Streamlit pour analyser un cube entier.
FastAPI vérifie automatiquement ces champs : une demande incorrecte
est refusée avec une erreur 422.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class DemandeCube(BaseModel):
    """Le cube à analyser : son dataset (parmi ceux autorisés), son split et son nom."""

    # Nom du dataset tel que la liste des cubes le donne (chemin relatif à la racine des datasets)
    dataset: str = Field(min_length=1, max_length=300, description="Dataset du cube, parmi ceux autorisés")
    # Seules ces trois valeurs sont acceptées
    split: Literal["train", "val", "test"] = Field(default="test", description="train, val ou test")
    # Lettres, chiffres, "_", "-", ".", espaces et parenthèses : pas de "/" dans le nom
    nom_cube: str = Field(
        min_length=1,
        max_length=200,
        pattern=r"^[\w().\- ]+$",
        description="Nom du cube sans extension, par exemple UseCase_1_(Avoine1)_Anomaly_Easy_L9_8",
    )

    @field_validator("dataset")
    @classmethod
    def dataset_sans_remontee(cls, nom: str) -> str:
        """Refuse ".." (le nom est de toute façon comparé à la liste des datasets autorisés)."""
        if ".." in nom:
            raise ValueError("Nom de dataset incorrect.")
        return nom

    @field_validator("nom_cube")
    @classmethod
    def sans_remontee_de_dossier(cls, nom: str) -> str:
        """Refuse ".." : un nom de cube ne remonte jamais dans les dossiers."""
        if ".." in nom:
            raise ValueError("Nom de cube incorrect.")
        return nom
