"""
api/schemas/evaluation.py

La demande envoyée par Streamlit pour lancer le seuil ou le test d'un modèle.
"""

from pydantic import BaseModel, Field


class DemandeEvaluation(BaseModel):
    """Les informations facultatives d'un calcul."""

    fraction_test: int = Field(
        default=100, ge=1, le=100,
        description="Part du CSV test utilisée, en pourcentage (étape test seulement)",
    )
