"""
api/routers/evaluation.py : les routes de l'évaluation d'un modèle.

  GET  /evaluation/{run_id}                    seuil et métriques enregistrés
  POST /evaluation/{run_id}/{etape}            lance le seuil ou le test (processeur)
  POST /evaluation/{run_id}/{etape}/arreter    arrête le calcul en cours
  GET  /evaluation/{run_id}/figure/{etape}     image de la figure d'une étape
"""

import logging
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Response

from api.auth import utilisateur_courant
from api.calculs import CalculEnCours
from api.crud import modeles
from api.schemas.evaluation import DemandeEvaluation

router = APIRouter(tags=["Évaluation"])
journal = logging.getLogger("api")

# Les deux étapes possibles : seules ces valeurs sont acceptées
Etape = Literal["seuil", "test"]


@router.get("/evaluation/{run_id}")
def lire_evaluation(run_id: str, utilisateur: str = Depends(utilisateur_courant)):
    """
    Renvoie le seuil et les métriques du test enregistrés dans MLflow pour ce
    modèle.

    "seuil" et "test" valent null tant que le calcul correspondant n'a pas été fait.
    """
    try:
        modeles.verifier_proprietaire(run_id, utilisateur)
        return modeles.lire_evaluation(run_id)
    except PermissionError as erreur:
        raise HTTPException(status_code=403, detail=str(erreur))
    except FileNotFoundError as erreur:
        # Le détail va dans le journal de l'API, pas dans la réponse
        journal.warning("Introuvable : %s", erreur)
        raise HTTPException(status_code=404, detail="Modèle introuvable.")


@router.post("/evaluation/{run_id}/{etape}", status_code=202)
def lancer_evaluation(
    run_id: str,
    etape: Etape,
    demande: Optional[DemandeEvaluation] = None,
    utilisateur: str = Depends(utilisateur_courant),
):
    """
    Lance le calcul du seuil (sur le CSV val) ou du test (sur le CSV test), sur
    le processeur. La réponse est immédiate : le calcul continue en arrière-plan
    et son avancement est suivi dans l'application.

    Un seul calcul à la fois : 409 si un autre tourne déjà.
    """
    fraction = demande.fraction_test if demande else 100
    try:
        modeles.verifier_proprietaire(run_id, utilisateur)
        job_id = modeles.lancer_evaluation(run_id, etape, fraction, utilisateur)
        return {"job_id": str(job_id), "run_id": run_id, "etape": etape}
    except PermissionError as erreur:
        raise HTTPException(status_code=403, detail=str(erreur))
    except CalculEnCours as erreur:
        raise HTTPException(status_code=409, detail=str(erreur))
    except ValueError as erreur:
        raise HTTPException(status_code=422, detail=str(erreur))
    except FileNotFoundError as erreur:
        journal.warning("Introuvable : %s", erreur)
        raise HTTPException(status_code=404, detail="Modèle introuvable.")


@router.post("/evaluation/{run_id}/{etape}/arreter")
def arreter_evaluation(run_id: str, etape: Etape, utilisateur: str = Depends(utilisateur_courant)):
    """Demande l'arrêt du calcul en cours (le script s'arrête dans les secondes qui suivent)."""
    try:
        modeles.verifier_proprietaire(run_id, utilisateur)
    except PermissionError as erreur:
        raise HTTPException(status_code=403, detail=str(erreur))
    except FileNotFoundError as erreur:
        journal.warning("Introuvable : %s", erreur)
        raise HTTPException(status_code=404, detail="Modèle introuvable.")

    if not modeles.arreter_evaluation(run_id, etape):
        raise HTTPException(status_code=404, detail="Aucun calcul en cours pour ce modèle.")
    return {"run_id": run_id, "etape": etape, "arret_demande": True}


@router.get("/evaluation/{run_id}/figure/{etape}")
def lire_figure(run_id: str, etape: Etape, utilisateur: str = Depends(utilisateur_courant)):
    """Renvoie l'image PNG de la figure d'une étape : répartition des scores (seuil) ou courbes (test)."""
    try:
        modeles.verifier_proprietaire(run_id, utilisateur)
        image = modeles.lire_figure(run_id, etape)
    except PermissionError as erreur:
        raise HTTPException(status_code=403, detail=str(erreur))
    except FileNotFoundError as erreur:
        journal.warning("Introuvable : %s", erreur)
        raise HTTPException(status_code=404, detail="Figure introuvable : le calcul n'est pas encore fait.")
    return Response(content=image, media_type="image/png")
