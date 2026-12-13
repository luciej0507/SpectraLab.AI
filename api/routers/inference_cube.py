"""
api/routers/inference_cube.py : les routes de l'analyse d'un cube entier.

  GET  /inference/cube/{run_id}/cubes      cubes des datasets autorisés pour l'utilisateur
  POST /inference/cube/{run_id}            lance l'analyse (processeur)
  POST /inference/cube/{run_id}/arreter    arrête l'analyse en cours
  GET  /inference/cube/{run_id}/carte      image du dernier cube analysé

L'état du calcul (progression, résultat) est noté dans MongoDB et dans le
dossier du calcul : l'application le lit directement, comme pour le seuil et
le test.
"""

import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response

from api.auth import utilisateur_courant
from api.calculs import CalculEnCours
from api.crud import modeles
from api.schemas.inference_cube import DemandeCube

router = APIRouter(tags=["Inférence"])
journal = logging.getLogger("api")


@router.get("/inference/cube/{run_id}/cubes")
def lister_cubes(run_id: str, utilisateur: str = Depends(utilisateur_courant)):
    """
    Renvoie les cubes de tous les datasets autorisés pour l'utilisateur, avec le
    rôle des cubes du dataset du modèle (entraînement, validation ou test).
    """
    try:
        modeles.verifier_proprietaire(run_id, utilisateur)
        datasets = modeles.lister_cubes_autorises(run_id, utilisateur)
        return {"run_id": run_id, "datasets": datasets}
    except PermissionError as erreur:
        raise HTTPException(status_code=403, detail=str(erreur))
    except ValueError as erreur:
        raise HTTPException(status_code=422, detail=str(erreur))
    except FileNotFoundError as erreur:
        journal.warning("Introuvable : %s", erreur)
        raise HTTPException(status_code=404, detail="Modèle ou dataset introuvable.")


@router.post("/inference/cube/{run_id}", status_code=202)
def lancer_inference_cube(
    run_id: str,
    demande: DemandeCube,
    utilisateur: str = Depends(utilisateur_courant),
):
    """
    Lance l'analyse d'un cube entier avec ce modèle, sur le processeur. La
    réponse est immédiate : le calcul continue en arrière-plan et son
    avancement est suivi dans l'application.

    Le cube peut venir de n'importe quel dataset autorisé pour l'utilisateur
    (pas seulement celui de l'entraînement). Un seul calcul à la fois : 409 si un autre
    tourne déjà (seuil, test ou autre cube).
    """
    try:
        modeles.verifier_proprietaire(run_id, utilisateur)
        job_id = modeles.lancer_inference_cube(
            run_id, demande.dataset, demande.split, demande.nom_cube, utilisateur
        )
        return {
            "job_id": str(job_id),
            "run_id": run_id,
            "dataset": demande.dataset,
            "split": demande.split,
            "nom_cube": demande.nom_cube,
        }
    except PermissionError as erreur:
        raise HTTPException(status_code=403, detail=str(erreur))
    except CalculEnCours as erreur:
        raise HTTPException(status_code=409, detail=str(erreur))
    except ValueError as erreur:
        raise HTTPException(status_code=422, detail=str(erreur))
    except FileNotFoundError as erreur:
        # Le détail (chemins du serveur, erreur de MLflow) va dans le journal de
        # l'API, pas dans la réponse
        journal.warning("Introuvable : %s", erreur)
        raise HTTPException(status_code=404, detail="Modèle, dataset ou cube introuvable.")


@router.post("/inference/cube/{run_id}/arreter")
def arreter_inference_cube(run_id: str, utilisateur: str = Depends(utilisateur_courant)):
    """Demande l'arrêt de l'analyse en cours (le script s'arrête dans les secondes qui suivent)."""
    try:
        modeles.verifier_proprietaire(run_id, utilisateur)
    except PermissionError as erreur:
        raise HTTPException(status_code=403, detail=str(erreur))
    except FileNotFoundError as erreur:
        journal.warning("Introuvable : %s", erreur)
        raise HTTPException(status_code=404, detail="Modèle introuvable.")

    if not modeles.arreter_inference_cube(run_id):
        raise HTTPException(status_code=404, detail="Aucun calcul en cours pour ce modèle.")
    return {"run_id": run_id, "arret_demande": True}


@router.get("/inference/cube/{run_id}/carte")
def lire_carte_cube(run_id: str, utilisateur: str = Depends(utilisateur_courant)):
    """Renvoie l'image PNG de la carte du dernier cube analysé avec ce modèle."""
    try:
        modeles.verifier_proprietaire(run_id, utilisateur)
        image = modeles.lire_carte_cube(run_id)
    except PermissionError as erreur:
        raise HTTPException(status_code=403, detail=str(erreur))
    except FileNotFoundError as erreur:
        journal.warning("Introuvable : %s", erreur)
        raise HTTPException(status_code=404, detail="Carte introuvable : aucun cube n'a encore été analysé.")
    return Response(content=image, media_type="image/png")
