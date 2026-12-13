"""api/routers/sante.py : la route qui indique si l'API répond (sans jeton)."""

from fastapi import APIRouter

router = APIRouter(tags=["Santé"])


@router.get("/health")
def health():
    """Indique que l'API répond, et si un GPU est visible."""
    try:
        import torch

        gpu = torch.cuda.is_available()
    except ImportError:
        gpu = None    # torch n'est pas installé (par exemple dans les tests)
    return {"statut": "ok", "gpu_disponible": gpu}
