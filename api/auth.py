"""
api/auth.py

Authentification de l'API avec un jeton JWT.

Principe :
  1. Streamlit connaît l'utilisateur connecté. Il fabrique un jeton avec
     creer_token("nom_utilisateur") et l'envoie dans chaque demande :
         Authorization: Bearer <jeton>
  2. L'API vérifie le jeton (signature et date d'expiration) et en tire le
     nom de l'utilisateur.

Le jeton est signé avec la clé secrète JWT_SECRET (fichier .env). Streamlit
et l'API doivent utiliser la même clé. Le jeton expire au bout de quelques
minutes : Streamlit en refabrique un quand il en a besoin.
"""

import os
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

ALGORITHME = "HS256"
DUREE_MINUTES = 15

# Une clé trop courte pourrait être devinée par essais successifs
LONGUEUR_MINIMALE_CLE = 32
# Ancienne valeur d'exemple de .env.example : elle est publique, donc refusée
CLE_EXEMPLE = "changer_cette_valeur"

# Ajoute le bouton "Authorize" dans la documentation Swagger (/docs)
securite = HTTPBearer(auto_error=False)


def lire_cle() -> str:
    """
    Lit la clé secrète dans le .env.

    Lève RuntimeError si elle manque, si c'est la valeur d'exemple ou si elle
    fait moins de 32 caractères.
    """
    cle = os.getenv("JWT_SECRET", "")
    if not cle:
        raise RuntimeError("JWT_SECRET est absent du fichier .env")
    if cle == CLE_EXEMPLE or len(cle) < LONGUEUR_MINIMALE_CLE:
        raise RuntimeError(
            "JWT_SECRET n'est pas assez sûr : il faut au moins 32 caractères aléatoires"
        )
    return cle


def creer_token(utilisateur: str, duree_minutes: int = DUREE_MINUTES) -> str:
    """Fabrique un jeton pour cet utilisateur (utilisé par Streamlit)."""
    expiration = datetime.now(timezone.utc) + timedelta(minutes=duree_minutes)
    contenu = {"sub": utilisateur, "exp": expiration}
    return jwt.encode(contenu, lire_cle(), algorithm=ALGORITHME)


def utilisateur_courant(
    request: Request,
    identifiants: HTTPAuthorizationCredentials = Depends(securite),
) -> str:
    """
    Vérifie le jeton de la demande et renvoie le nom de l'utilisateur.

    Lève une erreur 401 si le jeton est absent, invalide ou expiré.
    """
    if identifiants is None:
        raise HTTPException(status_code=401, detail="Jeton manquant.")

    try:
        contenu = jwt.decode(identifiants.credentials, lire_cle(), algorithms=[ALGORITHME])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Jeton expiré : reconnectez-vous.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Jeton invalide.")

    utilisateur = contenu.get("sub")
    if not utilisateur:
        raise HTTPException(status_code=401, detail="Jeton invalide.")

    # Gardé avec la requête, pour le journal des requêtes (voir main.py)
    request.state.utilisateur = utilisateur
    return utilisateur
