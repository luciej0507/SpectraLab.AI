# Dockerfile du projet : il fabrique DEUX images à partir de la même recette.
#   - "app" : l'application Streamlit (légère, sans torch)
#   - "ml"  : le worker (patching et entraînement) et l'API d'inférence,
#             avec torch et anomalib
# On choisit laquelle construire avec "target" dans docker-compose.yml.
#
# Règle importante : le code du projet (COPY . .) est copié EN DERNIER dans
# chaque image. Les installations lourdes (torch...) sont faites avant : tant
# que les fichiers requirements*.txt ne changent pas, Docker les garde en
# mémoire et une modification du code ne coûte que quelques secondes.

# ---------------------------------------------------------------------------
# Étape commune : Python et les bibliothèques légères
# ---------------------------------------------------------------------------

# 1. Point de départ : un Linux minimal avec Python 3.12
#    (même version que dans la CI GitHub)
FROM python:3.12-slim AS base

# 2. Réglages Python pour Docker :
#    - les messages s'affichent tout de suite dans "docker logs"
#    - pas de fichiers .pyc inutiles
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# 3. Dossier de travail dans l'image : tout se passera dans /app
WORKDIR /app

# 4. On copie SEULEMENT requirements.txt, puis on installe.
#    Astuce : Docker garde cette étape en mémoire. Tant que requirements.txt
#    ne change pas, il ne réinstalle rien.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


# ---------------------------------------------------------------------------
# Image "app" : application Streamlit
# ---------------------------------------------------------------------------
FROM base AS app

# 5. PyJWT : Streamlit s'en sert pour fabriquer le jeton d'accès à l'API.
#    Il est dans un fichier à part (et non dans requirements.txt) pour ne pas
#    invalider le cache de l'étape "base", donc celui de torch dans l'image "ml".
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 6. On copie le code du projet (sauf ce qui est dans .dockerignore)
COPY . .

# 7. Streamlit écoute sur le port 8501
EXPOSE 8501

# 8. Commande lancée au démarrage du container.
#    --server.address=0.0.0.0 : indispensable, sinon Streamlit n'est pas
#    joignable depuis l'extérieur du container.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]


# ---------------------------------------------------------------------------
# Image "ml" : worker et API (part de l'étape commune et lui ajoute torch, etc.)
# ---------------------------------------------------------------------------
FROM base AS ml

# Bibliothèques système souvent demandées par les outils d'image (OpenCV).
# Sans elles, un "import cv2" peut échouer dans une image Python minimale.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Pile d'apprentissage : torch (CUDA 12.8), anomalib, lightning, mlflow.
# Cette étape est longue et lourde (plusieurs Go) : elle n'est refaite que
# si requirements-ml.txt change.
COPY requirements-ml.txt .
RUN pip install --no-cache-dir -r requirements-ml.txt

# PyJWT : l'API s'en sert pour vérifier les jetons. Cette installation est
# placée APRES celle de torch : si requirements-api.txt change, seule cette
# petite étape est refaite et torch reste en cache.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Le code du projet, copié en dernier : une modification du code ne
# relance pas l'installation de torch.
COPY . .

# Le worker n'ouvre aucun port. Il tourne en boucle et lit la file de jobs.
# (L'API remplace cette commande avec "command:" dans docker-compose.yml.)
CMD ["python", "worker.py"]