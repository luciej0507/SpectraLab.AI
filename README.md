# Application HSI (ISEN / LabISEN)

Application web pour gérer des datasets hyperspectraux et lancer des entraînements.
Elle fonctionne avec Docker : une seule commande démarre tout.

## Comment ça marche

L'application est composée de cinq parties, appelées "containers" :

| Container | À quoi il sert |
|---|---|
| `spectralab_streamlit` | Le site web (http://localhost:8501) |
| `spectralab_worker` | Fait les calculs lourds (patching, entraînement) avec les GPU |
| `spectralab_mlflow` | Garde l'historique des entraînements (http://localhost:5000) |
| `spectralab_mongo` | La base de données (comptes, liste des calculs à faire) |
| `spectralab_api` | L'API d'inférence : calcule le seuil, le test et l'analyse d'un cube avec un modèle MLflow, sur le processeur (http://localhost:8000/docs) |

Le site ne fait aucun calcul : il dépose une demande dans la base. Le worker la lit et lance le calcul.
L'API, elle, répond tout de suite : elle lance le calcul en arrière-plan (sur le processeur, un seul calcul à la fois) et l'application suit sa progression.

## L'API d'inférence

L'API est utilisée par la page Inférence de l'application : calcul du seuil, test du modèle et analyse d'un cube entier.
Toutes ses routes, sauf `/health`, demandent un jeton (fabriqué par l'application, avec la clé `JWT_SECRET` du `.env`).
Pour consulter la liste des routes depuis le serveur, ouvrir http://localhost:8000/docs.
L'architecture, les routes et les règles d'accès sont décrites dans `docs/architecture_api.md`.
La description OpenAPI de l'API est consultable dans `docs/openapi.json`.

Les calculs se règlent avec `EVALUATION_NB_THREADS` et `EVALUATION_NB_WORKERS` dans le `.env`
(après une modification : `docker compose up -d api`).

## Plusieurs entraînements en même temps

Le worker peut faire tourner plusieurs entraînements à la fois :

- un seul entraînement par GPU ;
- au maximum `WORKER_MAX_ENTRAINEMENTS` entraînements (fichier `.env`, 2 par défaut) ;
- un seul entraînement par utilisateur, en attente ou en cours ;
- un seul patching à la fois, en parallèle des entraînements.

Un entraînement dont le GPU est occupé reste en attente, puis démarre tout seul.
Après une modification du `.env`, lancer `docker compose up -d worker` quand aucun
entraînement ne tourne.

## Prérequis

- Docker et Docker Compose
- Pour utiliser les GPU : le NVIDIA Container Toolkit. Pour vérifier qu'il fonctionne : `docker run --rm --gpus all ubuntu nvidia-smi` doit afficher les GPU.

## Installation

### 1. Récupérer le code

```bash
git clone https://github.com/luciej0507/labisen-hsi-app.git
cd labisen-hsi-app
```

### 2. Configurer le fichier `.env`

```bash
cp .env.example .env
```

Puis ouvrir `.env` et renseigner ces cinq lignes :

- `MONGO_DB_NAME` : le nom de la base de données.
- `DATASETS_PATH` : le dossier du serveur qui contient les datasets.
- `DONNEES_APP_PATH` : le dossier du projet sur le serveur (celui qui contient `entrainements/` et `suivi_patching/`).
- `MLFLOW_URL_PUBLIQUE` : l'adresse de MLflow ouverte dans le navigateur : `http://localhost:5000` (voir « Ouvrir MLflow » plus bas).
- `JWT_SECRET` : la clé secrète de l'API, au moins 32 caractères aléatoires. La générer avec `python3 -c "import secrets; print(secrets.token_hex(32))"`. La remplacer si elle a pu être vue par quelqu'un d'autre.

Les autres lignes du fichier sont déjà réglées par Docker, il n'y a rien à faire.

### 3. Démarrer

```bash
docker compose up -d --build
```

La première fois, c'est long (plusieurs Go à télécharger). Ensuite, c'est rapide.

Pour vérifier que tout tourne :

```bash
docker compose ps
```

Les cinq containers doivent être "Up" (et `mongo` et `mlflow` "healthy").

### 4. Créer le compte administrateur (une seule fois)

```bash
docker compose exec streamlit python scripts/init_admin.py
```

Le script demande un nom d'utilisateur et un mot de passe.

### 5. Ouvrir le site

Aller sur http://localhost:8501. Si le serveur est distant, remplacer `localhost` par le nom du serveur, ou utiliser une redirection de port SSH ou VS Code.

## Ouvrir MLflow

MLflow n'a pas de mot de passe. Son port (5000) est donc ouvert seulement sur le serveur lui-même : l'adresse `http://nom-du-serveur:5000` ne fonctionne pas.

Depuis son ordinateur, il faut rediriger le port 5000 :

- avec VS Code connecté au serveur : onglet **Ports**, puis **Forward a Port**, et saisir `5000` ;
- ou avec SSH, dans un terminal à laisser ouvert :

```bash
ssh -L 5000:localhost:5000 utilisateur@nom-du-serveur
```

Ouvrir ensuite http://localhost:5000.

Limite connue : toute personne qui a un compte sur le serveur peut encore accéder à MLflow.

## Commandes utiles

```bash
# Démarrer, ou appliquer un changement
docker compose up -d --build

# Voir l'état des containers
docker compose ps

# Lire les messages d'un container (Ctrl+C pour quitter)
docker compose logs -f worker

# Redémarrer un container
docker compose restart streamlit

# Tout arrêter (les données sont conservées)
docker compose down
```

## À retenir

- **Ne jamais écrire `docker compose down -v`** : cela supprime la base de données.
- **Après une modification du code,** refaire `docker compose up -d --build`.
- **Ne pas relancer le worker pendant un entraînement :** le calcul serait interrompu.
- **Un seul worker à la fois.** Si un `python worker.py` tourne encore à la main, l'arrêter avant.
- **Ne pas ajouter de ligne `user:` dans `docker-compose.yml`.** Docker fonctionne ici en mode "rootless" : les containers utilisent déjà les droits de la personne qui l'a lancé.

## Sauvegarder la base de données

```bash
# À faire une seule fois
chmod +x backup_mongo.sh restore_mongo.sh

# Sauvegarder (crée le dossier dump_mongo)
./backup_mongo.sh

# Restaurer depuis dump_mongo
./restore_mongo.sh
```

## Développer sur sa machine (sans Docker pour le code)

On peut ne garder que la base de données dans Docker, et lancer le reste avec Python.

```bash
# 1. Environnement Python
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt

# 2. Base de données seule
docker compose up -d mongo

# 3. Compte administrateur (une seule fois)
python scripts/init_admin.py

# 4. Site
streamlit run app.py
```

Dans le `.env`, garder `MONGO_URI=mongodb://localhost:27017`.

Pour lancer aussi le worker, sur une machine avec GPU :

```bash
pip install -r requirements-ml.txt
python worker.py
```

Pour lancer les tests :

```bash
python -m pytest -q --cov=modules
```

Pour lancer seulement les tests d'intégration, ou seulement les tests unitaires :

```bash
python -m pytest -m integration
python -m pytest -m "not integration"
```

## Contrôles avant chaque commit (pre-commit)

Deux contrôles se lancent automatiquement à chaque `git commit` (y compris avec le bouton Commit de VS Code) : `ruff` (qualité du code) et `detect-secrets` (aucun mot de passe ni clé dans le code). À installer une seule fois par copie du dépôt :

```bash
pip install -r requirements-dev.txt
pre-commit install
```

Pour les lancer à la main sur tous les fichiers : `pre-commit run --all-files`. Quand un contrôle refuse le commit, lire le message, corriger, ajouter à nouveau les fichiers modifiés (`git add`), puis refaire le commit. Détails dans `docs/ci.md`.

## Vérification automatique

À chaque push sur GitHub, les tests sont lancés et les images Docker sont construites pour vérifier qu'elles fonctionnent. Le détail est dans `docs/ci.md`.

## Livraison des images

Quand la CI réussit sur `main`, les images Docker sont publiées sur GHCR (le registre d'images de GitHub) avec un numéro de version, et une release GitHub est créée. Pour installer une version publiée sur une machine (ou revenir à une version précédente), utiliser `docker-compose.prod.yml`. Le détail, y compris la configuration des secrets GitHub, est dans `docs/cd.md`.