# Documentation de la chaîne d'intégration continue (CI)

Projet : application SpectraLab.IA (LabISEN, imagerie hyperspectrale).
Dernière mise à jour : 15/12/2026.

## 1. Objectif

La chaîne d'intégration continue vérifie automatiquement, à chaque modification du code, que les tests passent (y compris ceux du modèle : patching, entrée et sortie du modèle, exécutés sur processeur) et que les images Docker de l'application et de MLflow se construisent. Elle s'exécute sur une machine vierge fournie par GitHub, sans fichier `.env`, sans les datasets du serveur, sans base MongoDB réelle et sans GPU. Un test qui réussit dans ces conditions ne dépend donc pas de la machine du développeur.

## 2. Outils et justification

| Outil | Rôle |
|---|---|
| GitHub Actions | Exécute la chaîne à chaque push et à chaque pull request |
| pytest | Lance les tests automatisés du dossier `tests/` |
| pytest-cov | Mesure la couverture du code du dossier `modules/` |
| mongomock | Remplace MongoDB par une base factice en mémoire pendant les tests |
| PyTorch (version CPU), anomalib, lightning, mlflow | Exécutent le patching et les tests d'entrée et de sortie du modèle (job `tests-modele`) |
| Docker Compose | Valide `docker-compose.yml` et construit les images (job `docker`) |

Justification du choix de GitHub Actions : le code du projet est déjà hébergé sur GitHub. La chaîne est donc intégrée au dépôt sans service externe à installer, à configurer ni à payer, et son résultat s'affiche directement sur les commits et les pull requests.

Les dépendances de machine learning ne sont pas installées dans le job `tests`, qui reste rapide : les tests qui en ont besoin y sont ignorés. Elles sont installées dans un job séparé, `tests-modele`, en version CPU (`requirements-ci-ml.txt`, mêmes versions que `requirements-ml.txt` du serveur GPU). La version CPU évite de télécharger CUDA, plusieurs Go inutiles sans GPU.

## 3. Fichier de configuration

La chaîne est décrite dans le fichier `.github/workflows/ci.yml`. Il est versionné avec les sources sur le dépôt distant. GitHub le détecte automatiquement grâce à son emplacement, qui est imposé.

## 4. Déclencheurs

| Événement | Effet |
|---|---|
| Push sur n'importe quelle branche | La chaîne se lance |
| Ouverture ou mise à jour d'une pull request | La chaîne se lance |
| Simple commit local, sans push | Rien ne se passe : GitHub ne connaît pas encore le commit |

Aucun filtre n'est appliqué : la chaîne se lance même si les tests n'ont pas été modifiés, car un changement dans `modules/` peut casser un test existant.

## 5. Étapes de la chaîne

Le travail est réparti en trois jobs indépendants, qui tournent en parallèle sur une machine `ubuntu-latest` : `tests`, `tests-modele` et `docker`. Dans chaque job, les étapes sont exécutées dans l'ordre. Si l'une échoue, le job s'arrête et est signalé en échec.

### Job `tests`

| N° | Étape | Description |
|---|---|---|
| 1 | Récupérer le code | Télécharge le dépôt sur la machine (`actions/checkout`) |
| 2 | Installer Python | Installe Python 3.12, avec un cache pip pour accélérer les exécutions suivantes (`actions/setup-python`) |
| 3 | Installer les dépendances | Met à jour pip, puis installe `requirements-dev.txt` |
| 4 | Lancer les tests | Exécute `python -m pytest -q --cov=modules --cov-report=term --cov-report=xml` |
| 5 | Publier le rapport de couverture | Enregistre `coverage.xml` comme fichier téléchargeable, même si les tests ont échoué (`actions/upload-artifact`) |

Le job `tests` dure environ 1 minute (1 min 6 s mesurée le 15/12/2026).

### Job `tests-modele`

Il exécute toute la suite de tests avec torch installé : les tests du patching (`tests/patching/`) et de l'entrée et de la sortie du modèle (`tests/modele/`), ignorés dans le job `tests`, s'y exécutent. Ils sont décrits dans `docs/strategie_tests.md`.

| N° | Étape | Description |
|---|---|---|
| 1 | Récupérer le code | Télécharge le dépôt sur la machine (`actions/checkout`) |
| 2 | Installer Python | Installe Python 3.12, avec un cache pip qui évite de re-télécharger torch à chaque exécution |
| 3 | Installer les dépendances | Met à jour pip, puis installe `requirements-ci-ml.txt` (torch et torchvision en version CPU, anomalib, lightning, mlflow, et `requirements-dev.txt`) |
| 4 | Lancer les tests | Exécute `python -m pytest -q --cov=modules --cov-report=term --cov-report=xml` |
| 5 | Publier le rapport de couverture | Enregistre `coverage.xml` sous le nom `rapport-couverture-modele`, même si les tests ont échoué |

Ce job dure environ 2 min 30 (2 min 27 s mesurée le 15/12/2026, à remesurer avec les derniers tests). Aucun entraînement n'est lancé : les tests du modèle construisent un petit modèle sur processeur, sans téléchargement de poids. Ils ne dépendent ni d'un GPU ni du réseau, à part l'installation des paquets.

### Job `docker`

| N° | Étape | Description |
|---|---|---|
| 1 | Récupérer le code | Télécharge le dépôt sur la machine (`actions/checkout`) |
| 2 | Créer un `.env` à partir du modèle | Copie `.env.example` en `.env`, car Docker Compose lit ce fichier (il ne contient aucun secret) |
| 3 | Vérifier le fichier `docker-compose.yml` | Exécute `docker compose config --quiet` : détecte une erreur de syntaxe ou une variable manquante |
| 4 | Construire les images | Exécute `docker compose build streamlit mlflow` |

L'image du worker (service `worker`, qui contient torch) n'est pas construite en CI : elle pèse plusieurs Go et dépasse ce que la machine GitHub peut raisonnablement construire. Elle se construit sur le serveur avec `docker compose up -d --build`.

## 6. Installation et configuration

Aucune installation n'est nécessaire côté GitHub : la chaîne fonctionne dès que le fichier `.github/workflows/ci.yml` est présent sur le dépôt.

Fichiers de dépendances :

- `requirements.txt` : dépendances de l'application ;
- `requirements-dev.txt` : inclut `requirements.txt`, puis ajoute `pytest`, `pytest-cov` et `mongomock` ;
- `requirements-ci-ml.txt` : inclut `requirements-dev.txt`, puis ajoute torch et torchvision en version CPU, anomalib, lightning et mlflow. Il garde les mêmes versions que `requirements-ml.txt` : en cas de mise à jour de l'un, mettre à jour l'autre.

Aucun secret n'est nécessaire à la CI. Les tests doivent rester indépendants du fichier `.env` : par exemple, les tests des datasets travaillent dans des dossiers temporaires (fixture `disque`, basée sur `tmp_path`) et ne lisent jamais `DATASETS_PATH`, et les tests de `modules/config.py` ignorent le `.env`.

## 7. Procédure de test en local

Avant de pousser, il est conseillé de simuler la machine vierge de la CI :

1. Renommer temporairement le fichier `.env` en `.env.bak`.
2. Créer un environnement virtuel vide et l'activer.
3. Installer les dépendances : `pip install -r requirements-dev.txt`.
4. Lancer les tests : `python -m pytest -q --cov=modules`.
5. Désactiver l'environnement virtuel et restaurer le `.env`.

Commandes correspondantes (Linux) :

```
mv .env .env.bak
python3 -m venv /tmp/venv-ci
source /tmp/venv-ci/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q --cov=modules
deactivate
mv .env.bak .env
```

Si cette procédure réussit, la CI réussit presque toujours.

Pour exécuter aussi les tests du modèle en local (patching, entrée et sortie du modèle), installer en plus la pile ML. Sur une machine sans GPU :

```
pip install -r requirements-ci-ml.txt
python -m pytest -q --cov=modules
```

Sur le serveur GPU, `requirements-ml.txt` suffit. Sans torch, les tests du modèle sont affichés comme ignorés (`s`) et non comme échoués.

## 8. Consulter le résultat

1. Ouvrir le dépôt sur GitHub, onglet **Actions**.
2. Cliquer sur l'exécution voulue, puis sur le job `tests`, `tests-modele` ou `docker`.
3. Chaque étape affiche son état (réussie ou en échec) et ses messages détaillés.
4. Les rapports `rapport-couverture` (job `tests`) et `rapport-couverture-modele` (job `tests-modele`) sont téléchargeables en bas de la page de l'exécution. Le second est le plus complet : il compte aussi le patching.

Un état est aussi affiché à côté de chaque commit et en bas de chaque pull request.

## 9. Protection de la branche `main`

La branche `main` est protégée par les règles suivantes :

- toute modification passe par une pull request (pas de push direct) ;
- les contrôles `tests` et `tests-modele` doivent être réussis pour pouvoir fusionner ;
- la règle s'applique aussi aux administrateurs du dépôt.

Le contrôle `docker` peut être ajouté de la même façon aux contrôles obligatoires, une fois qu'il a tourné au moins une fois sur le dépôt.


## 10. Résolution des problèmes courants

| Symptôme | Cause probable | Solution |
|---|---|---|
| `ModuleNotFoundError` en CI, mais pas en local | Une bibliothèque manque dans `requirements.txt` ou `requirements-dev.txt` | L'ajouter au bon fichier |
| Un test réussit en local et échoue en CI | Le test dépend du `.env` ou d'un fichier de la machine | Isoler le test (`monkeypatch`, `tmp_path`) |
| `unrecognized arguments: --cov` en local | `pytest-cov` n'est pas installé | `pip install -r requirements-dev.txt` |
| Le contrôle `tests` n'apparaît pas dans la protection de branche | La CI n'a jamais tourné | Pousser un commit, attendre la fin de l'exécution, puis revenir au réglage |
| Le job `docker` échoue à l'étape `docker compose config` | Variable obligatoire absente de `.env.example`, ou erreur de syntaxe dans `docker-compose.yml` | Compléter `.env.example` ou corriger le compose, puis le tester en local avec `docker compose config --quiet` |
| Le job `docker` échoue à l'étape de construction | Paquet introuvable ou erreur dans un `Dockerfile` | Lire le message de l'étape, puis reproduire en local avec `docker compose build streamlit mlflow` |
| Le job `tests-modele` échoue à l'étape d'installation (`No matching distribution found for torch`) | Version de torch en version CPU introuvable sur l'index de PyTorch | Vérifier les versions de `requirements-ci-ml.txt` ; elles doivent exister en version CPU |
| Les tests du patching ou du modèle sont ignorés (`s`) | torch n'est pas installé : c'est normal dans le job `tests` | Les lancer avec `requirements-ci-ml.txt` installé, ou lire le job `tests-modele` |

## 11. Limites connues et évolutions prévues

- La couverture de `modules/` était d'environ 51 % lors de la première mise en place ; elle était d'environ 80 % après les tests du modèle (compétence C12) puis d'un peu plus de 70 % après le tri des tests du 16/12 (voir `docs/strategie_tests.md`, à confirmer avec le rapport de la CI). Les scripts d'entraînement ne sont pas exécutés par les tests (l'entraînement est facultatif pour C12).
- Les tests du modèle vérifient son entrée et sa sortie sur des données artificielles, pas la qualité d'un modèle réel.
- La chaîne ne contient pas encore de contrôle de qualité de code (`ruff`) ni d'analyse de sécurité des dépendances (`pip-audit`, `bandit`). Ils seront ajoutés dans une prochaine version.
- La chaîne vérifie seulement que les images `streamlit` et `mlflow` se construisent. Elle ne construit pas l'image du worker et ne publie aucune image : la livraison continue de l'application fait l'objet d'un document séparé (compétence C19).

## 12. Accessibilité du document

Ce document est rédigé en Markdown avec une hiérarchie de titres, des tableaux simples (une ligne d'en-tête, pas de cellules fusionnées) et aucune information transmise par la couleur seule. Il ne contient pas d'image. Il peut être converti en HTML ou en PDF balisé.