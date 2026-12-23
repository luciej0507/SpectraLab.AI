# Documentation de la chaîne d'intégration continue (CI)

Projet : application SpectraLab.AI (LabISEN, imagerie hyperspectrale).
Dernière mise à jour : 16/12/2026.

## 1. Objectif

La chaîne d'intégration continue vérifie automatiquement, à chaque modification du code, que les tests passent (y compris ceux du modèle : patching, entrée et sortie du modèle, exécutés sur processeur) que le code respecte des règles de qualité de base (`ruff`) et que les images Docker de l'application et de MLflow se construisent. Elle cherche aussi les failles de sécurité connues dans les bibliothèques utilisées (`pip-audit`) et les secrets oubliés dans le code (`detect-secrets`). Les mêmes contrôles de qualité et de secrets sont aussi lancés sur la machine du développeur, avant chaque commit (`pre-commit`). Elle s'exécute sur une machine vierge fournie par GitHub, sans fichier `.env`, sans les datasets du serveur, sans base MongoDB réelle et sans GPU. Un test qui réussit dans ces conditions ne dépend donc pas de la machine du développeur.

## 2. Outils et justification

| Outil | Rôle |
|---|---|
| GitHub Actions | Exécute la chaîne à chaque push et à chaque pull request |
| pytest | Lance les tests automatisés du dossier `tests/` |
| pytest-cov | Mesure la couverture du code du dossier `modules/` |
| mongomock | Remplace MongoDB par une base factice en mémoire pendant les tests |
| PyTorch (version CPU), anomalib, lightning, mlflow | Exécutent le patching et les tests d'entrée et de sortie du modèle (job `tests-modele`) |
| Docker Compose | Valide `docker-compose.yml` et construit les images (job `docker`) |
| ruff | Contrôle de qualité du code : imports inutilisés, noms non définis, erreurs d'écriture (job `qualite`, règles dans `ruff.toml`) |
| pip-audit | Compare les versions des bibliothèques (`requirements*.txt`) à la base publique des failles de sécurité connues (job `securite`) |
| detect-secrets | Cherche les mots de passe, clés et jetons oubliés dans le code (job `secrets`, et avant chaque commit) |
| pre-commit | Lance `ruff` et `detect-secrets` sur la machine du développeur à chaque `git commit`, avant que le code parte sur GitHub (`.pre-commit-config.yaml`) |

Justification du choix de GitHub Actions : le code du projet est déjà hébergé sur GitHub. La chaîne est donc intégrée au dépôt sans service externe à installer, à configurer ni à payer, et son résultat s'affiche directement sur les commits et les pull requests.

Justification de `ruff` et `pip-audit` : les tests vérifient que le code fait ce qu'il doit, mais pas qu'il est propre ni que ses dépendances sont sûres. `ruff` est un seul outil rapide (quelques secondes) et sans configuration lourde ; `pip-audit` interroge la base de failles publiée pour Python. `detect-secrets` répond à un risque que les tests ne voient pas : un secret poussé sur GitHub reste dans l'historique même s'il est supprimé ensuite, et doit alors être changé. Le contrôle avant commit (`pre-commit`) le bloque avant le push ; le job `secrets` refait la même vérification côté GitHub, car un contrôle local peut être contourné (`git commit --no-verify`) ou ne pas être installé sur une machine. `bandit` (analyse de sécurité du code) n'est pas retenu : sur un projet de cette taille, il signalerait surtout des faux positifs (par exemple l'usage normal de `subprocess` par le worker).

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

### Job `qualite`

| N° | Étape | Description |
|---|---|---|
| 1 | Récupérer le code | Télécharge le dépôt sur la machine (`actions/checkout`) |
| 2 | Installer Python | Installe Python 3.12 |
| 3 | Installer ruff | `pip install ruff` (aucune dépendance du projet n'est nécessaire) |
| 4 | Vérifier le code avec ruff | Exécute `ruff check .` avec les règles de `ruff.toml` (E4, E7, E9 et F) : l'étape échoue si une remarque est trouvée |

### Job `securite`

| N° | Étape | Description |
|---|---|---|
| 1 | Récupérer le code | Télécharge le dépôt sur la machine (`actions/checkout`) |
| 2 | Installer Python | Installe Python 3.12 |
| 3 | Installer pip-audit | `pip install pip-audit` |
| 4 | Chercher les failles connues | Exécute `pip-audit` sur `requirements.txt`, `requirements-api.txt` et `requirements-dev.txt`, avec `--no-deps` (seules les versions écrites dans les fichiers sont vérifiées). Une faille est ignorée volontairement (voir section 11) |

Le fichier `requirements-ml.txt` (torch, anomalib, mlflow) n'est pas vérifié par ce job, car il utilise un index de téléchargement particulier (PyTorch). Sa vérification est à ajouter après une première exécution réussie du job.

### Job `secrets`

| N° | Étape | Description |
|---|---|---|
| 1 | Récupérer le code | Télécharge le dépôt sur la machine (`actions/checkout`) |
| 2 | Installer Python | Installe Python 3.12 |
| 3 | Installer detect-secrets | `pip install detect-secrets==1.5.0` (même version que dans `.pre-commit-config.yaml`) |
| 4 | Chercher les secrets | Analyse les fichiers suivis par Git avec `detect-secrets-hook --baseline .secrets.baseline` : l'étape échoue si un secret absent du fichier de référence est trouvé |

Le fichier `.secrets.baseline` liste les faux positifs connus : des mots de passe factices dans les tests (`tests/conftest.py`, `tests/comptes/test_users.py`, `tests/comptes/test_sessions.py`). Il ne contient aucun secret en clair (seulement des empreintes).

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

Pour que les contrôles se lancent automatiquement avant chaque commit, installer `pre-commit` une seule fois par copie du dépôt, avec le Python du projet :

```
pip install -r requirements-dev.txt
pre-commit install
```

Ensuite, chaque `git commit` lance `ruff` et `detect-secrets` sur les fichiers modifiés. Cela fonctionne aussi avec le bouton Commit de VS Code : en cas de refus, le message s'affiche dans la notification d'erreur (bouton « Show Command Output ») et dans la sortie « Git ». Pour tout vérifier à la main : `pre-commit run --all-files`.

Pour lancer aussi les contrôles de qualité et de sécurité en local :

```
pip install ruff pip-audit
ruff check .
pip-audit -r requirements.txt -r requirements-api.txt -r requirements-dev.txt --no-deps --ignore-vuln CVE-2026-137940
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
2. Cliquer sur l'exécution voulue, puis sur le job `tests`, `tests-modele`, `docker`, `qualite`, `securite` ou `secrets`.
3. Chaque étape affiche son état (réussie ou en échec) et ses messages détaillés.
4. Les rapports `rapport-couverture` (job `tests`) et `rapport-couverture-modele` (job `tests-modele`) sont téléchargeables en bas de la page de l'exécution. Le second est le plus complet : il compte aussi le patching.

Un état est aussi affiché à côté de chaque commit et en bas de chaque pull request.

## 9. Protection de la branche `main`

La branche `main` est protégée par les règles suivantes :

- toute modification passe par une pull request (pas de push direct) ;
- les contrôles `tests` et `tests-modele` doivent être réussis pour pouvoir fusionner ;
- le contrôle `qualite` (`ruff`) peut être ajouté de la même façon (il est stable : le code ne change pas de règles tout seul) ; le contrôle `secrets` peut l'être aussi, une fois qu'il a tourné au moins une fois ; le contrôle `securite` (`pip-audit`) n'est volontairement pas obligatoire, car une nouvelle faille publiée peut le faire échouer sans que le code ait changé ;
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
| Le job `qualite` échoue (`F401`, `F841`, `E741`...) | `ruff` a trouvé un import inutilisé, une variable inutilisée ou un nom ambigu | Lire la ligne indiquée ; `ruff check . --fix` corrige seul les imports inutilisés |
| Le job `securite` échoue (`Found 1 known vulnerability`) | Une bibliothèque a une faille publiée | Lire le nom et la version corrigée dans le message, mettre à jour le fichier requirements, relancer les tests |
| Le commit est refusé : `Detect secrets ... Failed`, avec `Potential secrets about to be committed` | `detect-secrets` a trouvé un mot de passe, une clé ou un jeton dans un fichier ajouté | Retirer le secret du code (le mettre dans `.env`). Si c'est un faux positif (mot de passe factice d'un test), lancer `detect-secrets scan --baseline .secrets.baseline`, vérifier avec `detect-secrets audit .secrets.baseline`, puis ajouter le fichier de référence au commit. Si le secret a été poussé sur GitHub, le changer : le supprimer du code ne suffit pas |
| Le commit est refusé : `The baseline file was updated. Please git add .secrets.baseline` | Une ligne a bougé dans un fichier qui contient un faux positif connu (par exemple `tests/conftest.py`) : le fichier de référence a été mis à jour automatiquement | `git add .secrets.baseline`, puis refaire le commit |
| Le commit est refusé : `ruff check ... Failed` avec `files were modified by this hook` | `ruff` a corrigé un fichier tout seul (par exemple un import inutilisé retiré) | Ajouter à nouveau le fichier corrigé (`git add`), puis refaire le commit |
| Les contrôles ne se lancent pas à chaque commit | `pre-commit install` n'a pas été exécuté sur cette copie du dépôt | Lancer `pre-commit install` (une fois par copie) |
| Les tests du patching ou du modèle sont ignorés (`s`) | torch n'est pas installé : c'est normal dans le job `tests` | Les lancer avec `requirements-ci-ml.txt` installé, ou lire le job `tests-modele` |

## 11. Limites connues et évolutions prévues

- La couverture de `modules/` était d'environ 51 % lors de la première mise en place ; elle était d'environ 80 % après les tests du modèle (compétence C12) puis d'un peu plus de 70 % après le tri des tests du 16/12 (voir `docs/strategie_tests.md`, à confirmer avec le rapport de la CI). Les scripts d'entraînement ne sont pas exécutés par les tests (l'entraînement est facultatif pour C12).
- Une faille est ignorée volontairement par `pip-audit` : CVE-2026-137940 (Pillow 13.0.0, fonction `ImageMath`, dépassement d'entier), signalée le 23/12/2026. Aucune version corrigée n'est publiée (13.0.0 est la dernière) et le code n'utilise pas `ImageMath`. L'option `--ignore-vuln CVE-2026-137940` est dans `ci.yml` et dans la commande de la procédure locale. **À retirer dès que Pillow publie un correctif** : mettre Pillow à jour, puis supprimer l'option.
- Les tests du modèle vérifient son entrée et sa sortie sur des données artificielles, pas la qualité d'un modèle réel.
- Les contrôles avant commit (`pre-commit`) sont locaux : ils doivent être installés sur chaque copie du dépôt et peuvent être contournés (`git commit --no-verify`). Les jobs `qualite` et `secrets` de la CI refont les mêmes vérifications côté GitHub.
- Le contrôle de qualité utilise seulement les règles de base de `ruff` (pas de règles de style ni de longueur de ligne). `pip-audit` ne vérifie pas encore `requirements-ml.txt`, et `bandit` n'est pas utilisé (voir la justification en section 2).
- La chaîne vérifie seulement que les images `streamlit` et `mlflow` se construisent. Elle ne construit pas l'image du worker et ne publie aucune image : la livraison continue de l'application fait l'objet d'un document séparé, `docs/cd.md` (compétence C19).

## 12. Accessibilité du document

Ce document est rédigé en Markdown avec une hiérarchie de titres, des tableaux simples (une ligne d'en-tête, pas de cellules fusionnées) et aucune information transmise par la couleur seule. Il ne contient pas d'image. Il peut être converti en HTML ou en PDF balisé.