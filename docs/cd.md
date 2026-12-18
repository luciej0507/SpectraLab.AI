# Documentation de la chaîne de livraison continue de l'application (CD)

Projet : application SpectraLab.AI (LabISEN, imagerie hyperspectrale).
Dernière mise à jour : 17/12/2026.

## 1. Objectif

La chaîne de livraison continue prend la suite de la chaîne d'intégration continue (voir `docs/ci.md`). Quand la CI réussit sur la branche `main`, elle fabrique automatiquement les images Docker de l'application (packaging), vérifie qu'elles démarrent, les publie sur GHCR (le registre d'images de GitHub), puis crée une release GitHub qui annonce la nouvelle version (livraison).

Le résultat est un livrable versionné et prêt à installer sur n'importe quelle machine avec Docker. La chaîne ne déploie rien automatiquement : l'installation sur un serveur est décrite à la section 9. Ce choix est volontaire : l'application est déjà hébergée sur le serveur de l'école, et un déploiement automatique demanderait de donner à GitHub un accès à ce serveur (secrets, ouverture réseau) sans bénéfice pour le projet.

## 2. Outils et justification

| Outil | Rôle |
|---|---|
| GitHub Actions | Exécute la chaîne (déjà utilisé pour la CI) |
| Docker | Construit les images à partir du `Dockerfile` |
| GHCR (GitHub Container Registry) | Registre qui stocke les images versionnées |
| GitHub Releases | Annonce chaque version et garde son historique |
| Docker Compose | Démarre l'ensemble des services (`docker-compose.yml`, et `docker-compose.prod.yml` pour les images publiées) |

Justification de GitHub Actions : le code est déjà sur GitHub et la CI y tourne. La chaîne de livraison reste au même endroit, sans service externe à installer, et se déclenche à la suite de la CI.

Justification de GHCR : le registre est intégré à GitHub. La publication utilise le jeton que GitHub fournit automatiquement à chaque exécution : aucun compte supplémentaire, aucun jeton personnel et aucun secret à créer ni à renouveler. Les droits sur les images suivent ceux du dépôt, ce qui simplifie la reprise du projet (section 12). Alternative étudiée : Docker Hub, qui n'est lié ni à GitHub ni au serveur de l'école, mais qui demande un compte personnel, un jeton et deux secrets à recréer par chaque personne qui reprend le projet.

Justification des images : le `Dockerfile` produit deux familles d'images. L'image `app` (Streamlit) est légère. L'image `ml` (worker et API) contient torch avec CUDA et pèse plusieurs Go. Elles sont publiées séparément pour que l'échec de la plus lourde ne bloque pas la livraison de l'application.

Éco-responsabilité : les images sont construites une seule fois par version, puis téléchargées par les machines qui en ont besoin, au lieu d'être reconstruites à chaque installation. L'image `ml` n'est refaite que si le code change (le cache Docker garde la couche de torch).

## 3. Fichiers de configuration

| Fichier | Rôle |
|---|---|
| `.github/workflows/cd.yml` | Description de la chaîne. GitHub le détecte grâce à son emplacement imposé |
| `Dockerfile` | Recette des images (cibles `app` et `ml`) |
| `docker/mlflow/Dockerfile` | Recette de l'image MLflow |
| `docker-compose.prod.yml` | Démarre les services avec les images publiées (déploiement) |

Tous ces fichiers sont versionnés avec les sources sur le dépôt GitHub distant du projet.

## 4. Déclencheurs

| Événement | Effet |
|---|---|
| Une exécution du workflow `CI` se termine sur la branche `main` | La chaîne se lance, mais ses jobs ne démarrent que si la CI a réussi |
| Lancement manuel (onglet Actions, workflow CD, bouton Run workflow) | La chaîne se lance sans attendre la CI. Utile pour la tester |
| Push ou pull request sur une autre branche | Rien ne se passe : seule la CI se lance |

Comme la branche `main` n'accepte que des pull requests dont la CI est verte, chaque fusion sur `main` produit une nouvelle version.

Remarque : GitHub ne tient compte d'un workflow déclenché par `workflow_run` que si son fichier est présent sur la branche principale. Le premier essai réel a donc lieu à la fusion de `cd.yml` dans `main`, et le bouton de lancement manuel n'apparaît qu'à partir de ce moment.

## 5. Étapes de la chaîne

Le travail est réparti en trois jobs qui s'exécutent l'un après l'autre.

### Job `packaging` (images légères)

| N° | Étape | Description |
|---|---|---|
| 1 | Récupérer le code | Télécharge le commit exact validé par la CI |
| 2 | Préparer les noms des images | Construit `ghcr.io/<propriétaire>/spectralab-app` et `.../spectralab-mlflow`, en minuscules (exigence de Docker) |
| 3 | Construire l'image de l'application | `docker build --target app`, avec un label qui relie l'image au dépôt |
| 4 | Construire l'image de MLflow | `docker build ./docker/mlflow` |
| 5 | Tester l'image de l'application | Démarre l'image et attend la réponse de Streamlit sur `/_stcore/health` (60 secondes au plus) |
| 6 | Tester l'image de MLflow | Même principe, sur `/health` |
| 7 | Se connecter à GHCR | Utilise le jeton automatique de GitHub |
| 8 | Publier les images | Envoie chaque image avec le numéro de version (par exemple `build-12`) et `latest` |

Ce job reçoit le droit `packages: write`, nécessaire pour envoyer des images dans GHCR. Si une étape échoue, le job s'arrête : rien n'est publié et aucune release n'est créée.

### Job `packaging-ml` (image du worker et de l'API)

Il démarre après `packaging`. Ses étapes : récupérer le code, préparer le nom de l'image, libérer de la place disque sur la machine GitHub, construire la cible `ml`, vérifier que `torch`, `anomalib`, `mlflow` et `fastapi` s'importent, se connecter, publier.

Ce job est configuré avec `continue-on-error` : s'il échoue (manque de place ou de temps sur la machine GitHub), la livraison continue quand même, et la release précise le résultat. Dans ce cas, l'image `ml` se construit sur le serveur avec `docker compose up -d --build`, comme avant. Lors de la première exécution réelle, ce job a réussi en 12 min 22 s : l'image `ml` tient sur la machine GitHub gratuite.

### Job `livraison`

Il ne s'exécute que si le job `packaging` a réussi. Il crée une release GitHub dont le nom est le numéro de version, rattachée au commit validé, avec la liste des images publiées et les modifications depuis la version précédente (générées par GitHub). Il reçoit le droit `contents: write`, nécessaire pour créer une release.

La livraison choisie est une release et non une pull request : elle donne un point de repère daté et permanent pour chaque version, ce qui sert directement au retour arrière. La toute première release liste toutes les pull requests fusionnées depuis le début du dépôt ; les suivantes ne listent que les changements depuis la version précédente.

## 6. Installation et configuration de la chaîne

Aucun secret n'est à créer. À faire :

1. Ajouter `cd.yml` au dépôt et le fusionner dans `main` par une pull request. Si la branche de travail est `dev`, la fusion de `dev` dans `main` déclenche la première exécution.
2. **Première publication de chaque image.** Lors de la première exécution réelle (17/12/2026), GHCR a refusé l'écriture (`error from registry: denied`) au premier envoi des images `spectralab-app` et `spectralab-mlflow` : le paquet est créé, mais le dépôt n'y a pas encore accès en écriture. Corriger pour chaque paquet : onglet Packages du profil, ouvrir le paquet, Package settings, section Manage Actions access, Add Repository, choisir le dépôt, rôle Write. Puis relancer la chaîne. Ce réglage n'est à faire qu'une fois par image.
3. Si le refus persiste, ouvrir Settings, Actions, General, Workflow permissions et choisir « Read and write permissions ». Le workflow demande déjà lui-même les droits utiles job par job : ce réglage n'est utile que si le dépôt impose une limite plus stricte.
4. Après la première publication, ouvrir l'onglet Packages du profil GitHub, puis chaque paquet (`spectralab-app`, `spectralab-mlflow`, `spectralab-ml`) :
    - vérifier qu'il est relié au dépôt (c'est le rôle du label ajouté à la construction) ; sinon, utiliser « Connect repository » ;
    - vérifier sa visibilité dans Package settings. Une image privée demande une connexion pour être téléchargée ; une image publique non. Passer en public (Change visibility) seulement après accord du tuteur.

Les images contiennent le même code que le dépôt GitHub. Les données (datasets, base MongoDB, entraînements) et le fichier `.env` n'y sont jamais, car `.dockerignore` les exclut.

## 7. Procédure de test de la chaîne

Avant de compter sur la chaîne, tester les images à la main.

Test des images en local (sans GitHub), sur une machine avec Docker :

```
docker build --target app -t spectralab-app-test .
docker run -d --name test-app -p 8502:8501 spectralab-app-test
curl http://localhost:8502/_stcore/health
docker stop test-app && docker rm test-app
```

La réponse attendue est `ok`. Le port 8502 évite un conflit avec une application déjà démarrée sur le port 8501.

Test de la chaîne sur GitHub, après la fusion de `cd.yml` dans `main` :

1. Observer l'onglet **Actions**, workflow **CD**, qui démarre à la suite de la CI. Pour un nouvel essai : bouton **Run workflow** sur la branche `main`.
2. Attendre la fin des trois jobs.
3. Vérifier dans l'onglet **Packages** que les images portent le nouveau numéro de version.
4. Vérifier dans l'onglet **Releases** que la release existe.

Test de la condition de livraison : dans une branche de test, introduire volontairement une erreur dans le job `packaging` (par exemple changer le port testé de l'étape « Tester l'image de l'application »), lancer la chaîne à la main sur cette branche et vérifier que le job `livraison` n'est pas exécuté et qu'aucune release n'apparaît. Supprimer ensuite la branche de test.

### Résultats observés le 17/12/2026

| Exécution | Déclenchement | Résultat |
|---|---|---|
| n°1 | Automatique, à la fusion de `dev` dans `main`, après la CI | `packaging` en échec à la publication (`denied`, droits du paquet) ; `packaging-ml` et `livraison` non exécutés ; aucune release créée |
| n°2 | Manuel (Run workflow), après correction des droits des paquets | Succès en 15 min 2 s : `packaging` 2 min 18 s, `packaging-ml` 12 min 22 s, `livraison` 5 s ; trois paquets publiés ; release `build-2` créée |

L'exécution n°1 montre que le déclenchement automatique fonctionne et que la livraison ne s'exécute pas quand le packaging échoue, sans avoir besoin de provoquer une erreur exprès. Les captures d'écran de ces deux exécutions peuvent servir de preuve dans le rapport.

## 8. Consulter le résultat

1. Onglet **Actions** du dépôt, workflow **CD**, puis l'exécution voulue.
2. Les trois jobs affichent leur état ; chaque étape donne ses messages détaillés.
3. Onglet **Releases** : une release par version, avec les images publiées.
4. Onglet **Packages** du profil GitHub : la liste des versions de chaque image.

## 9. Si je devais déployer : procédure d'installation et de retour arrière

Cette procédure vaut pour n'importe quelle machine avec Docker et Docker Compose (serveur de l'école, serveur d'un autre laboratoire, machine d'un cloud public). Elle n'a pas besoin du code source complet : trois fichiers suffisent.

### Installation

1. Copier sur la machine : `docker-compose.yml`, `docker-compose.prod.yml` et `.env.example` (renommé `.env`).
2. Compléter le `.env` (voir `README.md`) : chemins des datasets, clé `JWT_SECRET`, nom de la base MongoDB. Ajouter `REGISTRE_IMAGES` (par exemple `ghcr.io/identifiant_github`, en minuscules) et, pour choisir une version, `IMAGE_TAG` (par exemple `build-12`).
3. Si les images sont privées, se connecter une fois à GHCR avec un jeton personnel GitHub qui a le droit `read:packages` : `echo "LE_JETON" | docker login ghcr.io -u identifiant_github --password-stdin`
4. Télécharger les images : `docker compose -f docker-compose.yml -f docker-compose.prod.yml pull`
5. Démarrer : `docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --no-build`
6. Vérifier : `docker compose ps` doit montrer tous les services démarrés (les services avec test de santé passent à `healthy`).
7. Au premier démarrage, créer le compte administrateur : `docker compose exec streamlit python scripts/init_admin.py`

### Mise à jour vers une nouvelle version

Mettre le nouveau numéro dans `IMAGE_TAG` (ou laisser `latest`), puis refaire les étapes 4 et 5. Ne pas le faire pendant un entraînement : le worker serait relancé et le calcul interrompu.

### Retour arrière

1. Dans l'onglet Releases (ou dans la liste des versions du paquet), relever le numéro de la dernière version qui fonctionnait.
2. Mettre ce numéro dans `IMAGE_TAG`.
3. Refaire les étapes 4 et 5 de l'installation.

Les données ne sont pas touchées par un changement de version : elles sont dans des volumes et des dossiers montés (`mongo_data`, `entrainements/`, `suivi_patching/`, datasets), pas dans les images. Ne jamais utiliser `docker compose down -v`, qui supprime la base de données.

## 10. Essai en pré-production sur le serveur de l'école (non réalisé)

La chaîne s'arrête à la livraison, et son test automatique est le test de fumée du job `packaging`. Un essai sur le serveur de l'école, où le code est déjà développé, serait possible. Il demanderait de séparer clairement cet essai de l'environnement de développement :

| Point | Pourquoi | Ce qu'il faudrait faire |
|---|---|---|
| Dossier séparé | Ne pas mélanger le code de travail et les images livrées | Un dossier qui ne contient que les fichiers de la section 9, jamais le dossier de développement |
| Noms des containers | `docker-compose.yml` fixe les noms (`spectralab_mongo`, etc.) : une deuxième pile entrerait en conflit | Une copie du compose avec d'autres noms |
| Ports | 8501, 5000, 8000 et 27017 sont déjà utilisés par l'environnement de développement | Choisir d'autres ports dans la copie |
| Base de données | Ne jamais toucher à la vraie base | Un nom de projet Docker différent (`docker compose -p spectralab_test`) crée un volume Mongo distinct, vide ; recréer un administrateur de test |
| Dossiers `entrainements/` et `suivi_patching/` | Ils contiennent la base MLflow et le suivi des vrais jobs | Un autre `DONNEES_APP_PATH`, vide |
| Datasets | Gros et partagés | Les monter en lecture seule (comme le fait déjà l'API) |
| GPU | Le worker réserve les GPU : un second worker gênerait un vrai entraînement | Ne pas démarrer le worker de test, ou le faire hors des périodes d'entraînement |
| Accès | L'essai ne doit pas être ouvert à tous | Garder les ports limités au serveur (`127.0.0.1`) et utiliser la redirection de port |

Le résultat de l'essai (ce qui a fonctionné, les écarts avec la production) serait noté dans ce document.

## 11. Évolution de l'application

Un déploiement n'est jamais définitif. Chaque modification fusionnée dans `main` produit une nouvelle version, publiée automatiquement. Une personne qui reprend le projet suit ce chemin :

1. modifier le code dans une branche, ouvrir une pull request ;
2. la CI vérifie le code ;
3. à la fusion dans `main`, la CD publie les nouvelles images et crée la release ;
4. mettre à jour les machines avec la procédure de la section 9.

Points d'attention :

- Les données vivent hors des images. Mettre à jour l'application ne les efface pas.
- Un changement de structure dans MongoDB (nouveaux champs obligatoires, renommage) doit rester lisible avec les anciennes données, ou être accompagné d'une procédure de migration, sinon le retour arrière devient impossible.
- Les versions de `torch`, `anomalib` et `mlflow` doivent rester identiques dans `requirements-ml.txt`, `requirements-ci-ml.txt` et `docker/mlflow/Dockerfile`.

## 12. Reprise du projet

Le dépôt est sur le compte GitHub personnel de la personne qui a développé le projet. Les images sont donc publiées sous `ghcr.io/<son identifiant>/`, et les releases sont dans ce dépôt. Aucun secret ni jeton personnel n'est utilisé par la chaîne : il n'y a rien à transmettre, ni rien à révoquer à ce titre.

Pour reprendre le projet :

1. **Obtenir le dépôt.** Le plus propre est de le transférer vers une organisation du laboratoire (Settings, General, Danger Zone, Transfer). À défaut, créer un fork. Dans les deux cas, vérifier que les GitHub Actions sont activées.
2. **Relancer la chaîne.** Lancer le workflow CD à la main (Run workflow), ou fusionner une modification dans `main`. Les noms d'images sont calculés à partir du propriétaire du dépôt : les nouvelles versions sont publiées sous le nom du nouveau propriétaire, sans modifier `cd.yml`.
3. **Mettre à jour les machines.** Remplacer `REGISTRE_IMAGES` dans le `.env` par le nouveau propriétaire (`ghcr.io/nouvel_identifiant`).
4. **Vérifier les paquets.** Contrôler dans l'onglet Packages la visibilité des images et les personnes qui peuvent les administrer (Package settings, Manage access).
5. **Jeton de téléchargement.** Si les images sont privées, chaque machine qui les télécharge utilise un jeton personnel GitHub (droit `read:packages`). Ce jeton appartient à une personne : le révoquer quand elle quitte le projet, et en créer un nouveau.

Les anciennes images restent sous le compte de l'ancien propriétaire. Je n'ai pas vérifié comment GitHub traite les paquets et les secrets lors d'un transfert de dépôt : à contrôler après le transfert.

## 13. Résolution des problèmes courants

| Symptôme | Cause probable | Solution |
|---|---|---|
| La chaîne ne se lance pas après la CI | `cd.yml` n'est pas encore dans `main`, ou le nom du workflow `CI` a changé | Fusionner `cd.yml` dans `main` ; vérifier `name: CI` dans `ci.yml` |
| `error from registry: denied` à la publication, après l'envoi des couches | Premier envoi d'un nouveau paquet : le dépôt n'a pas encore accès en écriture au paquet | Package settings du paquet, Manage Actions access, Add Repository, rôle Write (section 6, étape 2), puis relancer |
| `denied` ou `permission_denied` qui persiste | Droits d'écriture des workflows limités par le dépôt | Settings, Actions, General, Workflow permissions : « Read and write permissions » |
| Le test de l'image de l'application échoue | Streamlit ne démarre pas dans l'image | Lire les logs affichés par l'étape, reproduire en local (section 7) |
| Le job `packaging-ml` échoue (`no space left on device`, ou dépassement de durée) | Image trop lourde pour la machine GitHub | Normal et sans conséquence sur la livraison ; construire l'image sur le serveur |
| Le job `livraison` échoue (`Resource not accessible by integration`) | Droit d'écriture refusé | Settings, Actions, General, Workflow permissions : « Read and write permissions » |
| `release already exists` | Le numéro de version existe déjà (relance d'une même exécution) | Lancer une nouvelle exécution, qui reçoit un nouveau numéro |
| `unauthorized` ou `denied` au téléchargement d'une image sur une machine | Image privée, machine non connectée à GHCR | Se connecter avec un jeton personnel `read:packages` (section 9, étape 3), ou passer l'image en public |
| `REGISTRE_IMAGES manquant dans .env` au déploiement | Variable absente du `.env` de la machine | L'ajouter (section 9) |

## 14. Limites connues

- L'image `ml` utilise CUDA : elle est lourde. Elle a été construite et publiée en 12 min 22 s sur la machine GitHub gratuite le 17/12/2026, mais cela peut cesser de fonctionner si les dépendances grossissent. Le job `packaging-ml` est prévu pour échouer sans bloquer la livraison.
- Chaque nouveau paquet demande de donner l'accès au dépôt lors de son premier envoi (section 6, étape 2).
- Aucun déploiement automatique : l'installation d'une version reste une action manuelle.
- Le numéro de version est un compteur (`build-12`), pas un numéro sémantique (1.2.0).
- Les images sont attachées au compte personnel qui possède le dépôt (section 12). La visibilité par défaut des paquets, les quotas de stockage et de transfert et le comportement lors d'un transfert de dépôt sont à vérifier dans la documentation de GitHub.
- Les images ne sont pas analysées pour des failles de sécurité (seules les dépendances Python le sont, dans la CI).

## 15. Accessibilité du document

Ce document est rédigé en Markdown avec une hiérarchie de titres, des tableaux simples (une ligne d'en-tête, pas de cellules fusionnées) et aucune information transmise par la couleur seule. Il ne contient pas d'image. Il peut être converti en HTML ou en PDF balisé.