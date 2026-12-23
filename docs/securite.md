# Sécurité de l'application SpectraLab.AI

Document de sécurité de l'application (compétence C17) : référentiel retenu, mesures en place pour chaque risque du Top 10 de l'OWASP, limites connues et décisions à valider. Mis à jour le 23/12/2026.

## Sommaire

1. Objectif et périmètre
2. Référentiel retenu
3. Le Top 10 de l'OWASP appliqué à l'application
4. Détail des mesures
5. Limites connues et décisions à valider
6. Vérifier les mesures
7. Accessibilité du document

## 1. Objectif et périmètre

Ce document décrit comment l'application protège ses comptes, ses datasets et ses calculs. Il couvre :

- l'application Streamlit (pages, comptes, sessions, envoi de datasets) ;
- l'API d'inférence (détaillée dans `docs/architecture_api.md`, sections 3 et 4) ;
- la base MongoDB, MLflow et les containers Docker ;
- les chaînes de test et de livraison (`docs/ci.md`, `docs/cd.md`, `docs/cd_modele.md`).

Il ne couvre pas la sécurité du serveur lui-même (comptes du serveur, pare-feu, sauvegardes du système), gérée par l'école.

## 2. Référentiel retenu

Le référentiel est le **Top 10 de l'OWASP, édition 2025** (publiée en novembre 2025). C'est une liste de risques, pas une norme à cocher : le référentiel de la compétence demande d'appliquer ses préconisations « quand nécessaire ». Pour chaque risque, le tableau de la section 3 indique donc soit les mesures en place, soit la raison pour laquelle une mesure n'est pas retenue.

Pour l'API, le Top 10 de l'OWASP consacré aux API est aussi suivi (voir `docs/architecture_api.md`). Pour le mot de passe, la recommandation de la CNIL est citée en section 5.

## 3. Le Top 10 de l'OWASP appliqué à l'application

| Risque (OWASP 2025) | Mesures en place | Limites et décisions |
|---|---|---|
| A01 Contrôle d'accès défaillant | Chaque page vérifie le rôle (`require_role`). Les modules métier revérifient le droit sur le dataset (`verifier_acces_dataset`) au lancement d'un entraînement, d'un patching, d'un seuil, d'un test ou d'une analyse. L'API applique les règles R1 à R8 (jeton, propriétaire du modèle, dataset autorisé). Le suivi d'entraînement est séparé par utilisateur. Un administrateur ne peut pas supprimer son propre compte ni le dernier compte admin. | Le worker ne revérifie pas le droit pour un job déjà en file. Après un retrait d'accès, le propriétaire d'un modèle lit encore ses métriques et la dernière carte (choix documenté dans `docs/architecture_api.md`). |
| A02 Mauvaise configuration de sécurité | Les traces d'erreur ne sont pas affichées à l'utilisateur (`showErrorDetails = "none"`). Les ports de MongoDB, de MLflow et de l'API sont publiés seulement sur `127.0.0.1` du serveur. L'API n'autorise aucune origine extérieure (pas de CORS). Les secrets sont dans le `.env`, exclu de Git et des images Docker. Docker fonctionne en mode rootless. | MongoDB et MLflow n'ont pas de mot de passe : seul le réseau limite l'accès, et les comptes du serveur y accèdent encore. |
| A03 Défaillances de la chaîne logicielle | Le job `securite` de la CI (`pip-audit`) cherche les failles connues dans les dépendances. Les secrets sont cherchés avant chaque commit et dans la CI (`detect-secrets`). Les images sont construites par la CI puis publiées par la chaîne de livraison. | Une faille est ignorée volontairement : CVE-2026-137940 (voir section 5). `requirements-ml.txt` n'est pas audité. Toutes les versions ne sont pas figées (par exemple Streamlit, FastAPI, Pillow), et il n'y a pas de fichier de verrouillage avec empreintes. |
| A04 Défaillances cryptographiques | Mots de passe stockés hachés avec bcrypt. Jeton de session aléatoire de 256 bits, dont seule l'empreinte (SHA-256) est enregistrée. Jeton de l'API signé (JWT), valable 15 minutes, avec une clé d'au moins 32 caractères. | L'application est servie en HTTP (port 8501) : le chiffrement du trafic dépend d'un proxy HTTPS à placer devant, non fourni. Le cookie de session n'a donc pas l'attribut `Secure`. |
| A05 Injection | Les valeurs saisies sont toujours des textes simples, utilisées comme valeurs dans les requêtes MongoDB (jamais pour construire une requête). Les demandes de l'API sont validées par des schémas Pydantic stricts. Les noms de dataset et d'utilisateur suivent un motif (lettres, chiffres, `-`, `_`). Les chemins sont contrôlés (protection contre `..` et contre la sortie du dossier des datasets). Le HTML inséré dans les pages ne contient que du texte fixe, des mesures de la machine ou du texte échappé (`escape`). | Contrôle fait par lecture du code et par recherche des usages de `unsafe_allow_html`, sans outil d'analyse automatique (voir section 5). |
| A06 Conception non sécurisée | Séparation des couches (`pages/` et `ui/` pour l'interface, `modules/` pour la logique, API séparée pour l'inférence). Un seul calcul à la fois dans l'API. L'API lit les datasets en lecture seule. Un entraînement par utilisateur à la fois. Un utilisateur envoie un nom de dataset, jamais un chemin. | Pas de modélisation formelle des menaces. |
| A07 Défaillances d'authentification | Blocage de 15 minutes après 5 échecs sur un même identifiant. Message d'erreur identique pour un identifiant inconnu et un mauvais mot de passe. Session de 8 heures, supprimée à la déconnexion et à chaque changement de mot de passe. Comptes en attente refusés. Mot de passe limité à 72 octets (limite de bcrypt). | Pas de longueur minimale ni de règle de complexité des mots de passe, pas de double authentification (voir section 5). |
| A08 Défaillances d'intégrité des logiciels et des données | Le modèle n'est chargé que depuis le registre MLflow interne, jamais depuis un fichier fourni par un utilisateur. Un modèle n'est accepté dans la chaîne de livraison que s'il atteint l'AUC minimale. Les archives envoyées sont vérifiées avant extraction. | Les modèles sont enregistrés au format `pickle` : charger un modèle exécute du code. Ce n'est acceptable que parce que le registre MLflow n'est pas accessible aux utilisateurs de l'application. |
| A09 Défaillances de journalisation et d'alerte | Journal de sécurité (collection `journal_securite`, 180 jours) : connexions réussies, échouées ou bloquées, création, modification et suppression de comptes, mots de passe définis, imports CSV. Journal des requêtes de l'API (collection `journal_api`, 30 jours). Page Reporting : onglet Sécurité, alertes, tableau de bord. Aucun mot de passe ni jeton n'est noté. | Les alertes ne sont vues que si un administrateur ouvre la page : aucun courriel n'est envoyé. Les déconnexions ne sont pas notées. |
| A10 Mauvaise gestion des conditions exceptionnelles | Les erreurs d'API, de base et de disque sont interceptées et traduites en messages clairs, sans détail interne. Un échec du journal n'empêche jamais une connexion. Un envoi de dataset interrompu, abîmé ou chiffré est nettoyé (aucun dossier à moitié écrit). Les calculs restés « en cours » après un arrêt de l'API sont marqués interrompus au redémarrage. | Pas de test systématique de pannes (par exemple MongoDB arrêté pendant l'usage). |

## 4. Détail des mesures

### Comptes et connexion

- **Mots de passe** : hachés avec bcrypt (`modules/comptes/users.py`). La longueur maximale est de 72 octets (un caractère accentué compte pour 2) : au-delà, bcrypt refuse le mot de passe. La saisie d'un mot de passe plus long est refusée avec un message ; à la connexion, seuls les 72 premiers octets sont comparés.
- **Blocage** (`modules/comptes/tentatives.py`) : après 5 échecs sur un même identifiant, la connexion est refusée pendant 15 minutes, même avec le bon mot de passe. Un identifiant inconnu est compté de la même façon, pour ne pas révéler quels comptes existent. Une connexion réussie remet le compteur à zéro. Le blocage a un inconvénient connu : quelqu'un peut bloquer le compte d'un autre pendant 15 minutes. L'OWASP demande de limiter les échecs sans créer de déni de service ; une durée courte limite ce risque.
- **Session** (`modules/comptes/sessions.py`) : un jeton aléatoire est gardé dans un cookie de session (`SameSite=Strict`). La base ne contient que son empreinte. La session expire au bout de 8 heures. Elle est supprimée à la déconnexion, et toutes les sessions d'un compte sont fermées quand son mot de passe change (sauf celle de l'administrateur qui le change).
- **Comptes en attente** : un compte créé par import CSV n'a pas de mot de passe et ne peut pas se connecter.

### Droits d'accès

Deux rôles existent : `admin` (comptes, reporting) et `user` (datasets, apprentissage, inférence). Les pages d'un rôle sont refusées à l'autre. Le droit sur un dataset est lu en base à chaque chargement, pas gardé en session : un retrait d'accès s'applique tout de suite. La matrice des droits de l'API est dans `docs/architecture_api.md`, section 4.

### Journal de sécurité

Chaque ligne contient la date, le type d'événement, l'auteur et le compte concerné. Pour une connexion échouée, l'auteur est l'identifiant saisi, coupé à 50 caractères. Les lignes de plus de 180 jours sont effacées par MongoDB. L'onglet Sécurité de la page Reporting affiche le nombre d'échecs des dernières 24 heures et les 50 derniers événements, en tableau de texte.

### Envoi de datasets

L'envoi par l'application est prévu pour de petits jeux de données. Les gros datasets sont déposés directement sur le serveur, puis l'administrateur donne l'accès. Les contrôles se font avant toute écriture sur le disque :

| Contrôle | Valeur |
|---|---|
| Taille de l'archive envoyée | 2 Go au maximum (`maxUploadSize` dans `.streamlit/config.toml`) |
| Taille une fois décompressée | 10 Go au maximum |
| Nombre de fichiers | 2000 au maximum |
| Place disponible sur le serveur | taille décompressée plus 10 % |
| Chemins dans l'archive | aucun chemin absolu ni remontant (`..`), protection « zip slip » |
| Nom du dataset | lettres, chiffres, `-` et `_` |
| Archive chiffrée ou abîmée | refusée, dossier partiel supprimé |
| Dataset existant | jamais écrasé |

Les tailles viennent de l'archive. Si elles sont falsifiées, l'extraction échoue (le module `zipfile` ne lit jamais plus que la taille annoncée) et le dossier est supprimé. La limite de 2 Go vient de la mémoire : Streamlit garde le fichier envoyé en mémoire vive pendant son traitement, une limite plus haute risquerait de faire tomber l'application.

### Secrets

Aucun secret n'est dans le dépôt : le `.env` est exclu de Git (`.gitignore`) et des images Docker (`.dockerignore`). `detect-secrets` bloque un commit qui contient un secret (`pre-commit`) et la CI refait la vérification (job `secrets`). La clé du jeton de l'API (`JWT_SECRET`) doit faire au moins 32 caractères : une clé plus courte, absente ou égale à la valeur d'exemple est refusée par l'API.

### Dépendances

Le job `securite` de la CI compare les versions de `requirements.txt`, `requirements-api.txt` et `requirements-dev.txt` à la base publique des failles. Il n'est volontairement pas obligatoire pour fusionner dans `main` : une nouvelle faille publiée peut le faire échouer sans que le code ait changé.

## 5. Limites connues et décisions à valider

| Sujet | Situation | À faire ou à décider |
|---|---|---|
| Politique de mot de passe | Aucune longueur minimale : un mot de passe d'un caractère est accepté. | À définir avec le tuteur. Repère : avec une restriction d'accès après échecs (c'est le cas ici), la CNIL demande au minimum 8 caractères de 3 types différents. |
| HTTPS | L'application est servie en HTTP. | Placer un proxy HTTPS devant Streamlit pour un usage hors réseau de confiance. |
| Cookie de session | Écrit par du JavaScript : pas d'attribut `HttpOnly` ni `Secure`. | Limite du fonctionnement de Streamlit. Le risque est réduit par la durée de 8 heures et par `SameSite=Strict`. |
| MongoDB et MLflow | Pas de mot de passe. Accessibles aux comptes du serveur. | Ajouter une authentification si le serveur est partagé avec des personnes extérieures au projet. |
| Modèles au format `pickle` | Charger un modèle exécute du code. | Garder le registre MLflow inaccessible aux utilisateurs ; ne jamais charger un modèle venant d'ailleurs. |
| Droit non revérifié par le worker | Un job déjà en file part même si l'accès a été retiré entre temps. | À corriger si le cas devient fréquent. |
| Faille ignorée : CVE-2026-137940 | Pillow 13.0.0, fonction `ImageMath` (dépassement d'entier), signalée le 23/12/2026. Aucune version corrigée n'est publiée et le code n'utilise pas `ImageMath`. L'exception est dans `ci.yml`. | Retirer l'exception dès qu'un correctif existe (voir `docs/ci.md`). |
| Dépendances de `requirements-ml.txt` | Non auditées par la CI (index PyTorch particulier). | Les auditer à la main de temps en temps. |
| Versions non figées | Certaines dépendances n'ont pas de version fixe. | Figer les versions dans un fichier de verrouillage si le projet est repris. |
| Pas d'analyse automatique du code | `bandit` n'est pas utilisé (voir `docs/ci.md`, section 2). | Contrôle fait par lecture du code. |
| Alertes de sécurité | Elles ne sont vues que dans la page Reporting. | Ajouter un envoi de courriel si le besoin apparaît. |
| Import CSV de comptes | Aucune limite de taille propre, au-delà de la limite générale d'envoi. | Acceptable : la fonction est réservée aux administrateurs. |

## 6. Vérifier les mesures

Les tests automatiques couvrent les mesures de code :

- connexion, blocage, sessions et changement de mot de passe : `tests/comptes/` ;
- envoi de datasets (limites, archives chiffrées ou abîmées, taille falsifiée) : `tests/datasets/test_upload.py` ;
- journal de sécurité : `tests/monitoring/test_journal_securite.py` ;
- droits et erreurs de l'API : `tests/inference_api/`.

Pour les lancer : `python -m pytest -q`.

Contrôles à faire à la main avant une livraison :

1. Se tromper 5 fois de mot de passe sur un compte de test : le message de blocage apparaît, puis l'événement est visible dans Reporting, onglet Sécurité.
2. Changer le mot de passe d'un compte de test connecté dans un autre navigateur : il doit être déconnecté.
3. Envoyer une archive protégée par un mot de passe : elle est refusée, sans dossier créé sur le serveur.
4. Vérifier que le job `securite` de la CI est vert, et si l'exception de la section 5 peut être retirée.

## 7. Accessibilité du document

Ce document est rédigé en Markdown avec une hiérarchie de titres, des tableaux simples (une ligne d'en-tête, pas de cellules fusionnées) et aucune information transmise par la couleur seule. Il ne contient pas d'image. Il peut être converti en HTML ou en PDF balisé.