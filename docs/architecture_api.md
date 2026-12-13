# Architecture de l'API d'inférence HSI

Document d'architecture de l'API (dossier `api/`) : rôle, composants, routes, schémas, flux, authentification et autorisation. Mis à jour le 13/12/2026.

## 1. Rôle de l'API

L'API met le modèle de détection d'anomalies (entraîné sur des images hyperspectrales, enregistré dans MLflow) à disposition de l'application Streamlit. Elle fait deux choses :

1. **Évaluer un modèle** : calculer le seuil de décision (sur le CSV val) puis les métriques du test (sur le CSV test), sur le processeur.
2. **Analyser un cube entier** : découper un cube en patches, calculer les scores, comparer au seuil et produire une carte des zones anormales.

Les calculs sont longs (de 4 à 12 minutes sur le processeur). L'API ne les fait donc pas pendant la requête : elle les lance dans un processus à part, répond tout de suite (202), et l'état est lu par Streamlit.

## 2. Vue d'ensemble

```mermaid
flowchart LR
    N[Navigateur de l'utilisateur] -->|HTTP, port 8501| S[Streamlit]
    S -->|HTTP + jeton JWT, réseau Docker, api:8000| A[API FastAPI]
    A -->|lance| P[Processus de calcul<br/>evaluer_mlflow.py<br/>inference_cube.py]
    A -->|jobs| M[(MongoDB)]
    S -->|lit l'état des jobs, comptes| M
    A -->|lit modèles, seuil, figures| F[(MLflow)]
    P -->|lit modèle, écrit résultats| F
    P -->|status.json, scores.csv, carte.png| D[(Dossier entrainements/)]
    S -->|lit status.json| D
    P -->|lecture seule| DS[(Datasets)]
    A -->|lecture seule| DS
```

| Composant | Rôle |
|---|---|
| Streamlit | Interface. Connecte l'utilisateur (MongoDB, bcrypt), fabrique les jetons, appelle l'API. Seul client de l'API. |
| API FastAPI | Vérifie le jeton et les droits, valide les demandes, lance et arrête les calculs. Un seul processus uvicorn. |
| Processus de calcul | Script lancé par l'API, sans GPU (`CUDA_VISIBLE_DEVICES` vide). Écrit sa progression dans `status.json`. |
| Worker | Hors de l'API : patching et entraînement (GPU). Il ne fait plus aucun calcul d'évaluation ni d'inférence. |
| MongoDB | Comptes (dont `datasets_access`) et collection `jobs` (état de chaque calcul). |
| MLflow | Modèles, paramètres, tags (`utilisateur`, `dataset`), seuil, métriques et figures. |
| Dossier `entrainements/` | Suivi et résultats des calculs (écriture par l'API). Les datasets sont montés en lecture seule. |

Réseau : l'API écoute sur le port 8000 du conteneur ; Streamlit l'appelle par le réseau Docker (`http://api:8000`). Le port est publié seulement sur `127.0.0.1` du serveur (pour consulter `/docs`), jamais vers l'extérieur.

Organisation du code :

| Fichier | Contenu |
|---|---|
| `api/main.py` | Création de l'application, description, enregistrement des routes. Au démarrage : marque les calculs restés "en cours" comme interrompus. |
| `api/auth.py` | Fabrication (`creer_token`) et vérification (`utilisateur_courant`) du jeton. |
| `api/routers/` | `sante.py`, `evaluation.py`, `inference_cube.py` : les routes et la traduction des erreurs en codes HTTP. |
| `api/schemas/` | Les formats des demandes (`DemandeEvaluation`, `DemandeCube`). |
| `api/crud/modeles.py` | Les règles d'accès (propriétaire, dataset, cube) et les appels à MLflow. |
| `api/calculs.py` | Lancement, surveillance et arrêt des processus de calcul, verrou "un seul calcul à la fois". |
| `modules/api_client.py` | Côté Streamlit : un jeton neuf à chaque appel, messages d'erreur prêts à afficher. |

## 3. Authentification

### Principe

L'API n'a pas de page de connexion. L'utilisateur se connecte sur Streamlit (nom et mot de passe vérifiés dans MongoDB avec bcrypt). Pour chaque appel à l'API, Streamlit fabrique un jeton JWT :

- contenu : `sub` (nom de l'utilisateur) et `exp` (expiration, 15 minutes) ;
- signature : HS256 avec la clé secrète `JWT_SECRET` (fichier `.env`), la même pour Streamlit et l'API ;
- transport : en-tête `Authorization: Bearer <jeton>`, du serveur Streamlit vers l'API. Le navigateur ne voit jamais le jeton.

L'API vérifie la signature et la date, puis lit le nom de l'utilisateur. Réponses : 401 si le jeton est absent, invalide ou expiré ; une erreur de configuration si `JWT_SECRET` manque.

### Pourquoi pas de route POST /auth/token

Une route de ce type sert à échanger un nom et un mot de passe contre un jeton. Elle n'a pas été créée pour ces raisons :

- **Streamlit authentifie déjà l'utilisateur.** Une route `/auth/token` obligerait l'API à refaire la même chose : lire les comptes dans MongoDB, vérifier les mots de passe, gérer les échecs répétés. Ce serait une deuxième copie de la logique de connexion.
- **Aucun autre client n'appelle l'API.** Le navigateur ne la contacte pas et le port n'est pas ouvert vers l'extérieur. Le seul client est le serveur Streamlit, qui est de confiance et partage la clé secrète.
- **Moins de surface d'attaque.** Sans route de connexion, l'API ne reçoit jamais de mot de passe et n'a rien à protéger contre les essais répétés.
- **Rien à stocker ni à renouveler.** Un jeton neuf à chaque appel n'expire jamais en cours d'usage, et la session Streamlit n'a pas à garder de jeton.

Contrepartie assumée : l'API fait entièrement confiance à Streamlit. Quiconque connaît `JWT_SECRET` peut fabriquer un jeton au nom de n'importe quel utilisateur. La clé doit donc rester secrète, être longue et n'exister que dans le `.env` du serveur.

Cette décision est à revoir si l'API doit être appelée par autre chose que Streamlit (scripts, application mobile, autre service) ou être exposée au réseau. Il faudrait alors une vraie route de connexion (`POST /auth/token`, flux OAuth2 mot de passe de FastAPI), la limitation des essais et idéalement un rôle dans le jeton.

## 4. Autorisation : qui a le droit à quoi

L'API ne connaît pas les rôles de l'application (administrateur ou utilisateur) : le jeton ne contient que le nom. Les rôles servent à Streamlit pour protéger ses pages. L'API applique des règles liées au **propriétaire du modèle** et aux **datasets autorisés**.

### Règles

| Règle | Où elle est appliquée | Détail |
|---|---|---|
| R1. Jeton valide | Toutes les routes sauf `/health` | Sinon 401. |
| R2. Propriétaire du modèle | Toutes les routes d'évaluation et de cube | Le tag MLflow `utilisateur` du run doit être égal au nom du jeton. Sinon 403 (aussi pour un run sans ce tag). Un run inexistant donne 404. L'administrateur n'a pas de droit supplémentaire. |
| R3. Dataset autorisé et complet | Routes du cube (liste et lancement), lancement du seuil et du test | Le dataset demandé doit être dans les datasets de l'utilisateur : ceux de sa liste `datasets_access` (MongoDB) dont l'état est Complet. L'utilisateur envoie un nom, jamais un chemin ; le chemin est retrouvé dans cette liste. Sinon 403. |
| R4. Cube existant | Lancement d'une analyse de cube | Le nom du cube doit figurer dans la liste des cubes du dataset et du split demandés. Sinon 404. |
| R5. Dataset des calculs | Seuil et test | L'utilisateur ne donne pas de dataset : il est lu dans les paramètres du run. Au lancement, ce dataset doit toujours être autorisé et complet pour l'utilisateur (R3). Sinon 403, aussi pour un run sans dataset. |
| R6. Un seul calcul à la fois | Lancement du seuil, du test, d'un cube | Verrou global à toute l'API : sinon 409. |
| R7. Seuil calculé | Lancement d'un cube | Un modèle sans seuil enregistré est refusé (422). |
| R8. Validation des valeurs | Schémas Pydantic | Étape, split, fraction, noms de cube et de dataset (pas de `..`, pas de `/` dans un nom de cube). Sinon 422. |

### Matrice des droits

| Route | Sans jeton | Utilisateur connecté | Propriétaire du modèle | Dataset autorisé requis |
|---|---|---|---|---|
| GET /health | oui | oui | non requis | non |
| GET /evaluation/{run_id} | non | non | oui | non |
| POST /evaluation/{run_id}/{etape} | non | non | oui | oui (dataset du run) |
| POST /evaluation/{run_id}/{etape}/arreter | non | non | oui | non |
| GET /evaluation/{run_id}/figure/{etape} | non | non | oui | non |
| GET /inference/cube/{run_id}/cubes | non | non | oui | liste limitée aux datasets autorisés |
| POST /inference/cube/{run_id} | non | non | oui | oui |
| POST /inference/cube/{run_id}/arreter | non | non | oui | non |
| GET /inference/cube/{run_id}/carte | non | non | oui | non |

Un utilisateur peut donc : lire, lancer, arrêter et télécharger les résultats de ses propres modèles ; analyser avec un de ses modèles n'importe quel cube de ses datasets autorisés, y compris ceux d'un autre dataset que celui de l'entraînement (le nombre de bandes doit être identique, sinon le calcul s'arrête avec un message clair). Il ne peut pas : toucher au modèle d'un autre, lire un dataset non autorisé, ni lancer un calcul pendant qu'un autre tourne.

Limites connues de l'autorisation : l'arrêt d'un calcul et la lecture de la carte vérifient le modèle, pas le calcul lui-même ; comme un seul calcul tourne à la fois et que le dernier dossier est propre au modèle, le risque est faible. La carte lue est la dernière analyse faite avec ce modèle. Après un retrait d'accès à un dataset, le propriétaire du modèle peut encore lire les métriques, les figures et la carte (qui contient une image du cube) issues de calculs faits avant le retrait. Le droit est vérifié au lancement seulement : un calcul déjà en cours n'est pas arrêté.

## 5. Routes

Toutes les routes sauf `/health` demandent le jeton. Les réponses d'erreur ont la forme `{"detail": "message"}`. Les détails internes (chemins du serveur, erreurs MLflow) vont dans le journal de l'API et pas dans la réponse.

### Santé

| Route | Réponse |
|---|---|
| GET /health | 200 `{"statut": "ok", "gpu_disponible": true/false/null}` |

### Évaluation d'un modèle

| Route | Corps | Réponse | Erreurs |
|---|---|---|---|
| GET /evaluation/{run_id} | aucun | 200 `{"run_id", "seuil": {...} ou null, "test": {...} ou null}` | 401, 403, 404 |
| POST /evaluation/{run_id}/{etape} | facultatif : `DemandeEvaluation` | 202 `{"job_id", "run_id", "etape"}` | 401, 403, 404, 409, 422 |
| POST /evaluation/{run_id}/{etape}/arreter | aucun | 200 `{"run_id", "etape", "arret_demande": true}` | 401, 403, 404 (aucun calcul en cours) |
| GET /evaluation/{run_id}/figure/{etape} | aucun | 200 image PNG | 401, 403, 404 (calcul pas encore fait) |

`etape` vaut `seuil` ou `test`. Le seuil se calcule sur le CSV val, le test sur le CSV test avec ce seuil. Le champ `seuil` de la réponse contient le seuil, le F1, la précision, le rappel, l'AUC (val) et `seuil_degenere` ; le champ `test` contient accuracy, F1, précision, rappel, AUC, vp, fp, vn, fn, `seuil_utilise`, `fraction` et `nb_patches`.

### Analyse d'un cube

| Route | Corps | Réponse | Erreurs |
|---|---|---|---|
| GET /inference/cube/{run_id}/cubes | aucun | 200 `{"run_id", "datasets": [{"dataset", "modele", "cubes": [{"split", "nom_cube", "role"}]}]}` | 401, 403, 404, 422 |
| POST /inference/cube/{run_id} | `DemandeCube` | 202 `{"job_id", "run_id", "dataset", "split", "nom_cube"}` | 401, 403, 404, 409, 422 |
| POST /inference/cube/{run_id}/arreter | aucun | 200 `{"run_id", "arret_demande": true}` | 401, 403, 404 |
| GET /inference/cube/{run_id}/carte | aucun | 200 image PNG | 401, 403, 404 (aucun cube analysé) |

Dans la liste des cubes, `modele` vaut true pour le dataset d'entraînement du modèle, et `role` (`entrainement`, `validation` ou `test`) n'est donné que pour les cubes de ce dataset. L'état et le résultat d'une analyse ne passent pas par une route : Streamlit les lit dans MongoDB (collection `jobs`) et dans `status.json`.

## 6. Schémas des demandes

**DemandeEvaluation** (facultatif)

| Champ | Type | Règle |
|---|---|---|
| fraction_test | entier | de 1 à 100, 100 par défaut. Pour le test seulement. Doit être une fraction proposée par l'application (10, 20, 40, 60, 80, 100). |

**DemandeCube**

| Champ | Type | Règle |
|---|---|---|
| dataset | texte | 1 à 300 caractères, sans `..`. Nom tel que la liste des cubes le donne ; comparé aux datasets autorisés. |
| split | texte | `train`, `val` ou `test` (défaut `test`). |
| nom_cube | texte | 1 à 200 caractères : lettres, chiffres, `_`, `-`, `.`, espaces et parenthèses ; pas de `/`, pas de `..`. |

**État d'un calcul** (non renvoyé par l'API, lu par Streamlit dans `status.json`) : `state` (`starting`, `running`, `done`, `error`), `traites` et `total` pour la progression, et un dictionnaire `resultat` à la fin. Pour un cube : nombre de patches, nombre de patches anormaux, seuil, taille du cube, pixels non analysés, présence d'un masque, métriques (si masque) et durée.

## 7. Flux

### Lancer un calcul (seuil, test ou cube)

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant S as Streamlit
    participant A as API
    participant J as MongoDB (jobs)
    participant P as Processus de calcul
    U->>S: clique sur Lancer
    S->>A: POST + jeton neuf
    A->>A: jeton, propriétaire, dataset, valeurs
    A->>J: crée le job "en cours" (sous verrou : un seul calcul à la fois)
    A->>P: lance le script (sans GPU)
    A-->>S: 202 + job_id (réponse immédiate)
    loop toutes les 2 secondes
        A->>J: rafraîchit le job, vérifie la demande d'arrêt
    end
    loop pendant le calcul
        P->>P: écrit status.json (traités, total)
        S->>J: lit l'état du job
        S->>P: lit status.json (barre de progression)
    end
    P-->>A: fin du processus (code 0 ou erreur)
    A->>J: état final : termine, erreur ou annule
    S->>A: GET figure ou carte (PNG)
    A-->>S: image
    S-->>U: résultats, figure ou carte
```

Si l'API redémarre pendant un calcul, au démarrage elle marque ses calculs restés "en cours" comme interrompus. Le script peut alors continuer de son côté.

### Analyse d'un cube, étape par étape

1. Streamlit demande la liste des cubes (`GET .../cubes`) : l'API renvoie les cubes des datasets autorisés, avec le rôle des cubes du dataset du modèle.
2. L'utilisateur choisit un dataset et un cube. Streamlit vérifie que le format des patches est géré (sans recouvrement, une ligne par patch).
3. `POST /inference/cube/{run_id}` : l'API contrôle le jeton, le propriétaire, le seuil, le dataset autorisé et l'existence du cube, puis prend le verrou et lance `inference_cube.py` avec un dossier de calcul (`config.json`, `status.json`).
4. Le script vérifie le nombre de bandes (si le cube vient d'un autre dataset), lit le cube, le normalise comme à l'entraînement, le découpe en patches, calcule les scores avec le modèle MLflow, compare au seuil et dessine la carte.
5. Résultats dans `entrainements/inferences_cube/` : `scores.csv`, `carte.png`, `status.json`, `inference.log`. Rien n'est écrit dans MLflow.
6. Streamlit affiche la progression, puis le résultat et la carte (`GET .../carte`).

La carte superpose à la photo RGB : un remplissage bleu ciel pour les zones déclarées anormales, un contour jaune pour le masque annoté, des hachures grises pour les zones non analysées.

## 8. Calculs en arrière-plan

- **Un seul calcul à la fois**, tous types confondus (seuil, test, cube), garanti par un verrou dans l'API et par la création du job au même moment. Cela suppose un seul processus uvicorn.
- **États d'un job** : `en cours`, puis `termine`, `erreur`, `annule` (arrêt demandé) ou `interrompu` (l'API s'est arrêtée).
- **Arrêt** : l'utilisateur demande l'arrêt ; le fil de surveillance (vérification toutes les 2 secondes) arrête le processus (arrêt poli, puis forcé après 8 secondes).
- **Réglages** (`.env`) : `EVALUATION_NB_THREADS` (4 par défaut) et `EVALUATION_NB_WORKERS` (4 par défaut). Ils ne concernent que le service `api`.
- **Durées mesurées** : environ 12 minutes pour le seuil et pour le test (environ 9000 patches), 7 min 52 s pour un cube de 9000 patches dans le conteneur avec 4 threads.
- **Le worker** (patching, entraînement, GPU) ne traite plus aucun job d'évaluation : un ancien job d'évaluation resté dans sa file passerait en erreur ("Type de job inconnu").

## 9. Codes de réponse

| Code | Signification |
|---|---|
| 200 | Réponse normale. |
| 202 | Calcul accepté et lancé en arrière-plan. |
| 401 | Jeton absent, invalide ou expiré. |
| 403 | Modèle d'un autre utilisateur, ou dataset non autorisé. |
| 404 | Modèle, dataset, cube, figure ou carte introuvable, ou aucun calcul à arrêter. |
| 409 | Un calcul est déjà en cours. |
| 422 | Demande incorrecte (valeur refusée, modèle sans seuil, format non géré). |
| 500 | Erreur interne : Streamlit affiche "Erreur interne de l'API" sans détail. |

## 10. Points de vigilance (voir aussi decisions_api.md)

- Confiance totale accordée à Streamlit et à `JWT_SECRET` : clé longue, jamais dans le dépôt, vérifier sa longueur minimale.
- Pas de limitation du nombre de requêtes ni de CORS restreint : justifié tant que l'API reste sur le réseau Docker et sur `127.0.0.1`, à reprendre si elle est exposée.
- Pas de journal des requêtes ni d'alertes (exigence C11 non traitée côté API).
- Le fichier MLflow du modèle est chargé avec pickle : seuls des modèles produits par l'application doivent être chargés.
- Les dossiers de résultats des cubes ne sont jamais nettoyés (environ 1,5 Mo chacun).
