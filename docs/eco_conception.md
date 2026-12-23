# Éco-conception de l'application SpectraLab.AI

Document d'éco-conception (compétence C17) : démarche, référentiels, mesures déjà en place, limites et mesures à réaliser. Mis à jour le 23/12/2026.

## Sommaire

1. Objectif et démarche
2. Référentiels
3. Où se trouve l'impact de l'application
4. Mesures en place
5. Limites et améliorations possibles
6. Mesurer les pages avec EcoIndex
7. Conclusion
8. Accessibilité du document

## 1. Objectif et démarche

L'éco-conception cherche à réduire l'impact environnemental d'un service numérique : énergie consommée par les calculs et les serveurs, stockage, transferts réseau et usure des appareils des utilisateurs.

SpectraLab.AI est une application interne, utilisée par un petit nombre de personnes, hébergée sur le serveur de l'école. Sa consommation vient surtout de deux choses : les **calculs** (patching et entraînement sur GPU, évaluation et inférence sur processeur) et le **stockage** des datasets d'imagerie hyperspectrale (un dataset peut peser plusieurs dizaines de Go). Les pages web elles-mêmes pèsent peu dans le bilan.

La démarche est donc proportionnée : les efforts portent d'abord sur ce qui consomme le plus (éviter les calculs inutiles, partager les GPU, ne pas dupliquer les données), puis sur les pages et sur les outils de développement.

## 2. Référentiels

| Référentiel | Usage dans ce projet |
|---|---|
| RGESN, référentiel général de l'écoconception des services numériques, version 2024 (Arcep et Arcom, avec l'ADEME) | Grille de lecture : les mesures du paragraphe 4 sont rangées par thème (calcul, données, interface, construction et livraison). |
| EcoIndex et GreenIT-Analysis (association GreenIT) | Mesure d'une page web : nombre d'éléments de la page, nombre de requêtes et poids transféré. Voir le paragraphe 6. |
| Bonnes pratiques d'éco-conception web du Collectif Conception Numérique Responsable | Vérifiées par l'extension GreenIT-Analysis. |

Le RGESN propose 78 critères sous forme de questions. Une déclaration d'écoconception est demandée pour se prévaloir de son application : ce document **s'en inspire** mais ne prétend pas que l'application est conforme au RGESN.

## 3. Où se trouve l'impact de l'application

| Poste | Source d'impact | Importance |
|---|---|---|
| Calcul | Entraînement et patching sur GPU, évaluation et analyse de cubes sur processeur | Forte |
| Stockage | Datasets, patches générés (`hsi_data_patching`), modèles et checkpoints MLflow | Forte |
| Réseau | Envoi d'archives de datasets par l'application | Moyenne (limitée à 2 Go) |
| Serveurs applicatifs | Containers Streamlit, API, worker, MongoDB, MLflow | Moyenne |
| Chaîne de développement | CI, construction et publication des images Docker | Moyenne |
| Pages web | Poids, requêtes, rafraîchissements automatiques | Faible |

## 4. Mesures en place

### Calcul

| Mesure | Où | Effet |
|---|---|---|
| Un seul entraînement par GPU, un seul entraînement par utilisateur à la fois, nombre total d'entraînements limité (`WORKER_MAX_ENTRAINEMENTS`) | `worker.py`, README | Les GPU, partagés entre les utilisateurs, ne tournent pas à vide ni en surcharge. |
| L'interface propose le GPU le moins chargé et signale ceux qui sont occupés | page Apprentissage, étape 4 | Évite de lancer un calcul sur un GPU déjà saturé. |
| L'API d'inférence tourne sur processeur, sans GPU (`CUDA_VISIBLE_DEVICES` vide) | `docker-compose.yml` | Les GPU restent libres pour l'entraînement. |
| Un seul calcul à la fois dans l'API, avec threads et processus réglables (`EVALUATION_NB_THREADS`, `EVALUATION_NB_WORKERS`) | `api/calculs.py`, `.env` | La charge du processeur reste maîtrisée. |
| Le patching n'est fait que pour les splits qui ne sont pas déjà patchés avec le format demandé | `modules/versions_patching.py` | Aucun recalcul des patches déjà produits. |
| Un modèle n'est livré que s'il atteint l'AUC minimale | `docs/cd_modele.md`, `modules/apprentissage/evaluation/validation.py` | Évite de diffuser, et donc de recalculer, un modèle inutilisable. |
| La chaîne de livraison du modèle utilise un mini entraînement sur processeur, avec des données artificielles | `.github/workflows/model-cd.yml` | Aucun entraînement complet à chaque modification du code. |

### Données et stockage

| Mesure | Où | Effet |
|---|---|---|
| Les datasets sont lus directement sur le disque du serveur, sans copie ni transfert réseau. L'API les monte en lecture seule. | `docker-compose.yml`, `modules/datasets/chemins.py` | Pas de duplication des données volumineuses. |
| Les gros datasets sont déposés directement sur le serveur ; l'envoi par l'application est limité à 2 Go (10 Go décompressés, 2000 fichiers) | `.streamlit/config.toml`, `modules/datasets/upload.py` | Évite les transferts très lourds et la saturation de la mémoire. |
| Les données techniques sont effacées automatiquement : sessions après 8 heures, échecs de connexion après 15 minutes, journal de l'API après 30 jours, journal de sécurité après 180 jours | `modules/comptes/sessions.py`, `modules/comptes/tentatives.py`, `modules/journal_api.py`, `modules/journal_securite.py` | Le stockage ne grossit pas sans fin ; on ne garde que ce qui est utile. |
| Un dataset déjà présent n'est jamais écrasé ; un envoi interrompu est supprimé | `modules/datasets/upload.py` | Aucun reste inutile sur le disque. |

### Lectures et interface

| Mesure | Où | Effet |
|---|---|---|
| Les lectures sur le serveur sont gardées en mémoire (statistiques des datasets 5 minutes, autres lectures de la page Apprentissage 60 secondes, liste des cubes 60 secondes) | `pages/4b_gestion_bdd.py`, `ui/apprentissage/cache.py`, `ui/inference/analyse_cube.py` | Moins de lectures répétées du disque à chaque clic. |
| Les images de résultats (figures, carte du cube) ne sont redemandées à l'API qu'après un nouveau calcul | `ui/inference/` | Pas de transfert d'image inutile. |
| Les dossiers sont lus un niveau à la fois, jamais en parcours complet | `modules/datasets/exploration_dataset.py` | Reste rapide et léger sur de gros dossiers. |
| Les mises à jour automatiques ne rechargent qu'une partie de la page (fragment). Le suivi d'un calcul ne se rafraîchit que pendant le calcul. | `ui/` | Moins de calculs côté serveur et côté navigateur. |
| Aucun contenu ajouté qui consomme inutilement : pas de vidéo, d'animation, de lecture automatique, de police ou de script tiers (la police est celle du système) | `.streamlit/config.toml`, `ui/` | Pages légères. |
| Une seule image de logo (17 Ko) dans l'en-tête, gardée en mémoire | `ui/topnav.py` | Poids de page réduit. |
| Les données de l'interface sont affichées en texte et en tableaux simples | `pages/3c_reporting.py` | Léger pour le navigateur et accessible. |

### Construction et livraison

| Mesure | Où | Effet |
|---|---|---|
| Deux images Docker : une image légère pour l'application (sans torch) et une image pour le calcul. Le worker et l'API partagent la même image. | `Dockerfile`, `docker-compose.yml` | Moins d'espace disque, moins de téléchargements. |
| Les installations lourdes sont faites avant la copie du code ; images de base `slim`, `--no-cache-dir`, `.dockerignore` | `Dockerfile`, `.dockerignore` | Une modification du code ne reconstruit pas l'image en entier. |
| La CI garde en cache les paquets téléchargés ; le job principal n'installe pas torch ; le job du modèle utilise torch en version processeur, sans CUDA | `.github/workflows/ci.yml`, `requirements-ci-ml.txt` | Moins de temps de calcul et de transfert à chaque vérification. |
| Les images ne sont publiées que sur `main`, et aucun déploiement automatique n'est fait | `.github/workflows/cd.yml` | Pas de reconstruction inutile des grosses images. |
| L'application est hébergée sur le serveur existant de l'école, sans service supplémentaire | `docs/cd.md` | Pas de nouveau matériel ni de service cloud dédié. |

## 5. Limites et améliorations possibles

| Constat | Amélioration possible |
|---|---|
| Le suivi de l'entraînement de la page d'accueil se rafraîchit toutes les 5 secondes, même quand aucun entraînement n'est en cours (la page affiche alors « Aucun entraînement en cours »). Il en est de même pour les cartes GPU de l'étape 4 (toutes les 5 secondes) et pour la page Reporting (toutes les 30 secondes). | Arrêter le rafraîchissement quand rien ne tourne (comme c'est déjà fait pour le suivi de l'inférence et de l'entraînement dans l'étape 4), ou l'espacer. Pour les cartes GPU et le Reporting, ces rafraîchissements ont un intérêt (état réel des GPU, tableau de bord) : à garder si le rythme reste raisonnable. |
| La collection `jobs` de MongoDB n'est jamais purgée. | Ajouter une durée de conservation, comme pour les journaux. |
| Les modèles, checkpoints et figures de MLflow s'accumulent (plusieurs centaines de Mo, voir `.gitignore`), sans règle de nettoyage. | Définir une règle : suppression des entraînements en erreur ou arrêtés après un délai. |
| Les patches générés sont stockés dans le dataset (`hsi_data_patching`) pour chaque format essayé. | Proposer la suppression des formats non utilisés. |
| Les deux illustrations de la page Patching pèsent environ 350 Ko chacune. Le fichier `assets/isen_logo.jpg` (193 Ko) n'est plus utilisé mais reste dans le dépôt et dans les images Docker. | Compresser les illustrations ; supprimer le logo inutilisé. |
| La consommation d'énergie des entraînements n'est pas mesurée. | Utiliser un outil de mesure (par exemple CodeCarbon) sur quelques entraînements pour avoir un ordre de grandeur. |
| Le poids de base des pages est fixé par le framework Streamlit. | Non modifiable : seul le contenu ajouté par l'application peut être limité. |
| Les pages n'ont pas encore été mesurées avec EcoIndex. | Voir le paragraphe 6. |

## 6. Mesurer les pages avec EcoIndex

EcoIndex note une page en fonction de trois valeurs : le poids transféré, le nombre de requêtes et le nombre d'éléments de la page (taille du DOM).

**Procédure.** Installer l'extension GreenIT-Analysis dans le navigateur (Chrome ou Firefox). Se connecter à l'application, ouvrir la page à mesurer, ouvrir les outils de développement (touche F12), onglet GreenIT, puis lancer l'analyse. Noter les valeurs dans le tableau. Refaire l'analyse deux fois et garder la dernière : le premier chargement n'est pas représentatif, car le navigateur garde des fichiers en mémoire. Le site ecoindex.fr n'analyse que les pages publiques : il ne convient pas à l'application.

**Pages à mesurer** (à compléter avec les résultats) :

| Page | Éléments de la page | Requêtes | Poids transféré (Ko) | Note EcoIndex |
|---|---|---|---|---|
| Accueil | | | | |
| Connexion | | | | |
| Gestion des BDD | | | | |
| Apprentissage, étape 1 | | | | |
| Inférence | | | | |
| Reporting (administrateur) | | | | |

Interpréter les résultats avec prudence : le poids de base de Streamlit (son code JavaScript) est identique sur toutes les pages. Ce qui compte est la comparaison entre les pages, et le nombre d'éléments des pages les plus chargées (tableaux, arborescence des datasets, cartes de la page Gestion des BDD).

## 7. Conclusion

L'éco-conception de SpectraLab.AI repose sur trois choix : ne pas calculer ce qui l'est déjà (patching, évaluation, caches), partager les GPU plutôt que d'en multiplier, et garder les données volumineuses sur le serveur sans les copier. Les pages web, légères et sans contenu superflu, pèsent peu dans le bilan. Les principaux points à améliorer sont le rafraîchissement automatique permanent de deux pages, l'absence de purge des anciens entraînements et la mesure réelle des pages et des entraînements.

## 8. Accessibilité du document

Ce document est rédigé en Markdown avec une hiérarchie de titres, des tableaux simples (une ligne d'en-tête, pas de cellules fusionnées) et aucune information transmise par la couleur seule. Il ne contient pas d'image. Il peut être converti en HTML ou en PDF balisé.