# Stratégie de test du modèle

Projet : application SpectraVision (LabISEN, imagerie hyperspectrale).
Compétence visée : C12, tests automatisés du modèle d'IA.
Dernière mise à jour : 16/12/2026.

## 1. Objectif

Ce document liste les cas testés automatiquement sur la chaîne du modèle (données, préparation, entrée et sortie du modèle, évaluation, validation), explique pourquoi ils ont été choisis et indique ce qui n'est pas testé, avec la raison.

Le but est qu'une modification du code qui casse la chaîne soit détectée à chaque push par la chaîne d'intégration continue (voir `docs/ci.md`), avant d'atteindre le serveur d'entraînement.

## 2. Principes retenus

| Principe | Conséquence |
|---|---|
| Peu de tests, ciblés et faciles à expliquer | Un test par risque important, pas de test pour atteindre un chiffre de couverture |
| Un test = un risque que l'on sait expliquer | Tri du 16/12 : les tests en doublon, les variantes de cas et les tests d'affichage ont été supprimés ; il reste environ 370 tests au lieu de 680 |
| Un test de cas normal et un test de cas d'erreur courant par étape | Par exemple : le patching réussit, et un cube plus petit que la fenêtre donne une erreur claire |
| Aucun GPU, aucun fichier `.env`, aucun vrai dataset | Les tests fabriquent un mini dataset artificiel dans un dossier temporaire, supprimé à la fin |
| Mêmes versions de bibliothèques que sur le serveur | Le job `tests-modele` installe torch, anomalib, lightning et mlflow aux versions de `requirements-ml.txt`, en version CPU |
| On teste les bords du modèle, pas son entraînement | L'entraînement est facultatif dans la compétence : on vérifie ce qui entre dans le modèle (les patches) et ce qui en sort (les scores) |

## 3. Cas à tester

Chaque ligne indique la partie visée, le périmètre, l'outil et le critère de réussite. Tous les tests utilisent `pytest`.

| N° | Étape de la chaîne | Partie visée et périmètre | Critère de réussite | Type de test | Fichier de test |
|---|---|---|---|---|---|
| 1 | Règles de validation des datasets | `modules/datasets/stats.py` : arborescence Train, Test et Val, un cube = un `.bil` et un `.hdr`, masque et photo RGB présents, détection de l'ancienne structure | Chaque règle détecte le problème (fichier manquant, split vide ou absent) et le dataset conforme est déclaré « Complet » | Unitaire | `tests/datasets/test_stats.py` |
| 2 | Dépôt d'un dataset | `modules/datasets/upload.py` : envoi d'une archive zip | Les fichiers sont écrits au bon endroit ; un zip dangereux ou une coupure sont refusés proprement | Unitaire | `tests/datasets/test_upload.py` |
| 3 | Choix du format de patching | `modules/versions_patching.py` et lecture d'un format saisi par l'utilisateur | Les versions déjà préparées sont bien listées ; un format plus grand que les cubes est signalé comme erreur ; un nom de format invalide est refusé | Unitaire | `tests/datasets/test_versions_patching.py`, `tests/datasets/test_format_personnalise.py` |
| 4 | Préparation des données : patching | `modules/apprentissage/patching/data_utils.py` : découpage des cubes HSI et RGB, fichiers de patches, CSV du dataloader, fichier de suivi | Sur un cube de 8 lignes et 10 colonnes, le format `w4_h5_sl4_sc5` donne 4 patches de la bonne taille, avec le bon label pour chacun ; les fichiers et les 5 CSV de fractions existent ; un cube plus petit que la fenêtre donne l'erreur « Aucun patch produit », notée dans le suivi | Unitaire (sur de vrais petits fichiers) | `tests/patching/test_data_utils.py` |
| 5 | Lancement et suivi des jobs | `modules/jobs.py`, `gestion_entrainement.py`, `worker.py` avec des processus factices | Un job est mis en file, démarré, suivi, annulé ou noté en erreur selon le cas ; les droits sur le dataset sont vérifiés | Unitaire, et intégration pour le déroulement complet (lancement, file, worker, suivi) | `tests/jobs/` |
| 6 | Entrée du modèle | `modules/apprentissage/entrainement/dataloader_patches.py` : lecture d'un patch du disque et préparation pour le modèle | Un patch devient une image `(3, bandes, colonnes)` en `float32`, avec des valeurs entre 0 et 1 ; un patch dont toutes les valeurs sont égales ne provoque pas de division par zéro | Unitaire (sur un vrai petit modèle) | `tests/modele/test_entree_sortie_modele.py` |
| 7 | Sortie du modèle | Modèle FastFlow construit avec les hyperparamètres du projet (sans entraînement), alimenté par les images de l'étape 6 | Pour 5 images, la sortie est un score par image (forme `(5, 1)`), tous finis (ni NaN ni infini) | Unitaire (sur un vrai petit modèle) | `tests/modele/test_entree_sortie_modele.py` |
| 8 | Calcul du seuil | `evaluation/seuil.py` et l'étape « seuil » de `evaluer_mlflow.py` | Le seuil donne le meilleur F1 ; un seuil qui déclare tout anormal est signalé ; l'erreur est notée si le calcul échoue | Unitaire | `tests/evaluation/test_seuil.py`, `tests/evaluation/test_evaluer_mlflow.py` |
| 9 | Calcul des métriques | `evaluation/metriques.py` et l'étape « test » de `evaluer_mlflow.py` | Accuracy, F1 et AUC sont exacts sur des cas calculés à la main et identiques à scikit-learn quand il est installé ; une seule classe présente est refusée | Unitaire | `tests/evaluation/test_metriques.py`, `tests/evaluation/test_evaluer_mlflow.py` |
| 10 | Validation du modèle | `evaluation/validation.py` : règle d'acceptation du modèle | Un modèle qui sépare bien (AUC de 1) est accepté ; un modèle sans pouvoir de séparation (AUC de 0,5) est refusé avec un message clair ; le minimum exact est accepté, une valeur juste en dessous ou absente est refusée | Unitaire | `tests/evaluation/test_validation.py` |
| 11 | Comptes et gestion des accès | `modules/comptes/` : connexion, rôles, sessions, création et suppression de comptes, import CSV | Un identifiant faux ou un compte en attente est refusé ; un rôle insuffisant est refusé ; un faux cookie ou une session expirée ne connecte pas ; le dernier administrateur ne peut pas être supprimé ; un fichier CSV invalide est signalé ligne par ligne | Unitaire, et intégration pour l'import CSV complet | `tests/comptes/` |
| 12 | Droits d'accès aux datasets et aux modèles | `api/` et `modules/` : jeton, propriétaire du modèle, datasets autorisés, lancement des jobs | Sans jeton ou avec un jeton falsifié, expiré ou faux : refus (401) ; un modèle ou un dataset d'un autre utilisateur est refusé (403) ; un chemin hors du dossier autorisé est refusé ; une erreur ne dévoile aucun détail interne | Unitaire (routes de l'API, calculs simulés) | `tests/inference_api/`, `tests/jobs/test_lancement_et_suivi.py`, `tests/datasets/test_exploration_dataset.py`, `tests/evaluation/test_scores.py` |
| 13 | API d'inférence et calculs (C9) | `api/` : les 10 routes (`/`, `/health`, 4 routes d'évaluation, 4 routes d'analyse de cube) et `modules/apprentissage/gestion_*` : lancement, arrêt et suivi d'un calcul | Un seul calcul à la fois ; un calcul interrompu par un redémarrage est noté ; une demande invalide est refusée avant tout lancement | Unitaire (routes de l'API, calculs simulés) | `tests/inference_api/`, `tests/jobs/` |
| 14 | Monitoring | `modules/monitoring.py` : alertes sur les échecs, les durées, les erreurs de l'API et le taux d'anomalies | Chaque alerte se déclenche au-delà de son seuil et pas en dessous ; un arrêt demandé par l'utilisateur n'est pas compté comme un échec | Unitaire | `tests/monitoring/` |
| 15 | Intégration de l'application et de l'API (C10) | `modules/api_client.py` appelant la vraie application `api/` (sans serveur ni réseau) | Chaque fonction du client utilisée par l'application (lire et lancer une évaluation, l'arrêter, lire sa figure, lister les cubes, lancer et arrêter une analyse de cube, lire sa carte, vérifier `/health`) atteint la bonne route et comprend la réponse ; un jeton signé avec une autre clé est refusé avec un message clair ; un refus de l'API (403) devient un message affichable | Intégration | `tests/inference_api/test_integration_client_api.py` |

Définition utilisée : un test est **unitaire** quand il vérifie une seule fonction ou un seul module (le reste est simulé : base MongoDB factice, calculs lourds remplacés). Il est **d'intégration** quand il fait travailler ensemble plusieurs parties réelles du projet (le client de l'application et l'API, le worker et un vrai script, la lecture puis l'écriture d'un import CSV). Les tests d'intégration sont marqués `@pytest.mark.integration` :

```bash
python -m pytest -m integration          # seulement les tests d'intégration
python -m pytest -m "not integration"    # seulement les tests unitaires
```

## 4. Règle d'acceptation d'un modèle

Un modèle est accepté si son AUC sur le jeu de test est d'au moins **0,80**. L'AUC mesure la capacité du modèle à donner un score plus haut aux patches anormaux qu'aux patches normaux : 1,0 signifie une séparation parfaite, 0,5 signifie aucun pouvoir de séparation (hasard).

Le minimum de 0,80 est un point de départ : le modèle de référence du projet obtient environ 0,93 sur le test, ce qui laisse une marge. La valeur est une constante unique (`AUC_MINIMALE` dans `validation.py`) et peut être ajustée avec le tuteur.

La règle n'est pas appliquée sur le mini dataset des tests. Après une époque sur des données artificielles, l'AUC ne signifie rien. La règle est testée avec des scores choisis, et sera appliquée à un vrai modèle par la livraison continue du modèle (compétence C13).

## 5. Ce qui n'est pas testé, et pourquoi

| Élément | Raison |
|---|---|
| Pages et composants Streamlit (`pages/`, `ui/`) | Ce sont des éléments d'interface : les tests d'affichage cassent à chaque changement de texte et ne protègent pas un risque métier. Le droit d'accès aux pages est contrôlé par `require_role` (`modules/comptes/auth.py`), qui est testé |
| Mise en forme des résultats (libellés, légendes, pourcentages, couleurs de la carte d'un cube) | Même raison : l'affichage est vérifié à l'œil |
| Figures de l'évaluation (`figures.py`) | Le rendu est vérifié à l'œil ; un test ne contrôlerait que l'absence d'erreur |
| Calcul de l'inférence sur un cube (`inference_cube.py`) | Hors du périmètre du modèle décidé pour C12. Elle a été validée de bout en bout avec le script `valider_cube.py` (scores identiques à ceux du test MLflow). Les droits d'accès, le lancement et l'arrêt du calcul sont testés (lignes 12 et 13) |
| Entraînement du modèle (`fastflow_mlflow.py`) | Facultatif dans la compétence. Il dure des heures sur GPU et son résultat est suivi dans MLflow ; la CI vérifie ce qui entre dans le modèle et ce qui en sort |
| Qualité d'un modèle sur les vrais datasets | Il faut un GPU et les datasets du serveur, absents de la CI. Elle est mesurée sur le serveur et suivie dans MLflow |
| Performance et charge | Non demandées par la compétence ; l'entraînement réel dure des heures |

## 6. Environnement de test

Les tests s'exécutent sans GPU, sans fichier `.env`, sans serveur MongoDB ni MLflow, et sans les datasets du serveur :

- MongoDB est remplacé par `mongomock`, une base factice en mémoire ;
- les datasets sont de petits fichiers fabriqués dans un dossier temporaire (fixture `tmp_path` de pytest) ;
- le modèle de test est construit avec `pre_trained=False` : aucun poids n'est téléchargé, les tests ne dépendent pas du réseau.

La chaîne d'intégration continue exécute deux jobs de tests, décrits dans `docs/ci.md` :

| Job | Dépendances | Tests exécutés |
|---|---|---|
| `tests` | `requirements-dev.txt` (sans torch) | Tous les tests qui n'ont pas besoin de torch ; les tests du modèle sont ignorés |
| `tests-modele` | `requirements-ci-ml.txt` (torch en version CPU, anomalib, lightning, mlflow) | Toute la suite, dont le patching et l'entrée et la sortie du modèle |

Un test qui a besoin de torch commence par `pytest.importorskip("torch")` : il s'ignore tout seul quand torch n'est pas installé, et il s'exécute dès qu'il l'est. Les deux jobs doivent être réussis pour fusionner dans `main`.

## 7. Exécution et couverture

Lancer toute la suite (avec les dépendances de `requirements-ci-ml.txt` pour inclure le modèle) :

```
python -m pytest -q --cov=modules --cov-report=term
```

Lancer un seul fichier, avec le détail de chaque test et sa durée :

```
python -m pytest -v --durations=0 tests/modele/test_entree_sortie_modele.py
```

La couverture est mesurée par `pytest-cov` sur le dossier `modules/`. L'objectif est de rester **au moins à 70 %**. Après le tri du 16/12/2026, elle est de 63 % sur le job `tests` (sans torch, mesurée en local). Le job `tests-modele` ajoute le patching (environ 250 lignes), ce qui doit la ramener juste au-dessus de 70 % : le chiffre exact est à relever dans la CI. Elle était d'environ 80 % avant le tri et de 51 % à la première mise en place de la CI : la baisse vient des tests d'affichage et des variantes supprimés, pas de risques laissés sans test. Le rapport est téléchargeable à chaque exécution de la CI.

La couverture est un indicateur de suivi, pas le but : elle ne dit pas si les bons cas sont testés, c'est le rôle du tableau de la section 3. Les fichiers d'entraînement (`fastflow_mlflow.py`, `hsi_datamodule.py`) ne sont pas exécutés par les tests, volontairement.

## 8. Limites connues et évolutions

- L'entraînement n'est pas testé automatiquement : un bug dans le script (par exemple un mauvais réglage du matériel, déjà rencontré sur processeur) ne serait détecté que lors d'un entraînement réel. Un test de fumée sur un mini dataset peut être ajouté si la livraison continue du modèle (compétence C13) lance un entraînement dans la CI.
- Le modèle testé est construit directement, pas rechargé depuis MLflow. Le chargement du modèle enregistré est vérifié à la main sur le serveur (script `valider_cube.py`).
- Le patching, l'entrée et la sortie du modèle sont testés séparément. Aucun test ne les enchaîne : si leur format d'échange changeait des deux côtés de façon incompatible, seul un essai sur le serveur le montrerait.
- La cohérence des dimensions entre le masque et le cube n'est pas vérifiée par les règles de validation des datasets. Un contrôle pourrait être ajouté dans `stats.py` si le besoin apparaît.
- Le patching RGB refuse un masque de mauvaise taille ; le patching HSI ne le contrôle pas.
- La règle d'acceptation du modèle (`validation.py`) n'est pas encore appelée par une chaîne automatique. Elle le sera par le workflow de livraison continue du modèle (compétence C13).
- Les tests n'essaient pas les poids pré-entraînés du backbone (`pre_trained=True`), qui exigent un téléchargement.

## 9. Accessibilité du document

Ce document est rédigé en Markdown avec une hiérarchie de titres, des tableaux simples (une ligne d'en-tête, pas de cellules fusionnées) et aucune information transmise par la couleur seule. Il ne contient pas d'image. Il peut être converti en HTML ou en PDF balisé.