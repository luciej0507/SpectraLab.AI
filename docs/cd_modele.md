# Documentation de la chaîne de livraison continue du modèle

Projet : application SpectraLab.AI (LabISEN, imagerie hyperspectrale).
Dernière mise à jour : 21/12/2026.

## 1. Objectif

La chaîne automatise les étapes qui mènent à un modèle livrable : test des données, test du modèle, entraînement, validation, packaging et déploiement dans le registre MLflow, puis publication. Si une étape échoue, les suivantes ne se lancent pas : un modèle refusé n'est jamais livré.

**Limite principale.** La chaîne tourne sur une machine GitHub, sans GPU et sans accès au serveur de l'école. Elle entraîne donc un mini modèle sur des données artificielles. Ce modèle sert à vérifier que le code du projet permet toujours de fabriquer, valider et livrer un modèle. Il ne détecte pas de vraies anomalies.

## 2. Choix et justification

| Choix | Raison |
|---|---|
| GitHub Actions | Déjà utilisé pour la CI et la livraison de l'application, aucun outil à installer |
| Mini entraînement sur processeur | Les machines GitHub gratuites n'ont pas de GPU |
| Données artificielles | Les datasets restent sur le serveur, et la chaîne est reproductible |
| Pas de runner sur le serveur de l'école | Le dépôt est public : du code extérieur pourrait s'exécuter sur le serveur |
| MLflow temporaire (fichier SQLite) | La chaîne ne modifie jamais le MLflow du serveur |
| Backbone non pré-entraîné (`resnet18`) | Aucun poids à télécharger, entraînement plus simple à reproduire |
| Release GitHub `modele-N` | Garde une trace versionnée de chaque modèle livré |

## 3. Fichiers

| Fichier | Rôle |
|---|---|
| `.github/workflows/model-cd.yml` | Description de la chaîne (jobs, étapes, déclencheurs) |
| `scripts/chaine_modele.py` | Les étapes : données, patching, entraînement, évaluation, validation, paquet |
| `scripts/creer_mini_dataset.py` | Fabrique les cubes artificiels |
| `requirements-ci-ml.txt` | Dépendances, avec torch en version processeur |
| `modules/apprentissage/evaluation/validation.py` | Règle d'acceptation (AUC d'au moins 0,80) |

Le code de patching, d'entraînement et d'évaluation est celui de l'application, utilisé sans modification.

## 4. Déclencheurs

| Événement | Effet |
|---|---|
| Changement sur `main` dans le code du modèle (liste ci-dessous) | La chaîne se lance |
| Lancement manuel : onglet Actions, workflow « CD modele », bouton « Run workflow » | La chaîne se lance. L'AUC minimale peut être modifiée |
| Changement qui ne touche pas ces fichiers, ou push sur une autre branche | La chaîne ne se lance pas |

Fichiers surveillés : `modules/apprentissage/`, `modules/datasets/stats.py`, `modules/config.py`, `scripts/chaine_modele.py`, `scripts/creer_mini_dataset.py`, `requirements-ci-ml.txt` et `.github/workflows/model-cd.yml`.

La branche `main` n'accepte que des pull requests dont la CI est verte. Le code qui déclenche la chaîne a donc déjà passé la CI.

## 5. Étapes

Les trois jobs s'exécutent l'un après l'autre.

### Job `tests`

| Étape | Ce qui est vérifié |
|---|---|
| Tester les données | Conformité d'un dataset (`test_stats.py`) et patching (`tests/patching/`) |
| Tester le modèle | Entrée et sortie du modèle (`tests/modele/`) et règle de validation (`test_validation.py`) |

### Job `modele`

| Étape | Description | Arrêt de la chaîne si |
|---|---|---|
| Créer et vérifier le mini dataset | 5 cubes de 40 lignes, 64 colonnes et 32 bandes | le dataset n'est pas « Complet » |
| Préparer les patches | Format `w1_h32_sl1_sc32` | aucun patch n'est produit |
| Entraîner le mini modèle | FastFlow, 3 époques, patches normaux | l'entraînement échoue |
| Calculer le seuil et l'AUC | Seuil sur le split Val, métriques sur le split Test | le calcul échoue |
| Valider le modèle | L'AUC du test est comparée au minimum | l'AUC est inférieure au minimum |
| Préparer le paquet | Modèle et fiche réunis dans `modele.zip` | aucun modèle n'a l'alias « production » |

Quand le modèle est accepté, il reçoit l'alias `production` dans le registre MLflow temporaire. Le paquet est construit à partir de cet alias.

La fiche `fiche_modele.json` contient la date, le commit, l'AUC, le F1, le seuil, le format des patches et les hyperparamètres.

### Job `livraison`

Crée la release `modele-N` (N est le numéro d'exécution) avec `modele.zip` et `fiche_modele.json`.

## 6. Installation et configuration

1. Ajouter les fichiers de la section 3 au dépôt, puis les fusionner dans `main`.
2. Dans les réglages du dépôt, vérifier que GitHub Actions est activé.
3. Aucun secret ni jeton à créer : la release utilise le jeton automatique de GitHub.

Le bouton de lancement manuel n'apparaît que lorsque `model-cd.yml` est présent sur `main`.

Réglages modifiables :

| Réglage | Emplacement |
|---|---|
| AUC minimale par défaut | `validation.py` et `model-cd.yml` (les deux doivent rester identiques) |
| Hyperparamètres et format des patches | haut de `scripts/chaine_modele.py` |
| Taille des données artificielles | haut de `scripts/creer_mini_dataset.py` |

## 7. Tester la chaîne

### Sur son ordinateur

Depuis la racine du projet, avec les dépendances de `requirements-ci-ml.txt` :

```
python scripts/chaine_modele.py donnees --dossier travail
python scripts/chaine_modele.py patching --dossier travail
python scripts/chaine_modele.py entrainement --dossier travail
python scripts/chaine_modele.py evaluation --dossier travail
python scripts/chaine_modele.py validation --dossier travail
python scripts/chaine_modele.py paquet --dossier travail
```

Utiliser un dossier de travail neuf à chaque essai, et le supprimer ensuite (il ne doit pas être ajouté à Git).

### Sur GitHub

| Essai | Manipulation | Résultat attendu |
|---|---|---|
| Cas normal | Lancement manuel avec 0.80 | Les trois jobs réussissent, la release `modele-N` est créée |
| Modèle refusé | Lancement manuel avec 1.01 | L'étape « Valider le modèle » échoue, aucune release n'est créée |

## 8. Résultats observés

| Essai (21/12/2026, processeur à 2 cœurs, hors GitHub) | Résultat |
|---|---|
| Chaîne complète, trois exécutions | AUC du test de 1,00, modèle accepté |
| Durée des étapes de la chaîne | environ 2 minutes, dont 72 secondes d'entraînement |
| AUC minimale fixée à 1,01 | modèle refusé, code d'erreur 1 |
| Même modèle sans entraînement (4 essais) | AUC de 0,00 : il serait refusé |

### Sur GitHub Actions (21/12/2026)

| Exécution | Résultat |
|---|---|
| Déclenchée par un push sur `main` (commit `141c334`) | Succès en 4 min 54 s : `tests` 1 min 53 s, `modele` 2 min 30 s, `livraison` 10 s. Release `modele-1` créée avec `modele.zip` (17,4 Mo) et `fiche_modele.json` |
| Lancement manuel avec une AUC minimale de 1,01 | Étape « Valider le modèle » en échec (« Modèle refusé : AUC de 1.0000, inférieure au minimum de 1.01 »), job `livraison` non exécuté |

L'AUC ne peut pas dépasser 1 : exiger 1,01 force donc le refus, ce qui permet de vérifier que la validation bloque la livraison.

## 9. Utiliser le paquet

Le fichier `modele.zip` se télécharge depuis la release. Le modèle est enregistré au format `pickle`, qui peut exécuter du code à son chargement : ne charger que des paquets issus de ce dépôt.

## 10. Limites et évolutions

- Les données artificielles sont très faciles à séparer : une AUC de 1,00 ne dit rien de la qualité sur de vraies données.
- L'alias `production` est posé dans un MLflow effacé à la fin de l'exécution. La trace conservée est la release.
- La mise en production des vrais modèles du serveur n'est pas encore en place (évolution prévue ci-dessous).
- Avec un dépôt privé et un serveur dédié, un runner GitHub permettrait d'entraîner sur GPU avec un jeu de référence réel.

### Évolution prévue : mettre un modèle en production depuis l'application

Cette évolution n'est pas développée. Elle appliquerait la règle de la chaîne aux vrais modèles, sans commande à lancer sur le serveur.

1. L'utilisateur calcule le seuil puis le test de son modèle, comme aujourd'hui.
2. Il clique sur un bouton « Mettre en production ».
3. Streamlit appelle une nouvelle route de l'API, par exemple `POST /modeles/{run_id}/promotion`.
4. L'API vérifie que le modèle appartient à l'utilisateur et que celui-ci a toujours accès au dataset, puis applique `valider_modele` à `test_auc`.
5. Si le modèle est accepté, elle pose un alias dans le registre MLflow du serveur. Sinon, l'application affiche la raison du refus.

Points à décider avant de la développer :

- qui peut promouvoir : le propriétaire du modèle ou l'administrateur ;
- un alias par dataset (par exemple `production_avoine`), car tous les modèles sont des versions du même nom `fastflow_streamlit` et un alias ne désigne qu'une version à la fois.

## 11. Accessibilité

Document rédigé en Markdown : titres hiérarchisés, tableaux simples avec une ligne d'en-tête, aucune information donnée par la couleur seule et aucune image. GitHub l'affiche en HTML, lisible par un lecteur d'écran.