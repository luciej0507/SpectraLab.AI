# Monitoring du modèle et de l'API

Ce document s'adresse à l'équipe technique. Il décrit ce qui est suivi, comment l'interpréter, pourquoi ces choix ont été faits, et comment installer, utiliser et tester le monitoring. Mis à jour le 14/12/2026.

## Sommaire

1. Vue d'ensemble
2. Métriques suivies et interprétation
3. Alertes
4. Choix des outils et de l'affichage
5. Accessibilité
6. Installation et configuration
7. Utilisation
8. Tests et environnement de test
9. Données enregistrées et confidentialité
10. Limites connues

## 1. Vue d'ensemble

```mermaid
flowchart LR
    S[Application Streamlit] -->|requêtes| A[API]
    A -->|une ligne par requête| J[(MongoDB : journal_api)]
    A -->|état des calculs| C[(MongoDB : jobs)]
    P[Scripts de calcul] -->|résultats| F[Fichiers status.json]
    P -->|seuil, métriques, figures| M[(MLflow)]
    J --> R[Page Reporting]
    C --> R
    F --> R
    R -.->|lien| M
```

Description du schéma : l'application appelle l'API. L'API note chaque requête dans la collection `journal_api` et l'état de chaque calcul dans la collection `jobs`. Les scripts de calcul écrivent leurs résultats dans des fichiers `status.json`, et le seuil et les métriques des modèles dans MLflow. La page Reporting lit les deux collections et les fichiers. Elle propose un lien vers MLflow.

| Fichier | Rôle |
|---|---|
| `modules/journal_api.py` | Écrit le journal des requêtes. |
| `api/main.py` | Mesure chaque requête et demande son enregistrement. |
| `modules/monitoring.py` | Calcule les métriques et les alertes. Contient les seuils. |
| `pages/3c_reporting.py` | Affiche le tableau de bord (administrateur seulement). |

Le suivi a deux niveaux : **la page Reporting** donne la vue d'ensemble et les alertes, **MLflow** donne le détail d'un modèle (courbe de la loss, figures du seuil et du test).

## 2. Métriques suivies et interprétation

### Entraînement

| Métrique | Définition | Où la voir | Interprétation |
|---|---|---|---|
| Loss | Erreur que l'entraînement cherche à réduire, à chaque époque. | MLflow, accueil de l'utilisateur | Une loss qui baisse montre que le modèle apprend. Elle ne dit pas s'il détecte bien les anomalies, et ne se compare pas entre des réglages différents. |

### Évaluation d'un modèle

| Métrique | Définition | Interprétation |
|---|---|---|
| AUC | Capacité à donner un score plus élevé aux patches anormaux qu'aux normaux. De 0 à 1. | 1 : séparation parfaite. 0,5 : pas mieux que le hasard. Elle ne dépend pas du seuil. |
| F1 | Combine la précision (part des alertes justes) et le rappel (part des anomalies trouvées). De 0 à 1. | Dépend du seuil choisi. Il dépend aussi de la proportion d'anomalies : sur un test, un F1 faible avec une AUC élevée peut venir d'un seuil mal adapté ou d'anomalies très rares. |

Ces valeurs viennent du calcul du seuil (CSV val) et du test (CSV test). **Elles ne changent pas avec le temps** tant qu'on ne relance pas un calcul : elles ne détectent donc pas une dérive.

### Calculs

| Métrique | Définition | Interprétation |
|---|---|---|
| Durée | Temps entre le démarrage et la fin d'un calcul. | Elle dépend de la taille des données et de la charge du serveur, qui est partagé. Un entraînement long est normal. |
| Échecs | Calculs finis en erreur ou interrompus, parmi les 10 derniers calculs finis. | Un calcul arrêté par l'utilisateur ne compte pas. |

### API

| Métrique | Définition | Interprétation |
|---|---|---|
| Requêtes | Nombre de requêtes des 24 dernières heures. | L'application lit l'état des calculs directement dans MongoDB : ce nombre reste faible. |
| Pannes de l'API | Codes 500 et plus. | L'API est en panne ou a un défaut. |
| Demandes refusées | Codes 400 à 499. | L'API fonctionne et refuse la demande (jeton, droits, calcul déjà en cours). Ce n'est pas une panne. |
| Temps de réponse | Médiane et maximum, en millisecondes. | C'est le temps pour **répondre**, pas la durée d'un calcul (l'API répond avant la fin). Lister les cubes ou lire une image est normalement plus lent. |

### Espace disque

L'onglet « Espace disque » (page Reporting) indique la capacité, l'espace utilisé et l'espace libre du disque des datasets. Le détail, calculé à la demande et gardé une heure, donne la taille de chaque dataset (données d'origine et patches) et de chaque entraînement (dossier et fichiers MLflow). Il ne supprime rien, et la base MongoDB n'est pas comptée.

### Comportement du modèle

| Métrique | Définition | Interprétation |
|---|---|---|
| Taux de patches anormaux | Patches déclarés anormaux divisés par le nombre de patches du cube. | Un taux qui change **ne prouve pas** que le modèle se dégrade : le cube peut être différent (plus d'anomalies réelles, autre dataset, autre acquisition). |
| F1 et AUC d'un cube | Seulement si le cube a un masque annoté. | Ils aident à trancher : un taux élevé avec un bon F1 indique un cube réellement différent. Un F1 en baisse invite à regarder la carte : il peut venir d'erreurs du modèle ou d'un cube avec très peu d'anomalies. |

Un cube qui a servi à l'entraînement donne des résultats trop favorables. La page Reporting ne le signale pas.

## 3. Alertes

Les alertes sont des messages en haut de la page Reporting. Chacune se termine par une indication « À faire ».

| Alerte | Condition | Que faire |
|---|---|---|
| L'API ne répond pas | La route `/health` ne répond pas. | Vérifier le container : `docker compose ps` puis `docker compose logs api`. |
| Trop d'échecs | Plus de 2 échecs parmi les 10 derniers calculs finis. | Lire le journal du calcul en erreur et les journaux du worker ou de l'API. |
| Calcul trop long | Un des 10 derniers calculs de l'API dure ou a duré plus de 60 minutes. | Vérifier la charge du serveur et `EVALUATION_NB_THREADS`. |
| Erreurs de l'API | Plus de 5 % de pannes (codes 500 et plus) sur 24 heures, avec au moins 20 requêtes. | Lire `docker compose logs api`. |
| Taux d'anomalies inhabituel | Le dernier cube d'un modèle s'écarte de plus de 15 points de la médiane des précédents (3 au moins). | Comparer les cubes, regarder la carte et, s'il y a un masque, le F1. |

Les seuils sont des **valeurs de départ**, choisies sans historique d'utilisation. Repères : un calcul mesuré dure de 4 à 12 minutes, mais certains peuvent prendre plusieurs dizaines de minutes selon la quantité de données, d'où la limite de 60 minutes.

Chaque alerte indique la date du dernier cas et le détail des cas concernés. Elle disparaît 7 jours après ce cas (un calcul encore en cours reste signalé). Un administrateur peut la « Marquer comme lue » : elle est alors masquée pour tous les administrateurs (collection `alertes_lues`) et ne revient que si un nouveau cas se produit. L'alerte « L'API ne répond pas » ne peut pas être masquée.

## 4. Choix des outils et de l'affichage

### Outils

| Outil | Pourquoi | Alternative écartée |
|---|---|---|
| MongoDB | Déjà utilisée par l'application : aucun service à ajouter. | Fichier de journal : plus difficile à filtrer. |
| Streamlit | L'interface existe, avec sa gestion des rôles. | Prometheus et Grafana : deux services de plus à installer et à maintenir, pour peu d'utilisateurs. |
| MLflow | Il enregistre déjà les modèles et leurs métriques. | Recopier les courbes dans Streamlit : travail en double. |

L'accessibilité a compté dans le choix, pour l'administrateur, l'équipe technique et le tuteur : Streamlit affiche des alertes et des tableaux en texte, dans la même interface que l'application. L'équipe technique dispose aussi d'un résumé en texte en ligne de commande.

### Affichage

Les alertes restent visibles en haut. Le reste est réparti en trois onglets : Calculs, API et Modèles. Chaque élément répond à une question de l'administrateur.

| Élément | Question |
|---|---|
| Alertes, en haut | Dois-je agir ? |
| Échecs et durées | Les calculs aboutissent-ils en un temps raisonnable ? |
| État et requêtes de l'API | Le service répond-il ? |
| Dernières pannes et demandes refusées | Que s'est-il passé, et pour qui ? |
| Temps de réponse | Est-il lent ? La médiane est peu sensible à une requête exceptionnelle. |
| Taux d'anomalies et écart avec l'habitude | Le comportement du modèle change-t-il ? |
| AUC et F1 | Que vaut le modèle ? |

La page ne contient pas de graphique : les tableaux donnaient déjà les mêmes valeurs, et la page est plus courte sans eux. Les modèles sont désignés par leur date d'entraînement, leur type, leur dataset, leur format de patches et leur auteur.

La page est réservée à l'administrateur : elle regroupe l'activité de tous les utilisateurs. Chaque utilisateur suit ses propres calculs dans les pages existantes.

### Ce qui aurait pu être ajouté

| Possibilité | Pourquoi pas maintenant |
|---|---|
| Espace disque, processeur, mémoire | À ajouter en premier : les dossiers de résultats des cubes ne sont jamais nettoyés. |
| Loss des entraînements | Déjà visible dans MLflow et sur l'accueil de l'utilisateur. |
| Distribution des scores par cube | Plus fine que le taux d'anomalies, mais plus difficile à interpréter. |
| Dérive des données d'entrée (spectres) | Demande une référence et des calculs supplémentaires. |
| Temps de réponse au 95e centile | Peu parlant avec peu de requêtes. |
| Graphiques d'évolution | Retirés : peu lisibles avec peu de données. À reconsidérer quand l'historique sera long. |
| Alertes par courriel | Demande un serveur d'envoi. |
| Choix de la période, export CSV | Confort, à ajouter si le besoin apparaît. |

## 5. Accessibilité

Référentiel : WCAG 2.2 niveau AA et RGAA 4.1.2.

Ce qui est fait :

- toutes les valeurs sont données dans des tableaux en texte ;
- les alertes et l'état de l'API sont écrits en toutes lettres, avec une icône : la couleur n'est pas le seul signal ;
- les longs tableaux défilent et gardent leurs titres visibles ;
- un volet « Comment lire cette page » explique les termes ;
- le logo MLflow a un texte alternatif ;
- la restitution est dans la même interface que le reste de l'application.

Limites :

- la page n'a pas été essayée avec un lecteur d'écran, ni au clavier seul (onglets, défilement des tableaux) ;
- les contrastes des textes gris n'ont pas été mesurés ;
- la page se met à jour seule toutes les 30 secondes et il n'y a pas de bouton pour mettre cette mise à jour en pause.

## 6. Installation et configuration

Le monitoring n'ajoute **aucune dépendance** ni aucun service.

Après une mise à jour du code, quand aucun calcul ne tourne :

```
docker compose up -d --build streamlit api
```

En mode développement, redémarrer seulement l'API : `docker compose restart api`.

Variables du fichier `.env` utilisées (déjà présentes) : `MONGO_URI`, `MONGO_DB_NAME`, `API_URL`, `MLFLOW_URL_PUBLIQUE`.

Réglages dans le code :

| Réglage | Fichier | Après modification |
|---|---|---|
| Seuils des alertes | `modules/monitoring.py` (en haut) | Redémarrer `streamlit`. |
| Durée de conservation du journal (30 jours) | `modules/journal_api.py` | Supprimer l'ancien index, puis redémarrer `api`. |

L'index qui efface les anciennes lignes n'est pas modifié tout seul. Pour le supprimer (remplacer `NOM_BASE` par la valeur de `MONGO_DB_NAME`) :

```
docker compose exec mongo mongosh NOM_BASE --eval "db.journal_api.dropIndex('date_1')"
```

## 7. Utilisation

1. Se connecter avec un compte administrateur.
2. Ouvrir **Reporting** dans le menu.
3. Lire les alertes, puis l'onglet concerné. Dans **Calculs**, les boutons filtrent par type.
4. Pour le détail d'un modèle, dans l'onglet **Modèles**, cliquer sur la tuile **MLflow**. La redirection de port doit être active (voir le README, « Ouvrir MLflow »).

Résumé en ligne de commande, sans ouvrir la page :

```
docker compose exec streamlit python -m modules.monitoring
```

### Amélioration itérative du modèle

Le monitoring ne réentraîne rien tout seul. Il sert à décider quand agir.

1. Repérer : une alerte ou un résultat inhabituel sur la page Reporting.
2. Comprendre : comparer les cubes, regarder la carte et, s'il y a un masque, le F1.
3. Agir, si le modèle est en cause : compléter le dataset, refaire le patching et l'entraînement, puis recalculer le seuil et le test.
4. Comparer : dans MLflow, comparer l'ancien et le nouveau modèle sur les mêmes données de test.
5. Choisir le modèle à utiliser, puis continuer à le surveiller.

## 8. Tests et environnement de test

### Tests automatiques

Ils utilisent `mongomock` (fausse base en mémoire) : ni serveur, ni GPU.

```
python -m pytest -q tests/monitoring tests/inference_api/test_journal_api.py
```

| Fichier | Ce qui est vérifié |
|---|---|
| `tests/monitoring/test_monitoring.py` | Seuils des alertes, calcul des métriques et des écarts, noms des modèles, lecture des résultats. |
| `tests/monitoring/test_page_reporting.py` | Accès de l'administrateur, refus d'un compte utilisateur. |
| `tests/inference_api/test_journal_api.py` | Contenu du journal, absence du jeton, panne du journal. |

### Essai dans une base de test

Une base MongoDB séparée, dont le nom finit par `_test`, permet de valider la chaîne sans toucher aux vraies données. Le script refuse tout autre nom.

```
docker compose exec -e MONGO_DB_NAME=monitoring_test streamlit python -m scripts.donnees_test_monitoring
docker compose exec -e MONGO_DB_NAME=monitoring_test streamlit python -m modules.monitoring
```

Résultat attendu : 9 calculs, 40 requêtes, puis 4 alertes (échecs, calcul trop long, erreurs de l'API, taux d'anomalies), ou 5 si l'API est arrêtée.

Suppression de la base de test :

```
docker compose exec mongo mongosh monitoring_test --eval "db.dropDatabase()"
```

Toute modification du monitoring est essayée dans `monitoring_test` avant d'être utilisée.

**Résultat de l'essai sur le serveur (14/12/2026) : réussi.** Les 4 alertes attendues sont apparues (essai fait avant l'ajout des indications « À faire ») :

```
Calculs lus : 9
Requêtes de l'API sur 24 heures : {'nombre': 40, 'erreurs': 4, 'refus': 2, 'taux_erreur': 0.1, 'latence_mediane_ms': 39.5, 'latence_max_ms': 59}
Analyses de cubes avec résultat : 4
Évaluations avec résultat : 1
Alertes : 4
 - Trop d'échecs : 3 sur les 8 derniers calculs finis.
 - Calculs trop longs : 1 de plus de 20 minutes (le plus long : 25 minutes).
 - Erreurs de l'API : 4 erreurs internes sur 40 requêtes (10 %) depuis 24 heures.
 - Taux d'anomalies inhabituel, à vérifier : 55 % pour le cube cube_test_4 (dataset dataset_factice, analysé le 13/12/2026 19:57), contre 11 % d'habitude avec ce modèle. La cause peut être le cube et pas le modèle.
```

Cet essai ne passe pas par l'API : il valide la lecture, les calculs et les alertes. L'enregistrement réel des requêtes a été vérifié à part, en consultant la collection `journal_api` après usage de l'application.

## 9. Données enregistrées et confidentialité

Chaque ligne de `journal_api` contient : la date, la méthode, la route, le nom de l'utilisateur, l'identifiant du modèle (`run_id`), le code de réponse et la durée.

- Le jeton et le contenu des demandes ne sont jamais enregistrés.
- Les routes `/`, `/health`, `/docs`, `/redoc` et `/openapi.json` ne sont pas notées.
- Les lignes sont effacées après 30 jours par MongoDB, car elles contiennent un nom d'utilisateur.
- Si MongoDB ne répond pas, l'API répond quand même, avec jusqu'à 2 secondes de retard.

## 10. Limites connues

- Les alertes ne sont vues que si un administrateur ouvre la page. Aucun message n'est envoyé.
- « Temps réel » signifie ici un rafraîchissement toutes les 30 secondes.
- Si l'API est arrêtée, les requêtes perdues ne sont pas comptées : seule l'alerte « L'API ne répond pas » le signale.
- La page lit au plus 200 jobs et affiche 20 lignes par tableau.
- Les résultats viennent des fichiers `status.json` : si un dossier de calcul est supprimé, le résultat disparaît de la page.
- Le nom d'un modèle vient de son job d'entraînement. Sans ce job, la page affiche « Modèle inconnu » et le début du `run_id`.
- Une analyse répétée du même cube compte à chaque fois dans la médiane.
- Une alerte sur les anomalies reste affichée jusqu'à l'analyse d'un nouveau cube avec le même modèle.
- Les journaux de l'application Streamlit et du worker ne sont pas suivis par cette page.