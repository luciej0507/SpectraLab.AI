"""
scripts/donnees_test_monitoring.py

Remplit une base MongoDB de TEST avec de faux calculs et de fausses requêtes,
pour vérifier que les métriques et les alertes du monitoring fonctionnent.

Sécurité : le script refuse de travailler si le nom de la base ne finit pas
par "_test". La vraie base n'est donc jamais modifiée.

Utilisation (depuis la racine du projet) :
    MONGO_DB_NAME=monitoring_test python -m scripts.donnees_test_monitoring
    MONGO_DB_NAME=monitoring_test python -m modules.monitoring

Alertes attendues : trop d'échecs, calcul trop long, erreurs de l'API et taux
d'anomalies inhabituel.
"""

import json
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

from modules import db_mongo
from modules.monitoring import get_alertes_collection
from modules.journal_api import get_journal_collection, noter_requete
from modules.jobs import (
    ANNULE,
    ERREUR,
    EXECUTEUR_API,
    TERMINE,
    TYPE_EVALUATION,
    TYPE_INFERENCE_CUBE,
    creer_job,
    get_jobs_collection,
    maintenant,
    terminer_job,
)

# Le nom de la base de test doit finir par ce texte
SUFFIXE_TEST = "_test"

# Modèle et utilisateur inventés
RUN_ID = "modele_factice"
UTILISATEUR = "utilisateur_test"

# Nombre de patches d'un faux cube
NB_PATCHES = 9000


def verifier_base_de_test(nom_base):
    """Arrête le script si la base n'est pas une base de test."""
    if not nom_base or not nom_base.endswith(SUFFIXE_TEST):
        sys.exit(
            f"Refus : la base « {nom_base} » n'est pas une base de test.\n"
            f"Son nom doit finir par « {SUFFIXE_TEST} », par exemple :\n"
            "    MONGO_DB_NAME=monitoring_test python -m scripts.donnees_test_monitoring"
        )


def ajouter_calcul(jobs, dossier, type_job, etat, minutes, heures_passees,
                   parametres, resultat=None):
    """
    Ajoute un faux calcul fini.

    dossier        : dossier où écrire le status.json du calcul
    minutes        : durée du calcul
    heures_passees : le calcul s'est terminé il y a ce nombre d'heures
    resultat       : contenu du résultat écrit dans status.json (facultatif)
    """
    job_id = creer_job(
        jobs, type_job, parametres, utilisateur=UTILISATEUR,
        executeur=EXECUTEUR_API, demarre=True,
    )
    terminer_job(jobs, job_id, etat, "Donnée de test.")

    if resultat is not None:
        dossier.mkdir()
        statut = {"state": "done", "resultat": resultat}
        (dossier / "status.json").write_text(json.dumps(statut))

    # On recule les dates pour imiter un calcul passé
    fin = maintenant() - timedelta(hours=heures_passees)
    debut = fin - timedelta(minutes=minutes)
    jobs.update_one({"_id": job_id}, {"$set": {
        "cree_le": debut,
        "demarre_le": debut,
        "termine_le": fin,
        "dossier": str(dossier),
    }})


def ajouter_calculs(jobs, racine):
    """
    Ajoute les faux calculs :
      - 4 analyses de cubes, la dernière avec beaucoup plus d'anomalies ;
      - 1 test très long (75 minutes) ;
      - 3 calculs en erreur et 1 calcul arrêté par l'utilisateur.
    """
    # Nombre de patches anormaux de chaque cube, du plus ancien au plus récent
    for numero, nb_anormaux in enumerate([900, 990, 1080, 4950], start=1):
        ajouter_calcul(
            jobs, racine / f"cube{numero}", TYPE_INFERENCE_CUBE, TERMINE,
            minutes=8, heures_passees=20 - numero,
            parametres={
                "run_id": RUN_ID, "dataset": "dataset_factice", "split": "test",
                "nom_cube": f"cube_test_{numero}",
            },
            resultat={
                "nb_patches": NB_PATCHES, "nb_anormaux_predits": nb_anormaux,
                "metriques": None,
            },
        )

    ajouter_calcul(
        jobs, racine / "long", TYPE_EVALUATION, TERMINE,
        minutes=75, heures_passees=10,
        parametres={"run_id": RUN_ID, "etape": "test"},
        resultat={"f1": 0.74, "auc": 0.93},
    )

    for numero in range(1, 4):
        ajouter_calcul(
            jobs, racine / f"erreur{numero}", TYPE_EVALUATION, ERREUR,
            minutes=2, heures_passees=8 - numero,
            parametres={"run_id": RUN_ID, "etape": "seuil"},
        )

    ajouter_calcul(
        jobs, racine / "arrete", TYPE_EVALUATION, ANNULE,
        minutes=1, heures_passees=3,
        parametres={"run_id": RUN_ID, "etape": "seuil"},
    )


def ajouter_requetes():
    """
    Ajoute 40 fausses requêtes : 34 réussies, 2 refusées et 4 erreurs internes
    (10 %, au-dessus du seuil de 5 %).
    """
    codes = [200] * 34 + [403] * 2 + [500] * 4
    for numero, statut in enumerate(codes):
        noter_requete(
            "GET", "/evaluation/{run_id}", UTILISATEUR, RUN_ID,
            statut, duree_ms=20 + numero,
        )


def main():
    """Vide la base de test, puis la remplit."""
    nom_base = db_mongo.MONGO_DB_NAME
    verifier_base_de_test(nom_base)

    jobs = get_jobs_collection()
    # On efface les données d'un essai précédent (base de test seulement)
    jobs.delete_many({})
    get_journal_collection().delete_many({})
    get_alertes_collection().delete_many({})

    # Dossier temporaire pour les fichiers status.json
    racine = Path(tempfile.mkdtemp(prefix="monitoring_test_"))
    ajouter_calculs(jobs, racine)
    ajouter_requetes()

    print(f"Base « {nom_base} » remplie.")
    print(f"Calculs ajoutés : {jobs.count_documents({})}")
    print(f"Requêtes ajoutées : {get_journal_collection().count_documents({})}")


if __name__ == "__main__":
    main()