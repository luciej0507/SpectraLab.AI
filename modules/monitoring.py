"""
modules/monitoring.py

Métriques et alertes du monitoring, sans interface Streamlit : l'affichage est
dans la page Reporting.

Trois sources de données :
  - la collection MongoDB "jobs" : état et durée des calculs ;
  - la collection MongoDB "journal_api" : requêtes reçues par l'API ;
  - les fichiers status.json des calculs : AUC, F1 et patches anormaux.

Essai en ligne de commande (depuis la racine du projet) :
    python -m modules.monitoring
"""

from datetime import timedelta
from pathlib import Path
from statistics import median

from modules.accueil_user import en_utc, formater_date
from modules.api_client import api_disponible
from modules.apprentissage.gestion_entrainement import lire_json
from modules.datasets.chemins import DATASETS_PATH
from modules.datasets.exploration_dataset import chemin_relatif
from modules.journal_api import get_journal_collection
from modules.jobs import (
    ERREUR,
    EXECUTEUR_API,
    INTERROMPU,
    TERMINE,
    TYPE_ENTRAINEMENT,
    TYPE_EVALUATION,
    TYPE_INFERENCE_CUBE,
    get_jobs_collection,
    lister_jobs,
    maintenant,
)

# ---------------------------------------------------------------------------
# Seuils d'alerte (valeurs de départ, à ajuster avec l'usage)
# ---------------------------------------------------------------------------

# Durée anormale d'un calcul de l'API (seuil, test ou cube), en minutes
DUREE_MAX_CALCUL_MIN = 20

# Alerte si plus de NB_ECHECS_MAX échecs parmi les NB_DERNIERS_CALCULS calculs finis
NB_DERNIERS_CALCULS = 10
NB_ECHECS_MAX = 2

# Alerte si le taux d'erreurs internes de l'API dépasse 5 % sur 24 heures.
# En dessous de NB_REQUETES_MIN requêtes, le pourcentage n'a pas de sens.
PERIODE_HEURES = 24
TAUX_ERREUR_MAX = 0.05
NB_REQUETES_MIN = 20

# Alerte si le taux de patches anormaux d'un cube s'écarte de plus de 15 points
# de la médiane des cubes précédents du même modèle
ECART_ANOMALIES_MAX = 0.15
NB_CUBES_PRECEDENTS_MIN = 3

# Nombre maximum de jobs lus dans la base
LIMITE_JOBS = 200


# ---------------------------------------------------------------------------
# Calculs (collection "jobs")
# ---------------------------------------------------------------------------

def duree_secondes(job):
    """
    Renvoie la durée d'un job en secondes, ou None s'il n'a jamais démarré.

    Pour un job encore en cours, la durée s'arrête à maintenant.
    """
    debut = en_utc(job.get("demarre_le"))
    if debut is None:
        return None
    fin = en_utc(job.get("termine_le")) or maintenant()
    return (fin - debut).total_seconds()


def lire_calculs(jobs, limite=LIMITE_JOBS):
    """Renvoie les derniers calculs, du plus récent au plus ancien."""
    calculs = []
    for job in lister_jobs(jobs, limite=limite):
        calculs.append({
            "date": en_utc(job.get("cree_le")),
            "type": job.get("type"),
            "utilisateur": job.get("utilisateur"),
            "etat": job.get("etat"),
            "duree_s": duree_secondes(job),
            "par_api": job.get("executeur") == EXECUTEUR_API,
        })
    return calculs


def derniers_calculs_finis(calculs):
    """
    Renvoie les derniers calculs finis : terminés, en erreur ou interrompus.

    Les calculs arrêtés par l'utilisateur ne comptent pas : ce n'est pas une panne.
    """
    finis = [c for c in calculs if c["etat"] in (TERMINE, ERREUR, INTERROMPU)]
    return finis[:NB_DERNIERS_CALCULS]


# ---------------------------------------------------------------------------
# Noms lisibles des modèles
# ---------------------------------------------------------------------------

def noms_modeles(jobs):
    """
    Renvoie un nom lisible pour chaque modèle : {run_id: nom}, par exemple
    "02/12/2026 10:32 | Fastflow | avoine | w1_h100_sl1_sc80 | alice".

    Le nom est construit à partir du job d'entraînement : son status.json
    contient le run_id du modèle.
    """
    noms = {}
    for job in lister_jobs(jobs, TYPE_ENTRAINEMENT, limite=LIMITE_JOBS):
        if not job.get("dossier"):
            continue
        statut = lire_json(Path(job["dossier"]) / "status.json") or {}
        run_id = statut.get("run_id")
        if not run_id:
            continue
        parametres = job.get("parametres", {})
        config = parametres.get("config", {})
        noms[run_id] = " | ".join([
            formater_date(job.get("demarre_le") or job.get("cree_le")),
            config.get("modele", "modèle"),
            Path(parametres.get("dataset", "")).name or "dataset inconnu",
            config.get("format_patches", "format inconnu"),
            job.get("utilisateur") or "utilisateur inconnu",
        ])
    return noms


def nom_modele(noms, run_id):
    """Renvoie le nom lisible d'un modèle, ou le début du run_id s'il est inconnu."""
    if run_id in noms:
        return noms[run_id]
    return f"Modèle inconnu ({str(run_id)[:8]})"


# ---------------------------------------------------------------------------
# Requêtes de l'API (collection "journal_api")
# ---------------------------------------------------------------------------

def lire_requetes(journal, heures=PERIODE_HEURES):
    """Renvoie les requêtes notées pendant les dernières heures."""
    depuis = maintenant() - timedelta(hours=heures)
    return list(journal.find({"date": {"$gte": depuis}}))


def resumer_requetes(requetes):
    """
    Résume une liste de requêtes.

    erreurs : codes 500 et plus (panne de l'API)
    refus   : codes 400 à 499 (demande refusée : ce n'est pas une panne)
    """
    nombre = len(requetes)
    erreurs = sum(1 for r in requetes if r["statut"] >= 500)
    refus = sum(1 for r in requetes if 400 <= r["statut"] < 500)
    durees = [r["duree_ms"] for r in requetes]
    return {
        "nombre": nombre,
        "erreurs": erreurs,
        "refus": refus,
        "taux_erreur": erreurs / nombre if nombre else 0.0,
        "latence_mediane_ms": median(durees) if durees else None,
        "latence_max_ms": max(durees) if durees else None,
    }


def resumer_par_route(requetes):
    """Renvoie le même résumé, route par route (la plus appelée en premier)."""
    groupes = {}
    for requete in requetes:
        nom = f"{requete['methode']} {requete['route']}"
        groupes.setdefault(nom, []).append(requete)

    lignes = [{"route": nom, **resumer_requetes(liste)} for nom, liste in groupes.items()]
    return sorted(lignes, key=lambda ligne: ligne["nombre"], reverse=True)


def dernieres_erreurs(requetes, limite=10):
    """Renvoie les dernières erreurs internes (codes 500 et plus), la plus récente en premier."""
    erreurs = [r for r in requetes if r["statut"] >= 500]
    erreurs.sort(key=lambda r: r["date"], reverse=True)
    return erreurs[:limite]


# ---------------------------------------------------------------------------
# Résultats des calculs (fichiers status.json)
# ---------------------------------------------------------------------------

def lire_resultat(job):
    """
    Renvoie le résultat écrit par le script dans status.json, ou None si le
    fichier manque ou si le calcul n'a pas abouti.
    """
    if not job.get("dossier"):
        return None
    statut = lire_json(Path(job["dossier"]) / "status.json") or {}
    if statut.get("state") != "done":
        return None
    return statut.get("resultat")


def nom_dataset(parametres):
    """
    Renvoie le nom du dataset d'une analyse de cube.

    Les anciennes analyses n'indiquent pas de dataset : le script prend alors
    celui du modèle.
    """
    if not parametres.get("dataset"):
        return "dataset du modèle"
    return chemin_relatif(DATASETS_PATH, parametres["dataset"])


def lire_analyses_cubes(jobs):
    """Renvoie les analyses de cubes réussies, de la plus ancienne à la plus récente."""
    liste = lister_jobs(jobs, TYPE_INFERENCE_CUBE, etats=(TERMINE,), limite=LIMITE_JOBS)

    analyses = []
    for job in reversed(liste):
        resultat = lire_resultat(job)
        if not resultat or not resultat.get("nb_patches"):
            continue
        parametres = job.get("parametres", {})
        # Les métriques n'existent que si le cube a un masque annoté
        metriques = resultat.get("metriques") or {}
        analyses.append({
            "date": en_utc(job.get("cree_le")),
            "utilisateur": job.get("utilisateur"),
            "run_id": parametres.get("run_id"),
            "dataset": nom_dataset(parametres),
            "split": parametres.get("split"),
            "cube": parametres.get("nom_cube"),
            "nb_patches": resultat["nb_patches"],
            "nb_anormaux": resultat["nb_anormaux_predits"],
            "taux": resultat["nb_anormaux_predits"] / resultat["nb_patches"],
            "f1": metriques.get("f1"),
            "auc": metriques.get("auc"),
        })
    ajouter_ecarts(analyses)
    return analyses


def ajouter_ecarts(analyses):
    """
    Ajoute à chaque analyse son "ecart" avec l'habitude : son taux d'anomalies
    moins la médiane des cubes précédents du même modèle.

    L'écart vaut None s'il n'y a pas assez de cubes précédents pour comparer.
    Les analyses doivent être dans l'ordre des dates.
    """
    taux_precedents = {}
    for analyse in analyses:
        precedents = taux_precedents.setdefault(analyse["run_id"], [])
        if len(precedents) >= NB_CUBES_PRECEDENTS_MIN:
            analyse["ecart"] = analyse["taux"] - median(precedents)
        else:
            analyse["ecart"] = None
        precedents.append(analyse["taux"])


def lire_evaluations(jobs):
    """Renvoie les calculs du seuil et du test réussis, du plus récent au plus ancien."""
    liste = lister_jobs(jobs, TYPE_EVALUATION, etats=(TERMINE,), limite=LIMITE_JOBS)

    evaluations = []
    for job in liste:
        resultat = lire_resultat(job)
        if not resultat:
            continue
        parametres = job.get("parametres", {})
        evaluations.append({
            "date": en_utc(job.get("cree_le")),
            "utilisateur": job.get("utilisateur"),
            "run_id": parametres.get("run_id"),
            "etape": parametres.get("etape"),
            "f1": resultat.get("f1"),
            "auc": resultat.get("auc"),
        })
    return evaluations


# ---------------------------------------------------------------------------
# Alertes
# ---------------------------------------------------------------------------

def alerte_echecs(calculs):
    """Alerte s'il y a trop d'échecs parmi les derniers calculs finis."""
    finis = derniers_calculs_finis(calculs)
    echecs = sum(1 for c in finis if c["etat"] != TERMINE)
    if echecs <= NB_ECHECS_MAX:
        return []
    return [
        f"Trop d'échecs : {echecs} sur les {len(finis)} derniers calculs finis. "
        "À faire : dans l'onglet Calculs, repérer les erreurs et lire leur journal."
    ]


def alerte_durees(calculs):
    """Alerte si un des derniers calculs de l'API a duré (ou dure) trop longtemps."""
    calculs_api = [c for c in calculs if c["par_api"]][:NB_DERNIERS_CALCULS]
    limite = DUREE_MAX_CALCUL_MIN * 60
    longs = [c for c in calculs_api if c["duree_s"] is not None and c["duree_s"] > limite]
    if not longs:
        return []
    maximum = max(c["duree_s"] for c in longs) / 60
    return [
        f"Calculs trop longs : {len(longs)} de plus de {DUREE_MAX_CALCUL_MIN} minutes "
        f"(le plus long : {maximum:.0f} minutes). "
        "À faire : vérifier la charge du serveur."
    ]


def alerte_erreurs_api(resume):
    """Alerte si le taux d'erreurs internes de l'API est trop élevé."""
    if resume["nombre"] < NB_REQUETES_MIN or resume["taux_erreur"] <= TAUX_ERREUR_MAX:
        return []
    return [
        f"Erreurs de l'API : {resume['erreurs']} erreurs internes sur "
        f"{resume['nombre']} requêtes ({resume['taux_erreur'] * 100:.0f} %) "
        f"depuis {PERIODE_HEURES} heures. "
        "À faire : lire le journal de l'API (docker compose logs api)."
    ]


def alertes_anomalies(analyses):
    """
    Pour chaque modèle, compare son dernier cube aux cubes précédents.

    Un écart ne prouve pas que le modèle se dégrade : le cube peut simplement
    être différent. Le message demande donc une vérification.
    """
    # Regroupement par modèle (les analyses sont déjà dans l'ordre des dates)
    par_modele = {}
    for analyse in analyses:
        par_modele.setdefault(analyse["run_id"], []).append(analyse)

    messages = []
    for liste in par_modele.values():
        derniere = liste[-1]
        precedentes = liste[:-1]
        if len(precedentes) < NB_CUBES_PRECEDENTS_MIN:
            continue
        habituel = median(a["taux"] for a in precedentes)
        if abs(derniere["taux"] - habituel) <= ECART_ANOMALIES_MAX:
            continue
        messages.append(
            f"Taux d'anomalies inhabituel, à vérifier : {derniere['taux'] * 100:.0f} % pour le cube "
            f"{derniere['cube']} (dataset {derniere['dataset']}, analysé le "
            f"{formater_date(derniere['date'])}), contre {habituel * 100:.0f} % d'habitude avec ce modèle. "
            "La cause peut être le cube et pas le modèle. "
            "À faire : regarder la carte de ce cube dans la page Inférence."
        )
    return messages


def calculer_alertes(calculs, resume_api, analyses, api_repond):
    """Renvoie la liste de tous les messages d'alerte (liste vide si tout va bien)."""
    messages = []
    if not api_repond:
        messages.append(
            "L'API ne répond pas. À faire : vérifier son container (docker compose ps)."
        )
    messages += alerte_echecs(calculs)
    messages += alerte_durees(calculs)
    messages += alerte_erreurs_api(resume_api)
    messages += alertes_anomalies(analyses)
    return messages


# ---------------------------------------------------------------------------
# Essai en ligne de commande
# ---------------------------------------------------------------------------

def main():
    """Affiche un résumé des métriques et des alertes."""
    jobs = get_jobs_collection()
    calculs = lire_calculs(jobs)
    resume_api = resumer_requetes(lire_requetes(get_journal_collection()))
    analyses = lire_analyses_cubes(jobs)
    evaluations = lire_evaluations(jobs)

    print(f"Calculs lus : {len(calculs)}")
    print(f"Requêtes de l'API sur {PERIODE_HEURES} heures : {resume_api}")
    print(f"Analyses de cubes avec résultat : {len(analyses)}")
    print(f"Évaluations avec résultat : {len(evaluations)}")

    alertes = calculer_alertes(calculs, resume_api, analyses, api_disponible())
    print(f"Alertes : {len(alertes)}")
    for message in alertes:
        print(" -", message)


if __name__ == "__main__":
    main()
