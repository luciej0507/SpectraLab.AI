"""
modules/journal_securite.py

Journal de sécurité, stocké dans la collection MongoDB "journal_securite".
Il garde la trace des connexions (réussies, échouées, bloquées) et des
actions de l'administrateur sur les comptes.

Pour chaque événement, on note : la date, le type d'événement, la personne
qui agit et le compte concerné. On ne note jamais de mot de passe.
Les lignes de plus de 180 jours sont effacées automatiquement par MongoDB.

Ce module n'importe jamais Streamlit.
"""

import logging
from datetime import timedelta

import pymongo

from modules.db_mongo import get_db
from modules.jobs import maintenant

journal = logging.getLogger("securite")

# Durée de conservation des lignes
DUREE_CONSERVATION_JOURS = 180

# Temps maximum (en secondes) laissé à MongoDB pour écrire une ligne
DELAI_ECRITURE = 2

# Types d'événements, avec le texte affiché dans la page Reporting
EVENEMENTS = {
    "connexion_ok": "Connexion réussie",
    "connexion_echec": "Connexion échouée",
    "connexion_bloquee": "Connexion refusée (compte bloqué)",
    "compte_cree": "Compte créé",
    "comptes_importes": "Comptes importés (CSV)",
    "compte_modifie": "Compte modifié (rôle ou datasets)",
    "mot_de_passe_change": "Mot de passe défini",
    "compte_supprime": "Compte supprimé",
}

# Événements qui comptent comme des échecs de connexion
EVENEMENTS_ECHEC = ("connexion_echec", "connexion_bloquee")

# Devient True quand on a essayé de créer l'index (une seule fois suffit)
_index_tente = False


def get_journal_securite_collection():
    """Retourne la collection "journal_securite" de la base de données."""
    return get_db()["journal_securite"]


def _creer_index_date(collection):
    """Crée l'index qui efface les lignes trop anciennes (une fois par démarrage)."""
    global _index_tente
    if _index_tente:
        return
    _index_tente = True
    secondes = DUREE_CONSERVATION_JOURS * 24 * 60 * 60
    collection.create_index("date", expireAfterSeconds=secondes)


def noter(evenement: str, auteur=None, cible=None) -> None:
    """
    Ajoute une ligne au journal.

    evenement : une clé de EVENEMENTS.
    auteur : la personne qui agit (pour une connexion, c'est l'identifiant saisi).
    cible : le compte concerné, s'il est différent de l'auteur.

    Si MongoDB ne répond pas, on écrit seulement un avertissement : un problème
    de journal ne doit jamais empêcher quelqu'un de se connecter.
    """
    ligne = {
        "date": maintenant(),
        "evenement": evenement,
        # Texte coupé : l'identifiant d'une connexion échouée est saisi librement
        "auteur": str(auteur)[:50] if auteur else None,
        "cible": str(cible)[:50] if cible else None,
    }
    try:
        with pymongo.timeout(DELAI_ECRITURE):
            collection = get_journal_securite_collection()
            _creer_index_date(collection)
            collection.insert_one(ligne)
    except Exception as erreur:
        journal.warning("Événement non noté dans le journal : %s", erreur)


def lire_evenements(limite: int = 50) -> list:
    """Renvoie les derniers événements, du plus récent au plus ancien."""
    collection = get_journal_securite_collection()
    return list(collection.find({}).sort([("date", -1), ("_id", -1)]).limit(limite))


def compter_echecs(heures: int = 24) -> int:
    """Renvoie le nombre d'échecs de connexion des dernières heures."""
    depuis = maintenant() - timedelta(hours=heures)
    return get_journal_securite_collection().count_documents(
        {"evenement": {"$in": list(EVENEMENTS_ECHEC)}, "date": {"$gte": depuis}}
    )
