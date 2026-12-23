"""
tests/datasets/test_upload.py : tests de modules/datasets/upload.py

Les archives zip sont fabriquées en mémoire (fixture fabriquer_zip) et les
datasets sont écrits dans un dossier temporaire (fixture disque, voir
conftest.py). La base est une fausse collection mongomock (fixture users).
"""

import io
import zipfile
from types import SimpleNamespace

import pytest

from modules.datasets import upload


@pytest.fixture(autouse=True)
def racine_de_test(monkeypatch, disque):
    """Racine des datasets fixée à /data (sur le faux disque) pour tous les tests."""
    monkeypatch.setattr(upload, "DATASETS_PATH", disque.chemin("/data"))


def _archive_factice(noms):
    """
    Fausse archive qui ne contient que des noms de fichiers.
    Utile pour tester des chemins que zipfile ne permet pas de fabriquer
    de façon fiable sur tous les systèmes (par exemple avec un antislash).
    """
    infos = [SimpleNamespace(filename=nom) for nom in noms]
    return SimpleNamespace(infolist=lambda: infos)


# -------------------------------------------------------------- nom_valide


@pytest.mark.parametrize("nom", ["mon-dataset_1", "ABC", "a", "2024_run-3"])
def test_nom_valide_accepte(nom):
    assert upload.nom_valide(nom) is True


@pytest.mark.parametrize(
    "nom", ["", None, "../x", "a/b", "a b", "a.b", "é", "..", "a\\b"]
)
def test_nom_valide_refuse(nom):
    assert upload.nom_valide(nom) is False


# ---------------------------------------------------- chemins utilisateur


# ----------------------------------------------------- ajouter_dataset_acces


def test_ajouter_dataset_acces(users, creer_compte):
    creer_compte("alice")
    upload.ajouter_dataset_acces(users, "alice", "/data/alice/ds1")
    compte = users.find_one({"username": "alice"})
    assert compte["datasets_access"] == ["/data/alice/ds1"]


def test_ajouter_dataset_acces_sans_doublon(users, creer_compte):
    creer_compte("alice")
    upload.ajouter_dataset_acces(users, "alice", "/data/alice/ds1")
    upload.ajouter_dataset_acces(users, "alice", "/data/alice/ds1")
    compte = users.find_one({"username": "alice"})
    assert compte["datasets_access"] == ["/data/alice/ds1"]


# ------------------------------------------------------------- dossiers


# ------------------------------------------------------- _preparer_entrees


def _relatifs(entrees):
    """Extrait les chemins relatifs d'une liste (info_zip, chemin_relatif)."""
    return [relatif for _, relatif in entrees]


def test_preparer_entrees_retire_le_dossier_englobant(fabriquer_zip):
    archive = zipfile.ZipFile(
        fabriquer_zip({"mon_ds/Train/a.bil": b"", "mon_ds/Test/b.bil": b""})
    )
    entrees, erreur = upload._preparer_entrees(archive)
    assert erreur is None
    assert _relatifs(entrees) == ["Train/a.bil", "Test/b.bil"]


@pytest.mark.parametrize(
    "chemin_dangereux",
    [
        "../evil.txt",
        "/etc/passwd",
        "Train/../../evil.txt",
        "Train\\evil.bil",
    ],
)
def test_preparer_entrees_refuse_les_chemins_dangereux(chemin_dangereux):
    # Protection "zip slip" : on ajoute un fichier normal à côté, pour qu'il
    # n'y ait pas de dossier englobant commun à retirer
    archive = _archive_factice(["Train/a.bil", chemin_dangereux])
    entrees, erreur = upload._preparer_entrees(archive)
    assert entrees is None
    assert erreur.startswith("L'archive contient un chemin non autorisé")
    assert chemin_dangereux in erreur


# ------------------------------------------------------------ envoyer_zip


def test_envoyer_zip_succes(disque, fabriquer_zip):
    fichier = fabriquer_zip(
        {"Train/HSI/a.bil": b"cube", "Train/HSI/a.bil.hdr": b"entete"}
    )
    succes, message, chemin = upload.envoyer_zip(fichier, "alice", "ds1")

    assert succes is True
    assert chemin == disque.chemin("/data/alice/ds1")
    assert "ds1" in message
    assert "2 éléments" in message
    assert disque.fichiers["/data/alice/ds1/Train/HSI/a.bil"] == b"cube"
    assert disque.fichiers["/data/alice/ds1/Train/HSI/a.bil.hdr"] == b"entete"


def test_envoyer_zip_nom_de_dataset_invalide(disque, fabriquer_zip):
    fichier = fabriquer_zip({"Train/a.bil": b""})
    succes, message, chemin = upload.envoyer_zip(fichier, "alice", "../x")
    assert succes is False
    assert chemin is None
    assert message.startswith("Nom invalide")
    # Rien n'a été écrit sur le serveur
    assert disque.fichiers == {}


def test_envoyer_zip_nom_d_utilisateur_invalide(disque, fabriquer_zip):
    fichier = fabriquer_zip({"Train/a.bil": b""})
    succes, message, chemin = upload.envoyer_zip(fichier, "al/ice", "ds1")
    assert succes is False
    assert chemin is None
    assert message == "Le nom d'utilisateur ne peut pas servir de nom de dossier."
    assert disque.fichiers == {}


def test_envoyer_zip_fichier_non_zip(disque):
    succes, message, chemin = upload.envoyer_zip(
        io.BytesIO(b"ceci n'est pas un zip"), "alice", "ds1"
    )
    assert succes is False
    assert chemin is None
    assert message == "Le fichier n'est pas une archive zip valide."


def test_envoyer_zip_archive_vide(disque, fabriquer_zip):
    succes, message, chemin = upload.envoyer_zip(fabriquer_zip({}), "alice", "ds1")
    assert succes is False
    assert chemin is None
    assert message == "L'archive est vide."


def test_envoyer_zip_archive_suspecte_rien_n_est_ecrit(disque, fabriquer_zip):
    # Le contrôle de l'archive se fait avant tout envoi
    fichier = fabriquer_zip({"Train/a.bil": b"cube", "../evil.txt": b"danger"})
    succes, message, chemin = upload.envoyer_zip(fichier, "alice", "ds1")

    assert succes is False
    assert chemin is None
    assert "chemin non autorisé" in message
    assert disque.fichiers == {}
    assert "/data" not in disque.dossiers


def test_envoyer_zip_refuse_d_ecraser_un_dataset(disque, fabriquer_zip):
    disque.ajouter_fichier("/data/alice/ds1/ancien.txt", b"ancien")
    fichier = fabriquer_zip({"Train/a.bil": b"nouveau"})

    succes, message, chemin = upload.envoyer_zip(fichier, "alice", "ds1")

    assert succes is False
    assert chemin is None
    assert message == "Un dataset portant ce nom existe déjà."
    # Le dataset existant est intact
    assert disque.fichiers["/data/alice/ds1/ancien.txt"] == b"ancien"
    assert "/data/alice/ds1/Train/a.bil" not in disque.fichiers


def test_envoyer_zip_nettoie_apres_une_erreur_d_envoi(disque, fabriquer_zip):
    # Le deuxième fichier échoue : le premier, déjà envoyé, doit disparaître
    disque.echec_envoi_de = "b.bil"
    fichier = fabriquer_zip({"Train/a.bil": b"1", "Train/b.bil": b"2"})

    succes, message, chemin = upload.envoyer_zip(fichier, "alice", "ds1")

    assert succes is False
    assert chemin is None
    assert message.startswith("L'envoi a échoué")
    assert "Coupure simulée" in message
    assert "/data/alice/ds1" not in disque.dossiers
    assert not any(f.startswith("/data/alice/ds1") for f in disque.fichiers)


def test_envoyer_zip_peut_reessayer_apres_un_echec(disque, fabriquer_zip):
    disque.echec_envoi_de = "b.bil"
    contenu = {"Train/a.bil": b"1", "Train/b.bil": b"2"}
    upload.envoyer_zip(fabriquer_zip(contenu), "alice", "ds1")

    # Le nettoyage permet de réessayer avec le même nom, une fois la panne passée
    disque.echec_envoi_de = None
    succes, _, _ = upload.envoyer_zip(fabriquer_zip(contenu), "alice", "ds1")
    assert succes is True


# -------------------------------------------------------- ajouter_dataset


def test_ajouter_dataset_donne_l_acces_apres_un_succes(
    users, creer_compte, disque, fabriquer_zip
):
    creer_compte("alice")
    fichier = fabriquer_zip({"Train/a.bil": b"cube"})

    succes, message = upload.ajouter_dataset(users, fichier, "alice", "ds1")

    assert succes is True
    assert "ds1" in message
    compte = users.find_one({"username": "alice"})
    assert compte["datasets_access"] == [disque.chemin("/data/alice/ds1")]


def test_ajouter_dataset_pas_d_acces_si_l_envoi_echoue(
    users, creer_compte, disque, fabriquer_zip
):
    creer_compte("alice")
    fichier = fabriquer_zip({"Train/a.bil": b"cube"})

    succes, _ = upload.ajouter_dataset(users, fichier, "alice", "../x")

    assert succes is False
    assert users.find_one({"username": "alice"})["datasets_access"] == []


# --------------------------------------------- archives chiffrées ou abîmées


def test_envoyer_zip_refuse_une_archive_chiffree(disque, fabriquer_zip):
    contenu = bytearray(fabriquer_zip({"Train/a.bil": b"1"}).getvalue())
    # On active le bit "chiffré" dans les deux en-têtes du fichier zip
    contenu[contenu.find(b"PK\x03\x04") + 6] |= 1
    contenu[contenu.find(b"PK\x01\x02") + 8] |= 1

    succes, message, chemin = upload.envoyer_zip(io.BytesIO(bytes(contenu)), "alice", "ds1")

    assert succes is False
    assert "mot de passe" in message
    assert chemin is None
    assert "/data/alice/ds1" not in disque.dossiers


def test_envoyer_zip_nettoie_si_archive_abimee(disque, fabriquer_zip):
    contenu = bytearray(fabriquer_zip({"Train/a.bil": b"abcdefgh" * 10}).getvalue())
    # On abîme les données du fichier (juste après son en-tête et son nom)
    debut = contenu.find(b"Train/a.bil") + len("Train/a.bil")
    contenu[debut:debut + 4] = b"\xff\xff\xff\xff"

    succes, message, chemin = upload.envoyer_zip(io.BytesIO(bytes(contenu)), "alice", "ds1")

    assert succes is False
    assert message.startswith("L'envoi a échoué")
    assert chemin is None
    assert "/data/alice/ds1" not in disque.dossiers


# ------------------------------------------------------------------ limites


def test_envoyer_zip_refuse_trop_de_fichiers(monkeypatch, disque, fabriquer_zip):
    monkeypatch.setattr(upload, "NB_FICHIERS_MAX", 2)
    archive = fabriquer_zip({"Train/a": b"1", "Train/b": b"2", "Train/c": b"3"})

    succes, message, chemin = upload.envoyer_zip(archive, "alice", "ds1")

    assert succes is False
    assert "trop de fichiers" in message
    assert chemin is None
    assert "/data/alice/ds1" not in disque.dossiers


def test_envoyer_zip_refuse_une_archive_trop_volumineuse(monkeypatch, disque, fabriquer_zip):
    monkeypatch.setattr(upload, "TAILLE_MAX_DECOMPRESSEE", 100)
    archive = fabriquer_zip({"Train/a.bil": b"x" * 101})

    succes, message, chemin = upload.envoyer_zip(archive, "alice", "ds1")

    assert succes is False
    assert "trop volumineuse" in message
    assert "sur le serveur" in message
    assert "/data/alice/ds1" not in disque.dossiers


def test_envoyer_zip_accepte_une_archive_a_la_limite(monkeypatch, disque, fabriquer_zip):
    monkeypatch.setattr(upload, "TAILLE_MAX_DECOMPRESSEE", 100)
    archive = fabriquer_zip({"Train/a.bil": b"x" * 100})

    succes, _, _ = upload.envoyer_zip(archive, "alice", "ds1")

    assert succes is True


def test_envoyer_zip_refuse_si_le_disque_est_trop_plein(monkeypatch, disque, fabriquer_zip):
    # 50 octets libres seulement : 100 octets (+ 10 %) ne rentrent pas
    monkeypatch.setattr(upload.shutil, "disk_usage", lambda chemin: SimpleNamespace(free=50))
    archive = fabriquer_zip({"Train/a.bil": b"x" * 100})

    succes, message, _ = upload.envoyer_zip(archive, "alice", "ds1")

    assert succes is False
    assert "pas assez de place" in message
    assert "/data/alice/ds1" not in disque.dossiers


def test_envoyer_zip_taille_falsifiee_ne_peut_pas_ecrire_plus(disque, fabriquer_zip):
    """Une taille annoncée trop petite fait échouer l'envoi, et rien ne reste."""
    contenu = bytearray(fabriquer_zip({"Train/a.bil": b"x" * 5000}).getvalue())
    # On falsifie la taille annoncée (octets 24 à 28 de l'en-tête du répertoire central)
    contenu[contenu.find(b"PK\x01\x02") + 24] = 10

    succes, _, chemin = upload.envoyer_zip(io.BytesIO(bytes(contenu)), "alice", "ds1")

    assert succes is False
    assert chemin is None
    assert "/data/alice/ds1" not in disque.dossiers
