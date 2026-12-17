"""
Page Accueil de l'espace de travail : accessible uniquement aux comptes
avec le rôle user. Les autres sections (Acquisition, Gestion des BDD,
Apprentissage) sont dans les pages 4a, 4b et 4c.
"""

from modules.comptes.auth import require_role
from ui.accueil_user import afficher_accueil
from ui.sidebar import render_sidebar
from ui.topnav import configurer_page, render_topnav

configurer_page("Mon Espace")

render_topnav("Espace de travail")

# Bloque l'accès si l'utilisateur n'est pas connecté avec le rôle "user".
require_role("user")

# Menu latéral (après require_role pour ne pas l'afficher aux non autorisés).
render_sidebar("Accueil")

afficher_accueil()