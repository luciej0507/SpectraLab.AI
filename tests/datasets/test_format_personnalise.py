"""Tests du format de patches personnalisé."""

import pytest

from modules.apprentissage.etape_patching import formats_choisis, verifier_format_personnalise

# Un dataset avec un seul cube de 900 lignes et 1000 colonnes
DIMENSIONS = {"Train": {"cube1": {"lignes": 900, "colonnes": 1000, "bandes": 300}}}


def format_test(n_lines=1, patch_size=50, stride_lines=1, stride_cols=40):
    """Construit les paramètres d'un format."""
    return {
        "n_lines": n_lines,
        "patch_size": patch_size,
        "stride_lines": stride_lines,
        "stride_cols": stride_cols,
    }


def test_format_correct():
    assert verifier_format_personnalise(DIMENSIONS, format_test()) == (None, None)


def test_patch_trop_grand():
    erreur, _ = verifier_format_personnalise(DIMENSIONS, format_test(patch_size=1200))
    assert erreur is not None


def test_pas_plus_grand_que_le_patch():
    erreur, avertissement = verifier_format_personnalise(DIMENSIONS, format_test(stride_cols=60))
    assert erreur is None
    assert avertissement is not None


def test_pas_de_doublon_en_largeur_complete():
    # Ces deux formats ne diffèrent que par h et sc, ignorés en largeur complète
    catalogue = {"a": format_test(), "b": format_test(patch_size=80)}
    assert len(formats_choisis(catalogue, ["a", "b"], True, 1000)) == 1


def test_script_lit_le_format_dans_le_nom():
    # Le script a besoin de torch : le test est ignoré s'il n'est pas installé
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from modules.apprentissage.patching.data_utils import choisir_formats

    parametres = choisir_formats({}, ["w1_h50_sl1_sc40"], False)[0]
    assert parametres["patch_size"] == 50
    assert parametres["stride_cols"] == 40
    with pytest.raises(ValueError):
        choisir_formats({}, ["w0_h50_sl1_sc40"], False)
