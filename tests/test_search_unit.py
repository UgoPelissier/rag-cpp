"""Tests unitaires de search.py, sans base de données."""

import pytest

from search import ART_RE, contexte_court, rrf, search


@pytest.mark.parametrize(
    "question, attendus",
    [
        ("Que prévoit l'article 63-1 ?", ["63-1"]),
        ("art. 706-73", ["706-73"]),
        ("Article 144", ["144"]),
        ("articles 61-1 et 63", ["61-1"]),  # seul le premier suit le mot « article »
        ("l'ARTICLE 78-2-2 du code", ["78-2-2"]),
        ("délai de prescription pour un délit", []),
        ("pendant 24 heures", []),
    ],
)
def test_art_re(question, attendus):
    assert ART_RE.findall(question) == attendus


def test_rrf_additionne_les_rangs():
    # 2 est 2e dans la 1re liste et 1er dans la 2e : il passe devant 1
    assert rrf([[1, 2, 3], [2, 4]]) == [2, 1, 4, 3]


def test_rrf_liste_unique_garde_l_ordre():
    assert rrf([[5, 3, 9]]) == [5, 3, 9]


def test_rrf_listes_vides():
    assert rrf([[], []]) == []


def test_search_mode_inconnu():
    with pytest.raises(ValueError, match="mode inconnu"):
        search(conn=None, model=None, question="q", mode="nimporte")


# --- contexte_court (texte noté par le reranker) ------------------------------------

CONTEXTE = (
    "Partie législative &gt; Livre Ier : De la conduite de la politique pénale &gt; "
    "Titre II : Des enquêtes et des contrôles d'identité &gt; "
    "Chapitre Ier : Des crimes et des délits flagrants"
)


def test_contexte_court_garde_les_deux_derniers_niveaux_decodes():
    assert contexte_court(CONTEXTE) == (
        "Titre II : Des enquêtes et des contrôles d'identité > "
        "Chapitre Ier : Des crimes et des délits flagrants"
    )


def test_contexte_court_nombre_de_niveaux():
    assert contexte_court(CONTEXTE, niveaux=1) == "Chapitre Ier : Des crimes et des délits flagrants"
    assert contexte_court(CONTEXTE, niveaux=10).startswith("Partie législative > Livre Ier")


@pytest.mark.parametrize("vide", [None, ""])
def test_contexte_court_vide(vide):
    assert contexte_court(vide) == ""


def test_contexte_court_un_seul_niveau_et_autres_entites():
    assert contexte_court("Titre III : Poursuites &amp; jugement") == "Titre III : Poursuites & jugement"
