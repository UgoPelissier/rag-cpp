"""Tests unitaires de search.py, sans base de données."""

import pytest

from search import ART_RE, rrf, search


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
