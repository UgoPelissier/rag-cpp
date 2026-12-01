"""Tests d'intégration de search.py sur un vrai Postgres + pgvector.

Ignorés si TEST_DATABASE_URL n'est pas définie. Les tables sont créées dans un
schéma temporaire, supprimé à la fin : la table articles existante n'est pas touchée.
Les embeddings sont simulés (un vecteur de base par article) pour ne pas charger bge-m3.
"""

import os
import uuid
from pathlib import Path

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector

from search import lexical, search, vector

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL non définie")

DIM = 1024
SCHEMA_SQL = (Path(__file__).parent.parent / "schema.sql").read_text()

# num, contexte, texte, axe de l'embedding simulé
ARTICLES = [
    ("63-1", "De la garde à vue",
     ("La personne placée en garde à vue est immédiatement informée de son droit "
      "de garder le silence."), 0),
    ("63-2", "De la garde à vue",
     ("Outre les droits mentionnés à l'article 63-1, la personne peut faire prévenir "
      "un proche."), 1),
    ("8", "De l'action publique",
     "L'action publique des délits se prescrit par six années révolues.", 2),
    ("74", "Des crimes et délits flagrants",
     ("En cas de découverte d'un cadavre, l'officier de police judiciaire avise "
      "immédiatement le procureur de la République."), 3),
    ("40", "Des attributions du procureur",
     ("Toute autorité constituée qui acquiert la connaissance d'un délit est tenue "
      "d'en donner avis sans délai au procureur de la République."), 4),
]


def axe(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


class FakeModel:
    """Remplace SentenceTransformer : chaque question est associée à un axe."""

    def __init__(self, axes: dict[str, int]):
        self.axes = axes

    def encode(self, texte, normalize_embeddings=True):
        return axe(self.axes.get(texte, 10))


@pytest.fixture(scope="module")
def conn():
    schema = f"test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(URL, autocommit=True) as c:
        # L'extension va dans public, pas dans le schéma temporaire supprimé à la fin
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        c.execute(f"CREATE SCHEMA {schema}")
        c.execute(f"SET search_path TO {schema}, public")
        try:
            c.execute(SCHEMA_SQL)
            register_vector(c)
            with c.cursor() as cur:
                cur.executemany(
                    "INSERT INTO articles (num, contexte, texte, embedding) "
                    "VALUES (%s, %s, %s, %s)",
                    [(n, ctx, t, axe(i)) for n, ctx, t, i in ARTICLES],
                )
            yield c
        finally:
            c.execute(f"DROP SCHEMA {schema} CASCADE")


def nums(conn, ids):
    rows = conn.execute("SELECT id, num FROM articles WHERE id = ANY(%s)", (ids,))
    par_id = dict(rows.fetchall())
    return [par_id[i] for i in ids]


# --- lexical -------------------------------------------------------------------


def test_lexical_numero_exact_en_tete(conn):
    # 63-2 cite « l'article 63-1 » dans son texte, mais c'est 63-1 qui doit sortir premier
    assert nums(conn, lexical(conn, "Que prévoit l'article 63-1 ?"))[0] == "63-1"


def test_lexical_plein_texte_en_ou(conn):
    # Aucun article ne contient tous les mots : sans la réécriture en OU, 0 résultat
    res = nums(conn, lexical(conn, "Quel est le délai de prescription de l'action publique des délits ?"))
    assert res[0] == "8"


def test_lexical_aucun_terme_connu(conn):
    assert lexical(conn, "xyzzy plugh") == []


def test_lexical_uniquement_mots_vides(conn):
    # plainto_tsquery renvoie une requête vide : aucun article ne doit remonter.
    # Attention : « les » n'est pas un mot vide en français pour Postgres (il devient 'le').
    assert lexical(conn, "du des au aux") == []


def test_lexical_respecte_k(conn):
    assert len(lexical(conn, "procureur personne délit garde", k=2)) == 2


# --- vectoriel -------------------------------------------------------------------


def test_vector_plus_proche_voisin(conn):
    model = FakeModel({"corps retrouvé sans vie": 3})
    res = nums(conn, vector(conn, model, "corps retrouvé sans vie"))
    assert res[0] == "74"
    assert len(res) == len(ARTICLES)  # renvoie toujours k résultats, même non pertinents


# --- search (hybride) ----------------------------------------------------------------


def test_search_hybride_combine_les_deux(conn):
    # Lexical ne trouve que 8 (par son numéro), vectoriel met 74 en tête puis tous
    # les autres : 8 cumule les deux listes et passe devant, 74 suit.
    q = "art. 8"
    res = search(conn, FakeModel({q: 3}), q, mode="hybrid", k=2)
    assert [a["num"] for a in res] == ["8", "74"]


def test_search_renvoie_les_champs_dans_l_ordre(conn):
    q = "découverte d'un cadavre"
    res = search(conn, FakeModel({q: 3}), q, mode="hybrid", k=3)
    assert len(res) == 3
    assert res[0]["num"] == "74"
    assert set(res[0]) == {"num", "contexte", "texte"}
    assert "cadavre" in res[0]["texte"]


def test_search_lexical_sans_resultat(conn):
    assert search(conn, FakeModel({}), "xyzzy", mode="lexical") == []
