from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

# « article 63-1 », « art. 706-73 », « l'article 144 »…
ART_RE = re.compile(r"\bart(?:icle)?s?\.?\s*(\d+(?:-\d+)*)", re.IGNORECASE)


def contexte_court(contexte: str | None, niveaux: int = 2) -> str:
    """Décode les entités HTML et ne garde que les derniers niveaux de titres."""
    if not contexte:
        return ""
    return " > ".join(html.unescape(contexte).split(" > ")[-niveaux:])


def lexical(conn, question: str, k: int = 10) -> list[int]:
    ids: list[int] = []
    # 1) Correspondance exacte sur le numéro d'article cité dans la question
    nums = ART_RE.findall(question)
    if nums:
        rows = conn.execute(
            "SELECT id FROM articles WHERE num = ANY(%s)", (nums,)
        ).fetchall()
        ids += [r[0] for r in rows]
    # 2) Full-text en OU : plainto_tsquery met un ET entre tous les mots,
    #    ce qui ne renvoie presque rien sur une question en langage naturel
    rows = conn.execute(
        """
        WITH q AS (
            SELECT replace(plainto_tsquery('french', %s)::text, '&', '|')::tsquery AS query
        )
        SELECT id FROM articles, q
        WHERE tsv @@ q.query
        ORDER BY ts_rank_cd(tsv, q.query) DESC
        LIMIT %s
        """,
        (question, k),
    ).fetchall()
    ids += [r[0] for r in rows if r[0] not in ids]
    return ids[:k]


def vector(conn, model, question: str, k: int = 10) -> list[int]:
    q = model.encode(question, normalize_embeddings=True)
    rows = conn.execute(
        "SELECT id FROM articles ORDER BY embedding <=> %s LIMIT %s", (np.asarray(q), k)
    ).fetchall()
    return [r[0] for r in rows]


def rrf(listes: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion : score = somme de 1 / (k + rang)."""
    scores: dict[int, float] = {}
    for liste in listes:
        for rang, doc_id in enumerate(liste, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rang)
    return sorted(scores, key=scores.get, reverse=True)


def search(
    conn,
    model,
    question: str,
    mode: str = "hybrid",
    k_search: int = 10,
    reranker: CrossEncoder | None = None,
    k_rerank: int = 5,
    batch_size: int = 4,
) -> list[dict]:
    if mode == "lexical":
        ids = lexical(conn, question)
    elif mode == "vector":
        ids = vector(conn, model, question)
    elif mode == "hybrid":
        ids = rrf([lexical(conn, question), vector(conn, model, question)])
    else:
        raise ValueError(f"mode inconnu {mode!r}")
    ids = ids[:k_search]
    if not ids:
        return []
    rows = conn.execute(
        "SELECT id, num, contexte, texte FROM articles WHERE id = ANY(%s)", (ids,)
    ).fetchall()
    par_id = {r[0]: r for r in rows}
    articles = [
        {"num": par_id[i][1], "contexte": par_id[i][2], "texte": par_id[i][3]}
        for i in ids
    ]
    if reranker is not None:
        scores = reranker.predict(
            [
                (
                    question,
                    f"Article {art['num']}. {contexte_court(art['contexte'])}\n{art['texte']}",
                )
                for art in articles
            ],
            batch_size=batch_size,
        )
        return [articles[i] for i in np.argsort(scores)[::-1][:k_rerank]]
    return articles[:k_rerank]
