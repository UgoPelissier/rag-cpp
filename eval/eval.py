import json
import os
import sys
from collections import defaultdict

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import CrossEncoder, SentenceTransformer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search import search

load_dotenv()
K_CANDIDATS = 10
K = 5
BATCH_SIZE = 4
with open(os.path.join(os.path.dirname(__file__), "questions.json")) as f:
    questions = json.load(f)
conn = psycopg.connect(os.environ["DATABASE_URL"])
register_vector(conn)
model = SentenceTransformer("BAAI/bge-m3")
reranker = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",
    max_length=512,
    model_kwargs={"dtype": "float16"},
)

for mode in ["lexical", "vector", "hybrid", "hybrid+rerank"]:
    hits, rr = [], []
    par_type = defaultdict(list)
    for q in questions:
        articles = search(
            conn=conn,
            model=model,
            question=q["question"],
            mode=mode.removesuffix("+rerank"),
            k_search=K_CANDIDATS,
            reranker=reranker if mode.endswith("+rerank") else None,
            k_rerank=K,
            batch_size=BATCH_SIZE,
        )
        nums = [r["num"] for r in articles]
        rangs = [i + 1 for i, n in enumerate(nums) if n in q["attendus"]]
        hit = bool(rangs)
        hits.append(hit)
        rr.append(1 / rangs[0] if rangs else 0.0)
        par_type[q["type"]].append(hit)
        if not hit:
            print(
                f"  [{mode}] RATÉ : {q['question']!r} → {nums} (attendu {q['attendus']})"
            )
    detail = ", ".join(f"{t} {sum(v)}/{len(v)}" for t, v in par_type.items())
    print(
        f"{mode:15s} recall@{K} = {sum(hits)/len(hits):.2f}  MRR = {sum(rr)/len(rr):.2f}  ({detail})"
    )
