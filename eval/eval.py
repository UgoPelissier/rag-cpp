import json
import os
import sys
from collections import defaultdict

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search import search

load_dotenv()
K = 5
with open(os.path.join(os.path.dirname(__file__), "questions.json")) as f:
    questions = json.load(f)
conn = psycopg.connect(os.environ["DATABASE_URL"])
register_vector(conn)
model = SentenceTransformer("BAAI/bge-m3")

for mode in ["lexical", "vector", "hybrid"]:
    hits, rr = [], []
    par_type = defaultdict(list)
    for q in questions:
        nums = [r["num"] for r in search(conn, model, q["question"], mode, k=K)]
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
        f"{mode:8s} recall@{K} = {sum(hits)/len(hits):.2f}  MRR = {sum(rr)/len(rr):.2f}  ({detail})"
    )
