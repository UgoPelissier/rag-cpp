import os
import re

import psycopg
from datasets import load_dataset
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()

# ⚠️ Adapter ces noms de colonnes après l'inspection de l'étape 2.1
COL_NUM, COL_TEXTE, COL_CONTEXTE, COL_ETAT = "num", "texte", "fullSectionsTitre", "etat"


def garder(row) -> bool:
    num = (row.get(COL_NUM) or "").strip()
    if not num or not num[0].isdigit():  # exclut R, D, A, L…
        return False
    if row.get(COL_ETAT) and row[COL_ETAT] != "VIGUEUR":
        return False
    premier = int(re.match(r"\d+", num).group())
    return premier <= 230


ds = load_dataset("louisbrulenaudet/code-procedure-penale", split="train")
rows = [r for r in ds if garder(r)]
print(f"{len(rows)} articles retenus")

# Le texte embarqué contient le numéro et le contexte : ça aide la recherche vectorielle
docs = [
    f"Article {r[COL_NUM]}. {r.get(COL_CONTEXTE) or ''}\n{r[COL_TEXTE]}" for r in rows
]

model = SentenceTransformer("BAAI/bge-m3")
emb = model.encode(
    docs, batch_size=16, normalize_embeddings=True, show_progress_bar=True
)

with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    register_vector(conn)
    with conn.cursor() as cur:
        cur.execute("TRUNCATE articles RESTART IDENTITY")
        cur.executemany(
            "INSERT INTO articles (num, contexte, texte, embedding) VALUES (%s, %s, %s, %s)",
            [
                (r[COL_NUM], r.get(COL_CONTEXTE), r[COL_TEXTE], e)
                for r, e in zip(rows, emb)
            ],
        )
    conn.commit()
print("Ingestion terminée")
