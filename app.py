import os
import re
from contextlib import asynccontextmanager
from typing import Literal

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import APIConnectionError, APIError, OpenAI
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field, model_validator
from sentence_transformers import CrossEncoder, SentenceTransformer

from search import search

load_dotenv()
etat: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    etat["conn"] = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
    register_vector(etat["conn"])
    etat["model"] = SentenceTransformer("BAAI/bge-m3")
    etat["reranker"] = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        max_length=512,
        model_kwargs={"dtype": "float16"},
    )
    etat["llm"] = OpenAI(
        base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"]
    )
    yield
    etat["conn"].close()


app = FastAPI(title="RAG Code de procédure pénale", lifespan=lifespan)

SYSTEM = (
    "Tu aides des agents du ministère de la Justice. Réponds en français, uniquement à partir "
    "des articles fournis. Après chaque affirmation, cite l'article sous la forme [art. X]. "
    "Si les articles ne permettent pas de répondre, dis-le clairement au lieu de deviner."
)
CIT_RE = re.compile(r"\[art\.\s*([\d-]+)\]")

BATCH_SIZE = 4


class Question(BaseModel):
    question: str
    k: int = Field(5, ge=1, le=20)
    mode: Literal["lexical", "vector", "hybrid"] = "hybrid"
    cross_encoder_reranking: bool = False
    k_candidats: int = Field(10, ge=1, le=20)

    @model_validator(mode="after")
    def validate_question(self):
        if self.cross_encoder_reranking and self.mode != "hybrid":
            raise ValueError(
                "cross_encoder_reranking ne peut être activé qu'en mode hybrid"
            )
        if self.k_candidats < self.k:
            raise ValueError(
                f"k_candidats ({self.k_candidats}) doit être ≥ k ({self.k})"
            )
        return self


@app.post("/search")
def route_search(q: Question):
    return search(
        conn=etat["conn"],
        model=etat["model"],
        question=q.question,
        mode=q.mode,
        k_search=q.k_candidats,
        reranker=etat["reranker"] if q.cross_encoder_reranking else None,
        k_rerank=q.k,
        batch_size=BATCH_SIZE,
    )


@app.post("/ask")
def ask(q: Question):
    articles = search(
        conn=etat["conn"],
        model=etat["model"],
        question=q.question,
        mode=q.mode,
        k_search=q.k_candidats,
        reranker=etat["reranker"] if q.cross_encoder_reranking else None,
        k_rerank=q.k,
        batch_size=BATCH_SIZE,
    )
    contexte = "\n\n".join(f"[art. {a['num']}]\n{a['texte']}" for a in articles)
    try:
        rep = etat["llm"].chat.completions.create(
            model=os.environ["LLM_MODEL"],
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": f"Articles :\n{contexte}\n\nQuestion : {q.question}",
                },
            ],
        )
    except APIConnectionError as e:  # Ollama arrêté, réseau, timeout
        raise HTTPException(503, f"LLM injoignable : {e}") from e
    except APIError as e:
        raise HTTPException(502, f"Erreur du LLM : {e}") from e
    reponse = rep.choices[0].message.content if rep.choices else None
    if not reponse or not reponse.strip():
        raise HTTPException(502, "Le LLM a renvoyé une réponse vide")
    recuperes = {a["num"] for a in articles}
    cites = set(CIT_RE.findall(reponse))
    return {
        "reponse": reponse,
        "articles_cites": sorted(cites & recuperes),
        "citations_invalides": sorted(
            cites - recuperes
        ),  # garde-fou : article cité mais pas fourni
        "articles_recuperes": [a["num"] for a in articles],
    }
