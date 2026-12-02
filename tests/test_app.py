"""Tests de l'API FastAPI, avec une recherche et un LLM simulés."""

from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError, APIStatusError

import app as appmod

ARTICLES = [{"num": "63-1", "texte": "..."}, {"num": "63", "texte": "..."}]
RERANKER = object()  # tient lieu du CrossEncoder chargé dans le lifespan


class FakeLLM:
    """Imite client.chat.completions.create : renvoie un contenu ou lève une erreur."""

    def __init__(self, content=None, error=None, choices=True):
        self.appels = []

        def create(**kwargs):
            self.appels.append(kwargs)
            if error:
                raise error
            if not choices:
                return NS(choices=[])
            return NS(choices=[NS(message=NS(content=content))])

        self.chat = NS(completions=NS(create=create))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    appels_search = []

    def fake_search(**kwargs):
        appels_search.append(kwargs)
        return ARTICLES[: kwargs["k_rerank"]]

    monkeypatch.setattr(appmod, "search", fake_search)
    monkeypatch.setattr(appmod, "etat", {"conn": None, "model": None, "reranker": RERANKER})
    # Sans « with » : le lifespan (Postgres, bge-m3) n'est pas exécuté
    c = TestClient(appmod.app)
    c.appels_search = appels_search
    return c


def poser(client, llm, **body):
    appmod.etat["llm"] = llm
    return client.post("/ask", json={"question": "Droits en garde à vue ?", **body})


# --- /search -----------------------------------------------------------------


def test_search_valeurs_par_defaut(client):
    r = client.post("/search", json={"question": "q"})
    assert r.status_code == 200
    assert [a["num"] for a in r.json()] == ["63-1", "63"]
    (appel,) = client.appels_search
    assert appel["question"] == "q" and appel["mode"] == "hybrid"
    assert appel["k_rerank"] == 5 and appel["k_search"] == 10
    assert appel["reranker"] is None  # reranking désactivé par défaut


@pytest.mark.parametrize("mode", ["lexical", "vector", "hybrid"])
def test_search_modes_valides(client, mode):
    assert client.post("/search", json={"question": "q", "mode": mode}).status_code == 200
    assert client.appels_search[-1]["mode"] == mode


@pytest.mark.parametrize(
    "body",
    [
        {"question": "q", "mode": "nimporte"},
        {"question": "q", "k": 0},
        {"question": "q", "k": 21},
        {"question": "q", "k_candidats": 0},
        {"question": "q", "k_candidats": 21},
        {"question": "q", "k": 8, "k_candidats": 5},  # k_candidats < k
        {"question": "q", "mode": "lexical", "cross_encoder_reranking": True},
        {"question": "q", "mode": "vector", "cross_encoder_reranking": True},
        {},
    ],
)
def test_search_entrees_invalides(client, body):
    assert client.post("/search", json=body).status_code == 422


# --- reranking -------------------------------------------------------------------


@pytest.mark.parametrize("route", ["/search", "/ask"])
def test_reranking_active_transmet_le_reranker(client, route):
    appmod.etat["llm"] = FakeLLM("ok")
    body = {"question": "q", "cross_encoder_reranking": True, "k": 2, "k_candidats": 15}
    assert client.post(route, json=body).status_code == 200
    (appel,) = client.appels_search
    assert appel["reranker"] is RERANKER
    assert appel["mode"] == "hybrid"
    assert appel["k_search"] == 15 and appel["k_rerank"] == 2
    assert appel["batch_size"] == appmod.BATCH_SIZE


@pytest.mark.parametrize("route", ["/search", "/ask"])
def test_reranking_desactive_ne_transmet_pas_le_reranker(client, route):
    appmod.etat["llm"] = FakeLLM("ok")
    body = {"question": "q", "cross_encoder_reranking": False, "k_candidats": 15}
    assert client.post(route, json=body).status_code == 200
    (appel,) = client.appels_search
    assert appel["reranker"] is None
    assert appel["k_search"] == 15 and appel["k_rerank"] == 5


def test_reranking_hors_hybride_message_explicite(client):
    r = client.post(
        "/search", json={"question": "q", "mode": "vector", "cross_encoder_reranking": True}
    )
    assert r.status_code == 422
    assert "mode hybrid" in r.json()["detail"][0]["msg"]
    assert client.appels_search == []


def test_k_candidats_inferieur_a_k_message_explicite(client):
    r = client.post("/search", json={"question": "q", "k": 8, "k_candidats": 5})
    assert r.status_code == 422
    assert "k_candidats (5) doit être ≥ k (8)" in r.json()["detail"][0]["msg"]


# --- /ask : cas nominal --------------------------------------------------------


def test_ask_citations_valides_et_invalides(client):
    llm = FakeLLM("Droit au silence [art. 63-1]. Voir aussi [art. 999] et [art.63].")
    r = poser(client, llm)
    assert r.status_code == 200
    j = r.json()
    assert j["articles_cites"] == ["63", "63-1"]
    assert j["citations_invalides"] == ["999"]
    assert j["articles_recuperes"] == ["63-1", "63"]


def test_ask_envoie_les_articles_au_llm(client):
    llm = FakeLLM("ok")
    poser(client, llm)
    (appel,) = llm.appels
    assert appel["model"] == "test-model"
    prompt = appel["messages"][1]["content"]
    assert "[art. 63-1]" in prompt and "Droits en garde à vue ?" in prompt


def test_ask_sans_citation(client):
    j = poser(client, FakeLLM("Les articles fournis ne permettent pas de répondre.")).json()
    assert j["articles_cites"] == [] and j["citations_invalides"] == []


# --- /ask : erreurs du LLM ----------------------------------------------------------


@pytest.mark.parametrize("llm", [FakeLLM(None), FakeLLM("  \n"), FakeLLM(choices=False)])
def test_ask_reponse_vide(client, llm):
    r = poser(client, llm)
    assert r.status_code == 502
    assert "vide" in r.json()["detail"]


def test_ask_llm_injoignable(client):
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    r = poser(client, FakeLLM(error=APIConnectionError(request=req)))
    assert r.status_code == 503
    assert "injoignable" in r.json()["detail"]


def test_ask_erreur_du_serveur_llm(client):
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    resp = httpx.Response(404, request=req, json={"error": "model not found"})
    erreur = APIStatusError("model not found", response=resp, body=None)
    r = poser(client, FakeLLM(error=erreur))
    assert r.status_code == 502
    assert "Erreur du LLM" in r.json()["detail"]
