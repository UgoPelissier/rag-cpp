"""Tests de l'API FastAPI, avec une recherche et un LLM simulés."""

from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError, APIStatusError

import app as appmod

ARTICLES = [{"num": "63-1", "texte": "..."}, {"num": "63", "texte": "..."}]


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

    def fake_search(conn, model, question, mode, k):
        appels_search.append({"question": question, "mode": mode, "k": k})
        return ARTICLES[:k]

    monkeypatch.setattr(appmod, "search", fake_search)
    monkeypatch.setattr(appmod, "etat", {"conn": None, "model": None})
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
    assert client.appels_search == [{"question": "q", "mode": "hybrid", "k": 5}]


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
        {},
    ],
)
def test_search_entrees_invalides(client, body):
    assert client.post("/search", json=body).status_code == 422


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
