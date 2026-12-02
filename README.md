# RAG hybride sur le Code de procédure pénale

Prototype de recherche et de réponse sur le Code de procédure pénale : on pose une question en langage naturel, le système retrouve les articles pertinents et un LLM local rédige une réponse qui cite ses sources. L'objectif est de comparer trois méthodes de recherche (lexicale, vectorielle, hybride), avec ou sans reranking par cross-encoder, sur un jeu de test, et d'en analyser les erreurs.

## Architecture

```
Question ──► recherche lexicale (Postgres full-text + numéro exact) ─┐
         └─► recherche vectorielle (bge-m3 + pgvector) ──────────────┴─► fusion RRF ─► top 10 ─► reranking cross-encoder (optionnel) ─► top 5 ─► LLM ─► réponse + citations vérifiées
```

- **Corpus** : articles en vigueur de la partie législative du Code de procédure pénale (titre préliminaire et livre Ier, articles 1 à 230), issus du jeu de données [`louisbrulenaudet/code-procedure-penale`](https://huggingface.co/datasets/louisbrulenaudet/code-procedure-penale) (export Légifrance, licence Apache-2.0).
- **Découpage** : un article = un chunk, pour suivre la structure du droit. Les titres de section sont ajoutés au texte encodé, pour donner le sujet de l'article.
- **Embeddings** : [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3), multilingue, open-weight, exécuté en local (1 024 dimensions, vecteurs normalisés).
- **Base** : PostgreSQL 16 avec [pgvector](https://github.com/pgvector/pgvector), dans Docker. Texte, index plein texte (`tsvector` en français, index GIN) et vecteurs (index HNSW, distance cosinus) dans la même table.
- **Recherche hybride** :
  - lexicale : correspondance exacte sur le numéro d'article cité dans la question, puis recherche plein texte en OU classée par `ts_rank_cd` ;
  - vectorielle : plus proches voisins par distance cosinus ;
  - fusion par Reciprocal Rank Fusion (k = 60).
- **Reranking (optionnel, mode hybride uniquement)** : le cross-encoder [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) note chaque paire (question, article) parmi les 10 meilleurs candidats de la recherche hybride et garde les 5 premiers. Le texte noté est `Article N. <deux derniers niveaux de titres>` suivi du texte de l'article : le numéro, absent du texte lui-même, permet de reconnaître les questions qui citent un article. Chargé en float16 (environ 1,1 Go de mémoire GPU), entrées tronquées à 512 tokens, lots de 4 paires.
- **Génération** : LLM local via [Ollama](https://ollama.com), appelé au format d'API compatible OpenAI (changer de fournisseur revient à changer `LLM_BASE_URL`). Température 0,1 ; le prompt impose de citer au format `[art. X]` et autorise à répondre « je ne sais pas ».
- **Garde-fou** : chaque article cité dans la réponse est comparé aux articles réellement fournis au LLM ; les citations hors contexte sont signalées dans `citations_invalides`.
- **API** : FastAPI, avec `/search` (recherche seule) et `/ask` (recherche + réponse). Paramètres : `question`, `mode` (`lexical`, `vector` ou `hybrid`, par défaut), `k` (articles renvoyés, 5 par défaut), `cross_encoder_reranking` (désactivé par défaut, mode `hybrid` seulement) et `k_candidats` (candidats passés au reranker, 10 par défaut, au moins égal à `k`).

## Structure

```
├── docker-compose.yml   # Postgres 16 + pgvector
├── schema.sql           # table articles, index HNSW, GIN, B-tree
├── ingest.py            # chargement, filtrage, embeddings, insertion
├── search.py            # recherche lexicale, vectorielle, hybride (RRF), reranking
├── app.py               # API FastAPI : /search et /ask
├── eval/
│   ├── questions.json   # jeu de test : question, articles attendus, type
│   └── eval.py          # recall@5, MRR et échecs par mode de recherche
├── tests/               # tests unitaires, API et intégration Postgres (pytest)
└── .github/workflows/   # CI : ruff + pytest avec un service Postgres/pgvector
```

## Lancer le projet

Prérequis : Python 3.11 ou 3.12, Docker, [Ollama](https://ollama.com) avec un modèle téléchargé.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # puis adapter LLM_MODEL au modèle installé

docker compose up -d            # base Postgres + pgvector
python ingest.py                # corpus + embeddings (quelques minutes sur CPU)
python eval/eval.py             # évaluation de la recherche
uvicorn app:app --reload        # API sur http://localhost:8000/docs
```

Exemple :

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Quels droits pour une personne placée en garde à vue ?"}'

# avec reranking par cross-encoder
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Quels droits pour une personne placée en garde à vue ?", "cross_encoder_reranking": true}'
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest                                          # tests unitaires et API (sans base)
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag pytest   # + intégration Postgres
ruff check .
```

Les tests simulent le LLM et le modèle d'embeddings : ni Ollama, ni bge-m3, ni torch ne sont nécessaires. Les tests d'intégration créent leurs tables dans un schéma temporaire, supprimé à la fin, et peuvent donc tourner sur la base de développement. La CI GitHub Actions lance `ruff check` puis `pytest` (Python 3.11 et 3.12) à chaque push sur `main` et sur chaque pull request.

## Évaluation de la recherche

Jeu de test : 18 questions écrites à la main, avec l'article attendu vérifié dans le texte, réparties en trois types (5 numero, 8 paraphrase, 5 mots_cles) :
- **numero** : la question cite un numéro d'article (« Que prévoit l'article 63-1 ? ») ;
- **paraphrase** : la question est formulée sans reprendre les mots de l'article ;
- **mots_cles** : la question utilise les termes juridiques de l'article.

Métriques : **recall@5** (part des questions dont un article attendu figure dans les 5 premiers résultats, ceux qu'on donne au LLM) et **MRR** (moyenne de 1 / rang du premier article attendu).

| Mode | recall@5 | MRR | numero | paraphrase | mots_cles |
|---|---|---|---|---|---|
| Lexicale | 0.44 | 0.42 | 5/5 | 1/8 | 2/5 |
| Vectorielle | 0.89 | 0.65 | 3/5 | 8/8 | 5/5 |
| Hybride (RRF) | 0.83 | 0.57 | 5/5 | 5/8 | 5/5 |
| Hybride + reranking | **0.94** | **0.82** | 5/5 | 7/8 | 5/5 |S
