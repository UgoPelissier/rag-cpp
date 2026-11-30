# RAG hybride sur le Code de procédure pénale

Prototype de recherche et de réponse sur le Code de procédure pénale : on pose une question en langage naturel, le système retrouve les articles pertinents et un LLM local rédige une réponse qui cite ses sources. L'objectif est de comparer trois méthodes de recherche (lexicale, vectorielle, hybride) sur un jeu de test, et d'en analyser les erreurs.

## Architecture

```
Question ──► recherche lexicale (Postgres full-text + numéro exact) ─┐
         └─► recherche vectorielle (bge-m3 + pgvector) ──────────────┴─► fusion RRF ─► top 5 ─► LLM ─► réponse + citations vérifiées
```

- **Corpus** : articles en vigueur de la partie législative du Code de procédure pénale (titre préliminaire et livre Ier, articles 1 à 230), issus du jeu de données [`louisbrulenaudet/code-procedure-penale`](https://huggingface.co/datasets/louisbrulenaudet/code-procedure-penale) (export Légifrance, licence Apache-2.0).
- **Découpage** : un article = un chunk, pour suivre la structure du droit. Les titres de section sont ajoutés au texte encodé, pour donner le sujet de l'article.
- **Embeddings** : [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3), multilingue, open-weight, exécuté en local (1 024 dimensions, vecteurs normalisés).
- **Base** : PostgreSQL 16 avec [pgvector](https://github.com/pgvector/pgvector), dans Docker. Texte, index plein texte (`tsvector` en français, index GIN) et vecteurs (index HNSW, distance cosinus) dans la même table.
- **Recherche hybride** :
  - lexicale : correspondance exacte sur le numéro d'article cité dans la question, puis recherche plein texte en OU classée par `ts_rank_cd` ;
  - vectorielle : plus proches voisins par distance cosinus ;
  - fusion par Reciprocal Rank Fusion (k = 60).
- **Génération** : LLM local via [Ollama](https://ollama.com), appelé au format d'API compatible OpenAI (changer de fournisseur revient à changer `LLM_BASE_URL`). Température 0,1 ; le prompt impose de citer au format `[art. X]` et autorise à répondre « je ne sais pas ».
- **Garde-fou** : chaque article cité dans la réponse est comparé aux articles réellement fournis au LLM ; les citations hors contexte sont signalées dans `citations_invalides`.
- **API** : FastAPI, avec `/search` (recherche seule) et `/ask` (recherche + réponse).

## Structure

```
├── docker-compose.yml   # Postgres 16 + pgvector
├── schema.sql           # table articles, index HNSW, GIN, B-tree
├── ingest.py            # chargement, filtrage, embeddings, insertion
├── search.py            # recherche lexicale, vectorielle, hybride (RRF)
├── app.py               # API FastAPI : /search et /ask
├── eval/
│   ├── questions.json   # jeu de test : question, articles attendus, type
│   └── eval.py          # recall@5, MRR et échecs par mode de recherche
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
```

## Évaluation de la recherche

Jeu de test : <!-- À COMPLÉTER : nombre --> questions écrites à la main, avec l'article attendu vérifié dans le texte, réparties en trois types :
- **numero** : la question cite un numéro d'article (« Que prévoit l'article 63-1 ? ») ;
- **paraphrase** : la question est formulée sans reprendre les mots de l'article ;
- **mots_cles** : la question utilise les termes juridiques de l'article.

Métriques : **recall@5** (part des questions dont un article attendu figure dans les 5 premiers résultats, ceux qu'on donne au LLM) et **MRR** (moyenne de 1 / rang du premier article attendu).

<!-- À COMPLÉTER avec la sortie de python eval/eval.py -->

| Mode | recall@5 | MRR | numero | paraphrase | mots_cles |
|---|---|---|---|---|---|
| Lexicale | | | | | |
| Vectorielle | | | | | |
| Hybride (RRF) | | | | | |

## Ce que j'ai observé

- **Le plein texte de Postgres coupe les numéros d'articles.** `to_tsvector('french', 'article 63-1')` donne les tokens `63` et `-1` : le tiret est lu comme un signe moins.
- **Le numéro d'un article n'apparaît pas dans son propre texte.** La recherche plein texte ne peut donc pas trouver l'article 63-1 par son numéro, seulement les articles qui le citent. D'où la correspondance exacte sur la colonne `num`.
- **`plainto_tsquery` relie tous les mots par un ET.** Sur une question en langage naturel (« Quels droits pour une personne placée en garde à vue ? »), aucune phrase ne contient tous les termes, y compris « quel » : 0 résultat. La requête est réécrite en OU et classée par `ts_rank_cd`.
- **La racinisation crée des faux positifs.** « garder » et « garde » ont la même racine (`gard`) : une phrase sur le droit de garder le silence remonte sur une question de garde à vue.
- **La recherche vectorielle renvoie toujours k résultats**, même quand aucun n'est pertinent : elle ne sait pas dire « rien trouvé ».
- <!-- À COMPLÉTER : ce que montrent les échecs de eval.py (articles voisins confondus, articles longs, etc.) -->
- <!-- À COMPLÉTER : comportement du LLM (format des citations, citations invalides, question hors corpus, latence) -->

## Limites et suites

- **Jeu de test petit et écrit par moi** : un écart d'une question change le recall de plusieurs points. Il faudrait des questions réelles, annotées par des greffiers ou des magistrats.
- **Génération non évaluée** : seule la recherche est mesurée. Piste : vérifier la fidélité de chaque affirmation à l'article cité, avec des contrôles automatiques et un LLM-as-a-judge calibré sur des annotations humaines.
- **Pas de re-ranking** : un cross-encoder (`BAAI/bge-reranker-v2-m3`) sur les 20 premiers candidats devrait améliorer le MRR.
- **Articles longs** : un seul vecteur par article dilue le sens des articles qui traitent de plusieurs sujets.
- **Versions dans le temps** : seules les versions en vigueur sont indexées, alors que la loi applicable dépend souvent de la date des faits.
- **Corpus limité** au titre préliminaire et au livre Ier de la partie législative.
- **Pas prêt pour la production** : une seule connexion à la base (pas de pool), pas de gestion des erreurs ni de délai maximum pour le LLM, pas de streaming, pas d'authentification ni de cloisonnement des documents par droits d'accès, pas d'observabilité (traces, coûts, retours utilisateurs).
