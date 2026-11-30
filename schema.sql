CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE articles (
    id        SERIAL PRIMARY KEY,
    num       TEXT NOT NULL,          -- ex. '63-1'
    contexte  TEXT,                   -- titres de livre / chapitre / section
    texte     TEXT NOT NULL,
    embedding vector(1024),           -- dimension de bge-m3
    tsv       tsvector GENERATED ALWAYS AS (
                  to_tsvector('french', coalesce(contexte, '') || ' ' || texte)
              ) STORED
);

CREATE INDEX ON articles USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON articles USING gin (tsv);
CREATE INDEX ON articles (num);