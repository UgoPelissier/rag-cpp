import sys
import types

# app.py importe sentence_transformers (et donc torch) au niveau du module.
# Les tests n'en ont pas besoin : bge-m3 et le reranker ne sont chargés que dans
# le lifespan, que les tests n'exécutent pas, et sont remplacés par des faux.
# En CI, on évite ainsi d'installer torch.
try:
    import sentence_transformers  # noqa: F401
except ImportError:
    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = object
    stub.CrossEncoder = object
    sys.modules["sentence_transformers"] = stub
