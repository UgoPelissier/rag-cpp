import sys
import types

# app.py importe sentence_transformers (et donc torch) au niveau du module.
# Les tests n'en ont pas besoin : le modèle n'est chargé que dans le lifespan,
# que les tests n'exécutent pas. En CI, on évite ainsi d'installer torch.
try:
    import sentence_transformers  # noqa: F401
except ImportError:
    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = object
    sys.modules["sentence_transformers"] = stub
