import os
from functools import lru_cache

from .config import MODEL_ID, MODEL_REVISION


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    # Dense embeddings only, as specified for Configuration A.
    return SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device=os.getenv("EMBEDDING_DEVICE", "cpu"))


def embed(texts: list[str]) -> list[list[float]]:
    vectors = get_model().encode(texts, normalize_embeddings=True, batch_size=8,
                                 show_progress_bar=False)
    if vectors.shape[1] != 1024:
        raise RuntimeError("Unexpected BGE-M3 embedding dimension")
    return vectors.tolist()
