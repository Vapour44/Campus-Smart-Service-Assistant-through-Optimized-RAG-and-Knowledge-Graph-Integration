from dataclasses import dataclass
from pathlib import Path

from .config import CORPUS_ID, DATA_DIR, MODEL_ID, MODEL_REVISION, TOP_K
from .embeddings import embed
from .schemas import Source
from .storage import active_version, chroma_client, collection_name


@dataclass
class Evidence:
    text: str
    metadata: dict
    score: float
    score_type: str = "dense_cosine"

    def source(self) -> Source:
        return Source(id=self.metadata["source_id"], title=self.metadata["title"],
                      url=self.metadata.get("url") or None, pdf_page=self.metadata["pdf_page"],
                      printed_page=self.metadata.get("printed_page") or None,
                      location=self.metadata["location"],
                      academic_session=self.metadata.get("academic_session") or None)


def eligible(evidence: Evidence) -> bool:
    return (evidence.metadata.get("corpus_id") == CORPUS_ID
            and evidence.metadata.get("rights_verified") is True
            and evidence.metadata.get("llm_allowed") is True
            and evidence.metadata.get("embedding_model") == MODEL_ID
            and evidence.metadata.get("model_revision") == MODEL_REVISION)


def retrieve(query: str, data_dir: Path = DATA_DIR, top_k: int = TOP_K) -> list[Evidence]:
    version = active_version(data_dir)
    if not version:
        return []
    collection = chroma_client(data_dir).get_collection(collection_name(version), embedding_function=None)
    if not collection.count():
        return []
    results = collection.query(
        query_embeddings=embed([query]), n_results=min(top_k, collection.count()),
        where={"$and": [{"corpus_id": CORPUS_ID}, {"rights_verified": True},
                        {"llm_allowed": True}, {"embedding_model": MODEL_ID}, {"model_revision": MODEL_REVISION}]},
        include=["documents", "metadatas", "distances"],
    )
    # Chroma cosine distance = 1 - cosine similarity. Scores are not probabilities.
    evidence = []
    for text, metadata, distance in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        passage = Evidence(text, metadata, 1.0 - distance)
        if eligible(passage):
            evidence.append(passage)
    return evidence
