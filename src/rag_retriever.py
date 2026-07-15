import logging
import os
from typing import List, Tuple
from langchain_chroma import Chroma  # type: ignore
from langchain_huggingface import HuggingFaceEmbeddings  # type: ignore


from .models import BacklogItem

logger = logging.getLogger("backlog_assistant.rag")

# Persistent directory for Chroma DB (sibling to src/)
CHROMA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chroma_db"))


class BacklogRetriever:
    """Backlog retriever backed by ChromaDB and HuggingFace embeddings.

    This stores each BacklogItem as a text document in a persistent Chroma
    collection. Metadata contains the original backlog item dict so we can
    reconstruct BacklogItem objects on retrieval.
    """

    def __init__(self, backlog_items: List[BacklogItem] = None, collection_name: str = "backlog_items"):
        self.items = backlog_items or []
        self._id_map = {item.id: item for item in self.items}

        # Embedding function (sentence-transformers equivalent)
        self._embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        # Initialize Chroma vector store with persistence
        self._chroma = Chroma(persist_directory=CHROMA_DIR, embedding_function=self._embedding, collection_name=collection_name)

        # If initial backlog provided, upsert into the collection (ids used to avoid duplicates)
        if self.items:
            texts = [item.to_text() for item in self.items]
            metadatas = [item.to_dict() for item in self.items]
            ids = [item.id for item in self.items]
            try:
                # add_texts will upsert when ids are provided for an existing persistent collection
                self._chroma.add_texts(texts, metadatas=metadatas, ids=ids)
                logger.info("Chroma RAG index upserted with %d item(s).", len(self.items))
            except Exception:
                logger.exception("Failed to upsert backlog items into Chroma.")

    def retrieve(self, query_text: str, top_k: int = 3, min_score: float = 0.08) -> List[Tuple[BacklogItem, float]]:
        """Retrieve top_k BacklogItems relevant to query_text from Chroma.

        Returns a list of tuples (BacklogItem, score). Documents with score
        below min_score are filtered out.
        """
        try:
            results = self._chroma.similarity_search_with_score(query_text, k=top_k)
            logger.info("Chroma RAG index queried with %d item(s).", len(results))
        except Exception:
            logger.exception("Chroma similarity search failed.")
            return []

        out: List[Tuple[BacklogItem, float]] = []
        for doc, score in results:
            meta = getattr(doc, "metadata", {}) or {}
            item_dict = meta.get("item")
            logger.info("results:")
            logger.info(meta)
            if meta:
                try:
                    item = BacklogItem(**meta)
                except Exception:
                    # If reconstruction fails, skip
                    logger.warning("Failed to reconstruct BacklogItem from metadata for id=%s", meta.get("id"))
                    continue
                if score >= min_score:
                    out.append((item, float(score)))

        return out
