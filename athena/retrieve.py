import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path

DB_DIR = Path(__file__).parent / "chroma_db"

_model = None
_collection = None


def get_model():
    """Load the embedding model once and reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def get_collection():
    """Load the Chroma collection once and reuse it."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(DB_DIR))
        _collection = client.get_or_create_collection(name="study_notes")
    return _collection


def retrieve(query: str, k: int = 5):
    """Embed the query and find the top-k most similar chunks from Chroma."""
    model = get_model()
    collection = get_collection()

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "page": results["metadatas"][0][i]["page"],
            "distance": results["distances"][0][i],
        })
    return chunks


if __name__ == "__main__":
    query = input("Ask a question about your notes: ")
    results = retrieve(query, k=5)

    print(f"\nTop {len(results)} results:\n")
    for i, r in enumerate(results, start=1):
        print(f"{i}. [{r['source']}, page {r['page']}] (distance: {r['distance']:.4f})")
        print(f"   {r['text'][:150]}...\n")