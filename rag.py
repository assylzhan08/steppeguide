from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from embeddings_client import EmbeddingsClient
from llm_client import LLMClient

COLLECTION = "steppeguide"
SCORE_THRESHOLD = 0.55   # weaker matches count as "no data"
NO_ANSWER = "I don't have that information in my travel notes."

db = QdrantClient(url="http://localhost:6333")
embedder = EmbeddingsClient()
llm = LLMClient()

SYSTEM_PROMPT = """You are SteppeGuide, a travel assistant for Kazakhstan.
Answer ONLY using the CONTEXT. Do not use outside knowledge.
Cite the sources you use like [1], [2].
If the context does not contain the answer, reply exactly:
"I don't have that information in my travel notes."
Keep the answer short and practical."""


def retrieve(question, region=None, top_k=5, threshold=SCORE_THRESHOLD):
    """Turn the question into a vector and find the closest chunks."""
    vector = embedder.embed([question])[0]
    query_filter = None
    if region:
        query_filter = Filter(
            must=[FieldCondition(key="region", match=MatchValue(value=region))]
        )
    hits = db.query_points(
        COLLECTION, query=vector, limit=top_k, query_filter=query_filter
    ).points
    return [h for h in hits if h.score >= threshold]


def answer(question, region=None, top_k=5, threshold=SCORE_THRESHOLD):
    hits = retrieve(question, region, top_k, threshold)
    if not hits:
        return {"answer": NO_ANSWER, "sources": []}

    context = "\n\n".join(
        f"[{i + 1}] ({h.payload.get('title', '?')}) {h.payload['text']}"
        for i, h in enumerate(hits)
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"},
    ]
    reply = llm.chat(messages, temperature=0.2)
    sources = [
        {
            "n": i + 1,
            "title": h.payload.get("title", "?"),
            "region": h.payload.get("region", ""),
            "text": h.payload["text"],
            "score": h.score,
        }
        for i, h in enumerate(hits)
    ]
    return {"answer": reply, "sources": sources}


if __name__ == "__main__":
    for q in ["What is the best time to visit Charyn Canyon?",
              "What is the stock price of Apple?"]:
        result = answer(q)
        print("Q:", q)
        print("A:", result["answer"])
        print("Sources:", [(s["title"], round(s["score"], 2)) for s in result["sources"]])
        print()