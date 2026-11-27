from qdrant_client import QdrantClient
from embeddings_client import EmbeddingsClient

db = QdrantClient(url="http://localhost:6333")
question = "Where can I go hiking in the mountains in summer?"
vector = EmbeddingsClient().embed([question])[0]
for hit in db.query_points("steppeguide", query=vector, limit=3).points:
    print(round(hit.score, 3), "|", hit.payload.get("title", "?"), "|", hit.payload["text"][:60])