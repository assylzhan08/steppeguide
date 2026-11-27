import glob
import os
import re
import uuid

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from embeddings_client import EmbeddingsClient

load_dotenv()

COLLECTION = "steppeguide"
DIM = int(os.getenv("EMBED_DIM"))
db = QdrantClient(url="http://localhost:6333")
embedder = EmbeddingsClient()


def read_file(path):
    """Split the header block (metadata) from the text."""
    text = open(path, encoding="utf-8").read()
    meta, body = {}, text
    if text.startswith("---"):
        _, header, body = text.split("---", 2)
        for line in header.strip().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
    return meta, body.strip()


def make_chunks(body, max_chars=900):
    """One chunk per '## ' section. Very long sections are cut into pieces."""
    chunks = []
    for section in re.split(r"\n(?=## )", body):
        section = section.strip()
        if not section:
            continue
        for start in range(0, len(section), max_chars):
            chunks.append(section[start:start + max_chars])
    return chunks


def main():
    if db.collection_exists(COLLECTION):
        db.delete_collection(COLLECTION)
    db.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=DIM, distance=Distance.COSINE),
    )
    db.create_payload_index(COLLECTION, field_name="region", field_schema="keyword")
    db.create_payload_index(COLLECTION, field_name="category", field_schema="keyword")

    points, doc_count = [], 0
    for path in sorted(glob.glob("data/raw/*.md")):
        meta, body = read_file(path)
        chunks = make_chunks(body)
        if not chunks:
            continue
        doc_count += 1
        title = meta.get("title", os.path.basename(path))
        texts = [f"{title}: {chunk}" for chunk in chunks]
        vectors = embedder.embed(texts)
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{meta.get('id', path)}-{i}"))
            payload = {**meta, "text": chunk, "chunk": i}
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))
        print(f"  {title}: {len(chunks)} chunks")

    db.upsert(COLLECTION, points=points)
    print(f"{doc_count} documents -> {len(points)} chunks uploaded")


if __name__ == "__main__":
    main()