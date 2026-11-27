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
    """Read the metadata header (with or without the opening ---) and the body."""
    text = open(path, encoding="utf-8-sig").read().replace("\r\n", "\n").strip()
    lines = text.split("\n")
    meta = {}
    i = 0
    if lines and lines[0].strip() == "---":
        i = 1
    while i < len(lines):
        line = lines[i].strip()
        if line == "---":
            i += 1
            break
        if line.startswith("#"):
            break
        match = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if match:
            meta[match.group(1)] = match.group(2)
        i += 1
    body = "\n".join(lines[i:]).strip()
    meta.setdefault("title", os.path.splitext(os.path.basename(path))[0])
    return meta, body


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
        title = meta["title"]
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
    