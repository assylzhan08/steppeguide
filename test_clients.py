from embeddings_client import EmbeddingsClient
from llm_client import LLMClient

vector = EmbeddingsClient().embed(["Hello from Kazakhstan"])[0]
print("Embedding size:", len(vector))

answer = LLMClient().chat([{"role": "user", "content": "Say hello in one sentence."}])
print("LLM says:", answer)