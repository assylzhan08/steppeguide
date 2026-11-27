import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class EmbeddingsClient:
    """Turns a list of texts into a list of vectors (lists of numbers)."""

    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("BASE_URL"),
            api_key=os.getenv("API_KEY"),
            timeout=60,
            max_retries=2,
        )
        self.model = os.getenv("EMBED_MODEL")

    def embed(self, texts):
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]