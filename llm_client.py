import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class LLMClient:
    """Sends messages to the AI and returns its text answer."""

    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("BASE_URL"),
            api_key=os.getenv("API_KEY"),
            timeout=120,
            max_retries=2,
        )
        self.model = os.getenv("CHAT_MODEL")

    def chat(self, messages, temperature=0.2):
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature
        )
        return response.choices[0].message.content