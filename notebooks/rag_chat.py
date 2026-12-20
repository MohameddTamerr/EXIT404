"""Connect the RAG demos to the project's configured chat provider."""

from pathlib import Path
from time import sleep

from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda

from app.adapters import OpenAICompatibleLLM, _rate_limit_retry_delay


def build_notebook_chat():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    provider = OpenAICompatibleLLM()
    roles = {"system": "system", "human": "user", "ai": "assistant"}

    def complete(prompt):
        messages = [
            {"role": roles[message.type], "content": message.content}
            for message in prompt.to_messages()
        ]
        for attempt in range(4):
            try:
                result = provider.client.chat.completions.create(
                    model=provider.name, messages=messages, temperature=0
                )
                break
            except provider.rate_limit_error as error:
                if attempt == 3:
                    raise
                delay = _rate_limit_retry_delay(error, attempt) + 1
                print(f"Chat provider rate limit reached. Retrying in {delay:.0f}s.")
                sleep(delay)
        answer = result.choices[0].message.content
        if not answer or not answer.strip():
            raise RuntimeError("The configured chat model returned an empty answer.")
        return answer

    return RunnableLambda(complete), provider.name
