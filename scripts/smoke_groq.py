import time

from groq import Groq

from rag_assistant.config import get_settings


def main() -> None:
    settings = get_settings()
    client = Groq(api_key=settings.groq_api_key.get_secret_value())

    start = time.perf_counter()
    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "user", "content": "Reply with exactly: ready"}],
        max_tokens=200,
    )
    elapsed = time.perf_counter() - start

    print("Model  :", settings.groq_model)
    print("Reply  :", response.choices[0].message.content)
    print(f"Latency: {elapsed:.2f}s")


if __name__ == "__main__":
    main()