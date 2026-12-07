"""Gemma via llama-server: writes story sentences and image prompts."""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_client = OpenAI(
    base_url=os.getenv("LLM_URL", "http://127.0.0.1:8080/v1"),
    api_key="not-needed",  # llama-server ignores it, but the client requires a value
)

FIRST_SENTENCE = (
    "You are starting a story. The user gives you an idea. "
    "Write the opening sentence of the story: one sentence, under 35 words. "
    "Reply with the sentence only."
)

NEXT_SENTENCE = (
    "You are writing a story one sentence at a time. "
    "The user gives you a description of an illustration of the current moment in the story. "
    "It is all you know about the story. "
    "Write the single sentence that comes next in the story. "
    "Something new must happen: an action, a discovery or a change that follows "
    "from what the illustration shows. Do not describe the illustration again. "
    "One sentence, under 35 words. Reply with the sentence only."
)

IMAGE_PROMPT = (
    "You write prompts for a text-to-image model. "
    "The user gives you one sentence from a story. "
    "Turn it into one image prompt of 40 to 80 words in plain descriptive prose: "
    "the main subject first, then what it is doing, the setting, the lighting, "
    "the mood and the visual style. You may add visual detail of your own. "
    "Reply with the prompt only."
)


# Gemma 4 can "think" before answering. The thinking is hidden text that counts
# against max_tokens, so it gets extra room when it is switched on.
THINKING = os.getenv("LLM_THINKING", "off").strip().lower() in ("on", "1", "true", "yes")
THINKING_TOKENS = 2000


def _ask(system: str, user: str, temperature: float, max_tokens: int) -> str:
    response = _client.chat.completions.create(
        model="gemma",  # llama-server serves one model and ignores this name
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens + (THINKING_TOKENS if THINKING else 0),
        extra_body={"chat_template_kwargs": {"enable_thinking": THINKING}},
    )
    text = (response.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError(
            "Gemma returned an empty reply "
            f"(finish reason: {response.choices[0].finish_reason})."
        )
    return text


def first_sentence(prompt: str) -> str:
    """Opening sentence, written from the user's prompt."""
    return _ask(FIRST_SENTENCE, prompt, _temperature("STORY_TEMPERATURE"), 120)


def next_sentence(description: str) -> str:
    """Next sentence, written from an image description and nothing else."""
    return _ask(NEXT_SENTENCE, description, _temperature("STORY_TEMPERATURE"), 120)


def image_prompt(sentence: str) -> str:
    """Rewrite a story sentence as a prompt for the image generator."""
    return _ask(IMAGE_PROMPT, sentence, _temperature("PROMPT_WRITER_TEMPERATURE"), 250)


def _temperature(name: str) -> float:
    return float(os.getenv(name, "1.0"))
