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

NEXT_SENTENCE_WITH_STORY = (
    "You are writing a story one sentence at a time. "
    "The user gives you the story so far and a description of an illustration "
    "of its latest moment. "
    "Write the single sentence that comes next in the story. "
    "Keep the same characters, names and plot threads. "
    "Something new must happen: an action, a discovery or a change that follows "
    "from both the story and the illustration. Do not describe the illustration again. "
    "One sentence, under 35 words. Reply with the sentence only."
)

NEXT_SENTENCE_WITH_HISTORY = (
    "You are writing a story one sentence at a time. "
    "The user gives you the story idea, every sentence so far with a description of "
    "the illustration made for it, and a description of the illustration of the latest moment. "
    "Write the single sentence that comes next in the story. "
    "Keep the same characters, names, appearances and plot threads, and stay true to the story idea. "
    "Something new must happen: an action, a discovery or a change that follows "
    "from both the story and the latest illustration. Do not describe the illustration again. "
    "One sentence, under 35 words. Reply with the sentence only."
)

# Previous version: free-form prose prompt.
# IMAGE_PROMPT = (
#     "Convert the incoming prompt into a visual representation. "
#     "Focus on the context of the incoming prompt. "
#     "Reply with the prompt only."
# )

# Current version: a JSON scene description with fixed fields.
IMAGE_PROMPT = (
    "Convert the incoming sentence into a visual scene for an image model. "
    "Describe one moment, only what a camera would see. "
    "Reply with JSON only, no other text, using these fields: "
    "subject, characters (description, action, pose, expression), "
    "setting, background, lighting, camera (shot, angle), mood, style."
)

# Mode 4: the same JSON scene, written with the story so far and earlier image prompts.
IMAGE_PROMPT_WITH_HISTORY = (
    "Convert the incoming sentence into a visual scene for an image model. "
    "The user gives you the story idea, every earlier sentence with the image prompt "
    "written for it, and the new sentence to illustrate. "
    "Describe one moment, only what a camera would see. "
    "Keep characters, their appearance and clothing, the setting and the style "
    "consistent with the earlier image prompts: reuse their descriptions unless "
    "the new sentence changes them. Name who pronouns such as she or they refer to. "
    "Reply with JSON only, no other text, using these fields: "
    "subject, characters (description, action, pose, expression), "
    "setting, background, lighting, camera (shot, angle), mood, style."
)


# Gemma 4 can "think" before answering. The thinking is hidden text that counts
# against max_tokens, so it gets extra room when it is switched on.
THINKING = os.getenv("LLM_THINKING", "off").strip().lower() in ("on", "1", "true", "yes")
THINKING_TOKENS = 2000

# A number makes replies repeatable for the same input; blank samples freshly each time.
_seed = os.getenv("LLM_SEED", "").strip()
SEED = int(_seed) if _seed else None
# llama-server reuses cached prompt work between requests, which changes the GPU
# arithmetic slightly, so even a seeded reply can differ. A seeded run skips the cache.
_SEEDED_EXTRA = {"cache_prompt": False} if SEED is not None else {}


# Gemma sometimes ends its reply before writing anything. With a fixed seed it
# would do so every time for that input, so an empty reply is retried with the
# next seed (SEED + 1, SEED + 2): runs stay repeatable and do not stop there.
EMPTY_REPLY_RETRIES = 2


def _ask(system: str, user: str, temperature: float, max_tokens: int) -> str:
    for attempt in range(EMPTY_REPLY_RETRIES + 1):
        seed = SEED + attempt if SEED is not None else None
        response = _client.chat.completions.create(
            model="gemma",  # llama-server serves one model and ignores this name
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens + (THINKING_TOKENS if THINKING else 0),
            extra_body={
                "chat_template_kwargs": {"enable_thinking": THINKING},
                **_SEEDED_EXTRA,
            },
            **({"seed": seed} if seed is not None else {}),
        )
        text = (response.choices[0].message.content or "").strip()
        if text:
            return text
    raise RuntimeError(
        f"Gemma returned an empty reply {EMPTY_REPLY_RETRIES + 1} times "
        f"(finish reason: {response.choices[0].finish_reason})."
    )


def first_sentence(prompt: str) -> str:
    """Opening sentence, written from the user's prompt."""
    return _ask(FIRST_SENTENCE, prompt, _temperature("STORY_TEMPERATURE"), 120)


def next_sentence(description: str, story: list[str] | None = None,
                  with_descriptions: bool = False) -> str:
    """Next sentence, written from an image description.

    With story (the earlier sentences, oldest first), Gemma also sees them and
    continues the same story. Without it, the description is all Gemma knows.
    With with_descriptions, story is the labelled idea, sentences and image
    descriptions from full context plus mode.
    """
    if not story:
        return _ask(NEXT_SENTENCE, description, _temperature("STORY_TEMPERATURE"), 120)
    user = (
        "Story so far:\n" + "\n".join(story)
        + "\n\nIllustration of the latest moment:\n" + description
    )
    system = NEXT_SENTENCE_WITH_HISTORY if with_descriptions else NEXT_SENTENCE_WITH_STORY
    return _ask(system, user, _temperature("STORY_TEMPERATURE"), 120)


def image_prompt(sentence: str, history: list[str] | None = None) -> str:
    """Rewrite a story sentence as a prompt for the image generator.

    With history (the labelled idea, earlier sentences and earlier image prompts
    from mode 4), Gemma also sees the story so far and keeps the scene consistent.
    """
    temperature = _temperature("PROMPT_WRITER_TEMPERATURE")
    if not history:
        return _ask(IMAGE_PROMPT, sentence, temperature, 500)
    user = (
        "Story so far:\n" + "\n".join(history)
        + "\n\nSentence to illustrate:\n" + sentence
    )
    return _ask(IMAGE_PROMPT_WITH_HISTORY, user, temperature, 500)


# Temperatures set for this run (mode 5 asks for them), keyed by .env name.
# A name not set here falls back to .env, then to 1.0.
temperature_overrides: dict[str, float] = {}


def _temperature(name: str) -> float:
    if name in temperature_overrides:
        return temperature_overrides[name]
    return float(os.getenv(name, "1.0"))


def temperature(name: str) -> float:
    """The temperature in use for STORY_TEMPERATURE or PROMPT_WRITER_TEMPERATURE."""
    return _temperature(name)
