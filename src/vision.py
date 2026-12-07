"""Qwen2.5-VL via llama-server: describes a generated image."""

import base64
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_client = OpenAI(
    base_url=os.getenv("VISION_URL", "http://127.0.0.1:8081/v1"),
    api_key="not-needed",  # llama-server ignores it, but the client requires a value
)

DESCRIBE = (
    "Describe this image in 40 to 80 words of plain prose: the main subject, "
    "what it is doing, the setting and the mood. Describe only what is visible. "
    "Reply with the description only."
)

# A number makes replies repeatable for the same input; blank samples freshly each time.
_seed = os.getenv("LLM_SEED", "").strip()
SEED = int(_seed) if _seed else None
# llama-server reuses cached prompt work between requests, which changes the GPU
# arithmetic slightly, so even a seeded reply can differ. A seeded run skips the cache.
_SEEDED_EXTRA = {"cache_prompt": False} if SEED is not None else {}


def describe(image_path: Path) -> str:
    """Return a short description of the image at image_path."""
    # The image is sent inside the request as base64 text.
    encoded = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")

    response = _client.chat.completions.create(
        model="qwen",  # llama-server serves one model and ignores this name
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": DESCRIBE},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded}"},
                    },
                ],
            }
        ],
        temperature=float(os.getenv("VISION_TEMPERATURE", "0.7")),
        max_tokens=300,
        **({"seed": SEED} if SEED is not None else {}),
        extra_body=_SEEDED_EXTRA,
    )
    text = (response.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError(
            "The vision model returned an empty reply "
            f"(finish reason: {response.choices[0].finish_reason})."
        )
    return text
