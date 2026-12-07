"""FLUX.2 [klein] via diffusers: turns an image prompt into an image."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("IMAGE_MODEL", "black-forest-labs/FLUX.2-klein-4B")
SIZE = int(os.getenv("IMAGE_SIZE", "1024"))
STEPS = int(os.getenv("IMAGE_STEPS", "4"))
# On: parts of the model wait in system RAM until needed. Slower, but uses less VRAM.
OFFLOAD = os.getenv("IMAGE_OFFLOAD", "off").strip().lower() in ("on", "1", "true", "yes")

_pipe = None


def _load():
    """Load FLUX once and keep it for the rest of the run."""
    global _pipe
    if _pipe is None:
        # Imported here so the text-only loop runs on a machine without PyTorch.
        import torch
        from diffusers import Flux2KleinPipeline

        print(f"Loading {MODEL} ...")
        _pipe = Flux2KleinPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
        if OFFLOAD:
            _pipe.enable_model_cpu_offload()
        else:
            _pipe.to("cuda")
    return _pipe


def generate(prompt: str, image_path: Path, seed: int) -> Path:
    """Generate one image from prompt and save it as a PNG at image_path."""
    import torch

    pipe = _load()
    image = pipe(
        prompt=prompt,
        height=SIZE,
        width=SIZE,
        guidance_scale=1.0,
        num_inference_steps=STEPS,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ).images[0]
    image.save(image_path)
    return Path(image_path)
