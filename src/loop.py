"""Orchestration: sentence -> image prompt -> image -> description -> next sentence.

Usage:
    python src/loop.py "a lighthouse keeper finds a door in the sea" -n 5
"""

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

import llm #custom script to handle the LLM

# Context modes: how much of the story Gemma sees when writing the next sentence.
CONTEXT_MODES = {
    0: "no context (only the latest image description)",
    1: "full sentence context (every earlier sentence)",
    2: "last 3 sentences",
    3: "full context plus (story idea, every sentence and every image description)",
    4: "Gemma image gen with full context (full context plus for sentences; image prompts "
       "also see the story idea, every earlier sentence and every earlier image prompt)",
    5: "Gemma image gen with full context, choose temperatures (mode 4, and you enter "
       "Gemma's story and image prompt temperatures)",
}
RECENT_SENTENCES = 3
FULL_CONTEXT_PLUS = 3
IMAGE_GEN_FULL_CONTEXT = 4
CHOOSE_TEMPERATURES = 5
# Modes whose sentence context is the labelled idea, sentences and image descriptions.
WITH_DESCRIPTIONS = (FULL_CONTEXT_PLUS, IMAGE_GEN_FULL_CONTEXT, CHOOSE_TEMPERATURES)
# Modes whose image prompts see the idea, earlier sentences and earlier image prompts.
WITH_IMAGE_HISTORY = (IMAGE_GEN_FULL_CONTEXT, CHOOSE_TEMPERATURES)
# Gemma's two temperatures: .env name and the question mode 5 asks.
TEMPERATURES = {
    "STORY_TEMPERATURE": "Story temperature",
    "PROMPT_WRITER_TEMPERATURE": "Image prompt temperature",
}
MAX_TEMPERATURE = 2.0


def story_context(story: list[str], mode: int, idea: str = "",
                  descriptions: list[str] | None = None) -> list[str]:
    """What Gemma sees of the story so far in the given context mode.

    Modes 1 and 2 give earlier sentences only. Modes 3 to 5 give the idea, then
    each sentence followed by the description of its image, labelled and in order.
    The latest description is left out because it is sent to Gemma separately.
    """
    if mode == 1:
        return list(story)
    if mode == 2:
        return story[-RECENT_SENTENCES:]
    if mode in WITH_DESCRIPTIONS:
        descriptions = descriptions or []
        context = [f"Story idea: {idea}"]
        for number, sentence in enumerate(story, start=1):
            context.append(f"Sentence {number}: {sentence}")
            if number < len(descriptions):
                context.append(f"Image description {number}: {descriptions[number - 1]}")
        return context
    return []


def image_prompt_context(story: list[str], idea: str, image_prompts: list[str]) -> list[str]:
    """What Gemma sees when writing an image prompt in modes 4 and 5.

    The idea, then each earlier sentence followed by the image prompt written for it,
    labelled and in order. The newest sentence, the one to illustrate, is left out
    because it is sent to Gemma separately.
    """
    context = [f"Story idea: {idea}"]
    for number, (sentence, image_prompt) in enumerate(zip(story[:-1], image_prompts), start=1):
        context.append(f"Sentence {number}: {sentence}")
        context.append(f"Image prompt {number}: {image_prompt}")
    return context


def parse_temperature(text: str) -> float | None:
    """A temperature from 0 to MAX_TEMPERATURE, or None if text is not one."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if 0 <= value <= MAX_TEMPERATURE else None


def choose_temperatures(given: dict[str, float | None], ask: bool) -> None:
    """Set Gemma's temperatures for this run from the flags, or from the user in mode 5.

    A value left out, or not a number from 0 to MAX_TEMPERATURE, keeps the .env value.
    """
    for name, question in TEMPERATURES.items():
        default = llm.temperature(name)
        value = given[name]
        if value is None and ask:
            answer = input(f"{question}? [{default}]:").strip()
            if not answer:
                continue
            value = parse_temperature(answer)
        elif value is not None:
            value = parse_temperature(str(value))
        else:
            continue
        if value is None:
            print(f"{question} must be a number from 0 to {MAX_TEMPERATURE}, defaulting to {default}")
            continue
        llm.temperature_overrides[name] = value


def is_on(name: str) -> bool:
    return os.getenv(name, "on").strip().lower() in ("on", "1", "true", "yes")


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Run story generation loop.")
    parser.add_argument("prompt",nargs="?", help="the idea the story starts from")
    parser.add_argument("-n", type=int, default=None,help="number of sentences")
    parser.add_argument("-m", "--mode", type=int, choices=sorted(CONTEXT_MODES), default=None,
                        help="context mode: 0 none, 1 full sentence context, 2 last 3 sentences, "
                             "3 full context plus (idea, sentences and image descriptions), "
                             "4 Gemma image gen with full context (mode 3, and image prompts "
                             "see the idea, earlier sentences and earlier image prompts), "
                             "5 as mode 4, and asks for Gemma's two temperatures")
    parser.add_argument("--story-temp", type=float, default=None,
                        help=f"Gemma's temperature for story sentences, 0 to {MAX_TEMPERATURE} "
                             "(any mode; skips mode 5's question)")
    parser.add_argument("--prompt-temp", type=float, default=None,
                        help=f"Gemma's temperature for image prompts, 0 to {MAX_TEMPERATURE} "
                             "(any mode; skips mode 5's question)")

    args = parser.parse_args()

    #prompts the user for a story guideline
    prompt = args.prompt or input("Enter a story idea: ").strip()
    if not prompt:
        sys.exit("No prompt was given, exiting")    

    #prompts the user for the number of sentences to generate for the story
    default_n = int(os.getenv("N_SENTENCES", "8"))
    n = args.n
    if n is None:
        answer = input(f"How many sentences? [{default_n}]:").strip()
        n = int(answer) if answer else default_n
    if n < 1:
        n = default_n
        print(f'Sentence count less than 1, defaulting to {n}')

    #prompts the user for the context mode
    default_mode = int(os.getenv("CONTEXT_MODE", "0"))
    mode = args.mode
    if mode is None:
        print("Context modes:")
        for number, label in CONTEXT_MODES.items():
            print(f"  {number}: {label}")
        answer = input(f"Which mode? [{default_mode}]:").strip()
        mode = int(answer) if answer.isdigit() else default_mode
    if mode not in CONTEXT_MODES:
        mode = default_mode if default_mode in CONTEXT_MODES else 0
        print(f"Unknown context mode, defaulting to {mode}")
    print(f"Context mode {mode}: {CONTEXT_MODES[mode]}")

    # Gemma's temperatures: from the flags, or asked for in mode 5; otherwise from .env.
    choose_temperatures(
        {"STORY_TEMPERATURE": args.story_temp, "PROMPT_WRITER_TEMPERATURE": args.prompt_temp},
        ask=mode == CHOOSE_TEMPERATURES,
    )
    story_temperature = llm.temperature("STORY_TEMPERATURE")
    prompt_temperature = llm.temperature("PROMPT_WRITER_TEMPERATURE")
    print(f"Gemma temperatures: story {story_temperature}, image prompt {prompt_temperature}")

    image_gen = is_on("IMAGE_GEN")
    prompt_writer = is_on("PROMPT_WRITER")

    if image_gen:
        # Imported only when needed, so the text-only loop runs without PyTorch.
        import image
        import vision

        # Load FLUX before step 1 and keep it until the last step is done,
        # so it is never reloaded between steps.
        if image.OFFLOAD:
            print("IMAGE_OFFLOAD is on: parts of FLUX move between RAM and VRAM each step.")
        image.load()

    # A fixed IMAGE_SEED makes image generation repeatable; blank picks a new seed each step.
    fixed_seed = os.getenv("IMAGE_SEED", "").strip()

    run_dir = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    log_path = run_dir / "log.jsonl"
    print(f"Run folder: {run_dir}\n")

    try:
        description = None
        story = []
        descriptions = []
        image_prompts = []
        for step in range(1, n + 1):
            # 1. Sentence: from the user's prompt on step 1, from the last description after that.
            if step == 1:
                sentence_input = prompt
                context = []
                sentence = llm.first_sentence(prompt)
            else:
                sentence_input = description
                context = story_context(story, mode, prompt, descriptions)
                sentence = llm.next_sentence(description, context,
                                             with_descriptions=mode in WITH_DESCRIPTIONS)
            story.append(sentence)
            print(f"[{step}] SENTENCE\n{sentence}\n")

            # 2. Image prompt: Gemma rewrites the sentence, or the sentence is used as it is.
            # In modes 4 and 5 Gemma also sees the idea and every earlier sentence and image prompt.
            image_context = []
            if not prompt_writer:
                image_prompt = sentence
            elif mode in WITH_IMAGE_HISTORY:
                image_context = image_prompt_context(story, prompt, image_prompts)
                image_prompt = llm.image_prompt(sentence, image_context)
            else:
                image_prompt = llm.image_prompt(sentence)
            image_prompts.append(image_prompt)
            print(f"[{step}] IMAGE PROMPT\n{image_prompt}\n")

            if image_gen:
                # 3. Image: FLUX generates it from the image prompt.
                image_seed = int(fixed_seed) if fixed_seed else random.randrange(2**32)
                image_file = f"step_{step:02d}.png"
                image.generate(image_prompt, run_dir / image_file, image_seed)
                print(f"[{step}] IMAGE\n{run_dir / image_file}\n")

                # 4. Description: Qwen2.5-VL describes the image.
                description = vision.describe(run_dir / image_file)
                description_source = "vision"
                print(f"[{step}] DESCRIPTION\n{description}\n")
            else:
                # With image generation off there is no image to describe, so the
                # image prompt is passed on in place of the description.
                image_seed = None
                image_file = None
                description = image_prompt
                description_source = "image_prompt"
            descriptions.append(description)

            record = {
                "step": step,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "context_mode": mode,
                "sentence_input": sentence_input,
                "story_context": context,
                "sentence": sentence,
                "image_prompt_context": image_context,
                "image_prompt": image_prompt,
                "image_file": image_file,
                "image_seed": image_seed,
                "llm_seed": llm.SEED,
                "story_temperature": story_temperature,
                "prompt_writer_temperature": prompt_temperature,
                "image_description": description,
                "description_source": description_source,
            }
            with log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"Done. Log: {log_path}")

    finally:
        if image_gen:
            image.unload()
        # The storyboard: each step's image with its sentence. A run that stopped
        # early still gets one for the steps it finished.
        if log_path.exists():
            import storyboard

            print(f"Storyboard: {storyboard.build(run_dir)}")


if __name__ == "__main__":
    main()
