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
}
RECENT_SENTENCES = 3
FULL_CONTEXT_PLUS = 3


def story_context(story: list[str], mode: int, idea: str = "",
                  descriptions: list[str] | None = None) -> list[str]:
    """What Gemma sees of the story so far in the given context mode.

    Modes 1 and 2 give earlier sentences only. Mode 3 gives the idea, then each
    sentence followed by the description of its image, labelled and in order.
    The latest description is left out because it is sent to Gemma separately.
    """
    if mode == 1:
        return list(story)
    if mode == 2:
        return story[-RECENT_SENTENCES:]
    if mode == FULL_CONTEXT_PLUS:
        descriptions = descriptions or []
        context = [f"Story idea: {idea}"]
        for number, sentence in enumerate(story, start=1):
            context.append(f"Sentence {number}: {sentence}")
            if number < len(descriptions):
                context.append(f"Image description {number}: {descriptions[number - 1]}")
        return context
    return []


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
                             "3 full context plus (idea, sentences and image descriptions)")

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
                                             with_descriptions=mode == FULL_CONTEXT_PLUS)
            story.append(sentence)
            print(f"[{step}] SENTENCE\n{sentence}\n")

            # 2. Image prompt: Gemma rewrites the sentence, or the sentence is used as it is.
            image_prompt = llm.image_prompt(sentence) if prompt_writer else sentence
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
                "image_prompt": image_prompt,
                "image_file": image_file,
                "image_seed": image_seed,
                "llm_seed": llm.SEED,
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
