"""Orchestration: sentence -> image prompt -> image -> description -> next sentence.

Usage:
    python src/loop.py "a lighthouse keeper finds a door in the sea" -n 5
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

import llm #custom script to handle the LLM


def is_on(name: str) -> bool:
    return os.getenv(name, "on").strip().lower() in ("on", "1", "true", "yes")


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Run story generation loop.")
    parser.add_argument("prompt",nargs="?", help="the idea the story starts from")
    parser.add_argument("-n", type=int, default=None,help="number of sentences")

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

    image_gen = is_on("IMAGE_GEN")
    prompt_writer = is_on("PROMPT_WRITER")

    if image_gen:
        sys.exit("Image generation is not written yet. Set IMAGE_GEN=off in .env.")

    run_dir = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    log_path = run_dir / "log.jsonl"
    print(f"Run folder: {run_dir}\n")

    description = None
    for step in range(1, n + 1):
        # 1. Sentence: from the user's prompt on step 1, from the last description after that.
        if step == 1:
            sentence_input = prompt
            sentence = llm.first_sentence(prompt)
        else:
            sentence_input = description
            sentence = llm.next_sentence(description)
        print(f"[{step}] SENTENCE\n{sentence}\n")

        # 2. Image prompt: Gemma rewrites the sentence, or the sentence is used as it is.
        image_prompt = llm.image_prompt(sentence) if prompt_writer else sentence
        print(f"[{step}] IMAGE PROMPT\n{image_prompt}\n")

        # 3 and 4. Image and description. With image generation off there is no image
        # to describe, so the image prompt is passed on in place of the description.
        image_file = None
        description = image_prompt
        description_source = "image_prompt"

        record = {
            "step": step,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "sentence_input": sentence_input,
            "sentence": sentence,
            "image_prompt": image_prompt,
            "image_file": image_file,
            "image_description": description,
            "description_source": description_source,
        }
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Done. Log: {log_path}")


if __name__ == "__main__":
    main()
