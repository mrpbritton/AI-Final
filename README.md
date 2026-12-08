# Story Telephone

A loop that passes a story through three local models:

1. **Gemma 4 E4B** writes a story sentence.
2. **Gemma 4 E4B** rewrites that sentence as an image prompt.
3. **FLUX.2 [klein]** generates an image from the prompt.
4. **Qwen2.5-VL 7B** describes the image.
5. **Gemma 4 E4B** writes the next sentence from that description (plus, depending on the context mode, earlier sentences, image descriptions and the story idea), and the loop repeats.

Each run is saved under `runs/` with a log and its images, and can be turned into a storyboard PDF.

## Requirements

- Windows with an NVIDIA GPU (developed for an RTX 5090, 32 GB VRAM)
- A current NVIDIA driver
- Python 3.11 (`diffusers` needs 3.11 or newer)
- About 40 GB of free disk space for models

## Setup

Run these in PowerShell from the project folder.

### 1. Python environment

`diffusers` needs Python 3.11 or newer. This creates a Python 3.11 environment for the project only, in `.AIEnv`:

```powershell
py -3.11 -m venv .AIEnv
```

```powershell
.AIEnv\Scripts\python -m pip install --upgrade pip
```

```powershell
.AIEnv\Scripts\python -m pip install -r requirements.txt
```

`requirements.txt` installs the PyTorch build for CUDA 13.2. PyTorch includes its own CUDA runtime, so it only needs a current NVIDIA driver.

Check that PyTorch sees the GPU. It should print `True` and the card's name:

```powershell
.AIEnv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If it fails with `Torch not compiled with CUDA enabled`, pip installed a CPU-only PyTorch. Reinstall it from the CUDA index:

```powershell
.AIEnv\Scripts\python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu132
```

### 2. llama.cpp

```powershell
winget install llama.cpp
```

Open a new PowerShell window afterwards so `llama-server` is found. This installs the Vulkan build, which runs on the GPU. A CUDA build is also available as a zip on the [llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases) if you want to compare speed.

### 3. Settings

```powershell
Copy-Item .env.example .env
```

### 4. Start the two language-model servers

```powershell
.\start-servers.ps1
```

The script opens each server in its own window and waits until both are ready:

- Gemma (story text and image prompts) on port 8080
- Qwen2.5-VL (image description) on port 8081, skipped when `IMAGE_GEN` is `off`

The first start downloads each model into `models/`; later starts reuse them. A server that is already running is left alone. To stop a server, close its window.

`GEMMA_QUANT` and `QWEN_QUANT` in `.env` choose the model file size. The defaults are the smaller Q4 files.

If Windows refuses to run the script, use:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-servers.ps1
```

Once a server is ready, `http://127.0.0.1:8080` or `http://127.0.0.1:8081` opens a chat page for a quick manual test.

### 5. FLUX.2 [klein]

No manual download. `diffusers` fetches `black-forest-labs/FLUX.2-klein-4B` the first time the loop generates an image.

The 9B variant is gated: to use it, accept its licence on its Hugging Face page and sign in with `hf auth login` first.

## Memory check

All three models share the GPU. With both servers running and one image generated, check the peak:

```powershell
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

If there is room to spare, try the larger `Q8_0` files by changing `GEMMA_QUANT` and `QWEN_QUANT` in `.env`. If it is close to the limit, set `IMAGE_OFFLOAD=on`.

## Running

With the servers started:

```powershell
.AIEnv\Scripts\python src\loop.py "a lighthouse keeper finds a door in the sea" -n 5
```

Each run creates a folder under `runs/` named by date and time, holding `log.jsonl` with one line per step.

## Storyboard

At the end of each run, the loop saves `storyboard.pdf` in the run folder: each step's image with its sentence under it, 6 steps to a landscape page. A run that stops early still gets a storyboard of the steps it finished. With `IMAGE_GEN=off`, each panel has an empty frame where the image would go.

To build one again, or for an older run:

```powershell
.AIEnv\Scripts\python src\storyboard.py runs61207-141949
```

Leave out the folder to use the newest run. `-o` writes the PDF somewhere else.

Leave out the idea, `-n` or `-m` and the program asks for them.

`-m` picks how much of the story Gemma sees when it writes the next sentence:

| Mode | Gemma sees |
| --- | --- |
| `0` | Only the latest image description, so the story drifts like a game of telephone |
| `1` | Full sentence context: every earlier sentence plus the latest image description |
| `2` | The last 3 sentences plus the latest image description |
| `3` | Full context plus: the story idea, then each sentence followed by its image description, in order, ending with the latest description |
| `4` | Gemma image gen with full context: sentences as in mode `3`; for each image prompt, Gemma also sees the story idea, then each earlier sentence followed by its image prompt, in order, then the new sentence |
| `5` | As mode `4`, and the program asks for Gemma's story temperature and image prompt temperature (0 to 2; Enter keeps the `.env` value) |

`--story-temp` and `--prompt-temp` set the same two temperatures from the command line, in any mode, and skip mode `5`'s questions.

To repeat a run exactly, set both seeds in `.env`: `LLM_SEED` for Gemma and Qwen2.5-VL, and `IMAGE_SEED` for FLUX. Leave either blank for a random one. Both are recorded in each step's log line.

Pressing Enter at the question uses `CONTEXT_MODE` from `.env`. Each step's log line records the mode and the story Gemma was given, under `context_mode` and `story_context`. In modes `4` and `5`, `image_prompt_context` records what Gemma was given for the image prompt. `story_temperature` and `prompt_writer_temperature` record the temperatures Gemma used.

With `IMAGE_GEN=on` in `.env`, both servers must be running. Each step's image is saved in the run folder as `step_01.png`, `step_02.png` and so on, and the seed used is recorded in the log.

With `IMAGE_GEN=off`, only the Gemma server is needed and PyTorch does not have to be installed. No images are made, and the image prompt is passed on in place of the image description.
