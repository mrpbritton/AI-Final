# Story Telephone

A loop that passes a story through three local models:

1. **Gemma 4 E4B** writes a story sentence.
2. **Gemma 4 E4B** rewrites that sentence as an image prompt.
3. **FLUX.2 [klein]** generates an image from the prompt.
4. **Qwen2.5-VL 7B** describes the image.
5. **Gemma 4 E4B** writes the next sentence from that description, and the loop repeats.

Each run is saved under `runs/` with a log and its images, and can be turned into a storyboard PDF.

## Requirements

- Windows with an NVIDIA GPU (developed for an RTX 5090, 32 GB VRAM)
- A current NVIDIA driver
- [uv](https://docs.astral.sh/uv/) for Python and packages
- About 40 GB of free disk space for models

## Setup

Run these in PowerShell from the project folder.

### 1. Python environment

`diffusers` needs Python 3.11 or newer. This creates a Python 3.12 environment for the project only:

```powershell
uv venv --python 3.12 --clear
```

```powershell
uv pip install -r requirements.txt
```

Check that PyTorch sees the GPU. It should print `True` and the card's name:

```powershell
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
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

Each command downloads its model into `models/` the first time, then keeps running. Use a separate PowerShell window for each.

Gemma (story text and image prompts), port 8080:

```powershell
$env:LLAMA_CACHE = "models"; llama-server -hf ggml-org/gemma-4-E4B-it-GGUF:Q8_0 --no-mmproj -ngl 99 --port 8080
```

Qwen2.5-VL (image description), port 8081:

```powershell
$env:LLAMA_CACHE = "models"; llama-server -hf ggml-org/Qwen2.5-VL-7B-Instruct-GGUF:Q8_0 -ngl 99 --port 8081
```

Each server is ready when its window prints that it is listening. `http://127.0.0.1:8080` and `http://127.0.0.1:8081` then open a chat page for a quick manual test.

### 5. FLUX.2 [klein]

No manual download. `diffusers` fetches `black-forest-labs/FLUX.2-klein-4B` the first time the loop generates an image.

The 9B variant is gated: to use it, accept its licence on its Hugging Face page and sign in with `hf auth login` first.

## Memory check

All three models share the GPU. With both servers running and one image generated, check the peak:

```powershell
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

If it is close to the limit, switch a server from `Q8_0` to a smaller file (`Q4_0` for Gemma, `Q4_K_M` for Qwen2.5-VL).

## Running

With the Gemma server running:

```powershell
.venv\Scripts\python src\loop.py "a lighthouse keeper finds a door in the sea" -n 5
```

Each run creates a folder under `runs/` named by date and time, holding `log.jsonl` with one line per step.

Image generation and image description are not written yet, so `IMAGE_GEN` must be `off` in `.env`. In that mode only the Gemma server is needed, and the image prompt is passed on in place of the image description.
