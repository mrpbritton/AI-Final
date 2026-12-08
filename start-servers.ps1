# Starts the llama.cpp servers this project needs, each in its own window.
#
#   Gemma 4 E4B    story text and image prompts    LLM_URL    (default port 8080)
#   Qwen2.5-VL 7B  image description               VISION_URL (default port 8081)
#
# Settings come from .env in this folder. The Qwen2.5-VL server is skipped when
# IMAGE_GEN is off. A server that is already answering is left alone.
#
# Usage, from any folder:
#   .\start-servers.ps1

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

# --- Settings -----------------------------------------------------------------

# Read KEY=VALUE lines from .env.
$settings = @{}
$envFile = Join-Path $root '.env'
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
            $settings[$Matches[1]] = $Matches[2]
        }
    }
} else {
    Write-Host "No .env found, using defaults. Copy .env.example to .env to change them."
}

# A value already set in the PowerShell session wins over .env, then the default.
function Get-Setting([string]$Name, [string]$Default) {
    $fromSession = [Environment]::GetEnvironmentVariable($Name)
    if ($fromSession) { return $fromSession }
    if ($settings.ContainsKey($Name) -and $settings[$Name]) { return $settings[$Name] }
    return $Default
}

$gemmaUrl   = Get-Setting 'LLM_URL'     'http://127.0.0.1:8080/v1'
$qwenUrl    = Get-Setting 'VISION_URL'  'http://127.0.0.1:8081/v1'
$gemmaQuant = Get-Setting 'GEMMA_QUANT' 'Q4_0'
$qwenQuant  = Get-Setting 'QWEN_QUANT'  'Q4_K_M'
$imageGen   = (Get-Setting 'IMAGE_GEN' 'on').ToLower() -in @('on', '1', 'true', 'yes')

# Model files are downloaded to, and reused from, the project's models folder.
$env:LLAMA_CACHE = Join-Path $root 'models'

# --- Find llama-server --------------------------------------------------------

$server = (Get-Command llama-server -ErrorAction SilentlyContinue).Source
if (-not $server) {
    # Just installed with winget and this window has not picked it up yet.
    $server = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter llama-server.exe -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $server) {
    Write-Host "llama-server was not found. Install it with: winget install llama.cpp"
    exit 1
}

# --- Helpers ------------------------------------------------------------------

function Test-ServerReady([int]$Port) {
    try {
        $reply = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3
        return $reply.status -eq 'ok'
    } catch {
        return $false
    }
}

function Start-ModelServer([string]$Name, [string]$Url, [string[]]$ServerArgs) {
    $port = ([uri]$Url).Port
    if (Test-ServerReady $port) {
        Write-Host "$Name is already running on port $port."
        return $port
    }
    # -NoExit keeps the window open if the server stops, so its error stays readable.
    $command = "`$Host.UI.RawUI.WindowTitle = '$Name (port $port)'; & '$server' $($ServerArgs -join ' ') --port $port"
    Start-Process powershell -ArgumentList '-NoExit', '-Command', $command -WorkingDirectory $root
    Write-Host "Starting $Name on port $port ..."
    return $port
}

function Wait-ServerReady([string]$Name, [int]$Port) {
    # A first start downloads the model, which can take several minutes.
    $deadline = (Get-Date).AddMinutes(30)
    while ((Get-Date) -lt $deadline) {
        if (Test-ServerReady $Port) {
            Write-Host "$Name is ready on port $Port."
            return
        }
        Start-Sleep -Seconds 3
    }
    Write-Host "$Name did not become ready within 30 minutes. Check its window for errors."
}

# --- Start --------------------------------------------------------------------

$waiting = @()

$port = Start-ModelServer 'Gemma' $gemmaUrl @(
    '-hf', "ggml-org/gemma-4-E4B-it-GGUF:$gemmaQuant", '--no-mmproj', '-ngl', '99', '-c', '16384', '--sleep-idle-seconds', '-1'
)
$waiting += , @('Gemma', $port)

if ($imageGen) {
    $port = Start-ModelServer 'Qwen2.5-VL' $qwenUrl @(
        '-hf', "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF:$qwenQuant", '-ngl', '99', '-c', '8192', '--sleep-idle-seconds', '-1'
    )
    $waiting += , @('Qwen2.5-VL', $port)
} else {
    Write-Host "IMAGE_GEN is off, so the Qwen2.5-VL server is not needed."
}

Write-Host "Waiting for the servers to finish loading (a first run also downloads the models) ..."
foreach ($entry in $waiting) {
    Wait-ServerReady $entry[0] $entry[1]
}

Write-Host "Done. To stop a server, close its window."
