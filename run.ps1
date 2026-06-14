param(
    [int]$Port = 8000,
    [switch]$NoReload,
    [switch]$SkipInstall,
    [switch]$PullOllamaModel
)

$ErrorActionPreference = "Stop"

function Test-PortAvailable {
    param([int]$PortToCheck)

    $connection = Get-NetTCPConnection -LocalPort $PortToCheck -State Listen -ErrorAction SilentlyContinue
    return -not $connection
}

function Find-FreePort {
    param([int]$StartingPort)

    $candidate = $StartingPort
    while (-not (Test-PortAvailable -PortToCheck $candidate)) {
        $owner = Get-NetTCPConnection -LocalPort $candidate -State Listen -ErrorAction SilentlyContinue |
            Select-Object -First 1 -ExpandProperty OwningProcess
        Write-Host "Port $candidate is already in use by process $owner. Trying $($candidate + 1)..."
        $candidate++
    }

    return $candidate
}

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python was not found on PATH. Install Python 3.12+ or add it to PATH."
}

if (-not $SkipInstall) {
    Write-Host "Installing/checking Python dependencies..."
    python -m pip install -r requirements.txt
    python -m pip check
}

$envContent = @{}
if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        if ($_ -match "^\s*([^#][^=]+?)\s*=\s*(.*)\s*$") {
            $envContent[$matches[1].Trim()] = $matches[2].Trim()
        }
    }
}

$llmProvider = $envContent["LLM_PROVIDER"]
$ollamaModel = $envContent["OLLAMA_MODEL"]
if (-not $ollamaModel) {
    $ollamaModel = "llama3.2:1b"
}

if ($llmProvider -eq "ollama") {
    if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
        Write-Warning "Ollama is configured but not installed. The app will use its local fallback answer."
    } else {
        try {
            $models = ollama list
            if ($models -notmatch [regex]::Escape($ollamaModel)) {
                if ($PullOllamaModel) {
                    Write-Host "Pulling Ollama model $ollamaModel..."
                    ollama pull $ollamaModel
                } else {
                    Write-Warning "Ollama model '$ollamaModel' is not installed. Run: ollama pull $ollamaModel"
                }
            }
        } catch {
            Write-Warning "Could not query Ollama. Start Ollama for generated answers; fallback mode will still work."
        }
    }
}

$Port = Find-FreePort -StartingPort $Port
$reloadArgs = @()
if (-not $NoReload) {
    $reloadArgs += "--reload"
}

Write-Host "Starting RAG Chatbot at http://127.0.0.1:$Port"
python -m uvicorn app.main:app --host 127.0.0.1 --port $Port @reloadArgs
