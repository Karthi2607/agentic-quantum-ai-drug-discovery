$ErrorActionPreference = "Stop"

$root = Get-Location
$dockerfile = Join-Path $root "backend\Dockerfile"
$compose = Join-Path $root "docker-compose.yml"

if (!(Test-Path $dockerfile)) { throw "Not found: $dockerfile" }
if (!(Test-Path $compose)) { throw "Not found: $compose" }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
Copy-Item $dockerfile "$dockerfile.bak_cuda_$stamp"
Copy-Item $compose "$compose.bak_cuda_$stamp"

# 1. backend/Dockerfile
$d = Get-Content $dockerfile -Raw

$old = @'
RUN pip install --upgrade pip --no-cache-dir && \
    pip install --no-cache-dir \
        torch==2.4.1 \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
        torch-geometric==2.6.1 \
        -f https://data.pyg.org/whl/torch-2.4.1+cpu.html && \
    pip install --no-cache-dir -r requirements.txt
'@

$new = @'
RUN pip install --upgrade pip --no-cache-dir && \
    pip install --no-cache-dir \
        torch==2.4.1 \
        --index-url https://download.pytorch.org/whl/cu124 && \
    pip install --no-cache-dir \
        torch-geometric==2.6.1 \
        -f https://data.pyg.org/whl/torch-2.4.1+cu124.html && \
    grep -Ev '^[[:space:]]*(torch|torch-geometric)(==|[[:space:]]*$)' requirements.txt > /tmp/requirements-no-torch.txt && \
    pip install --no-cache-dir -r /tmp/requirements-no-torch.txt
'@

if (!$d.Contains($old)) {
    throw "Expected CPU PyTorch installation block was not found. No Dockerfile changes were applied."
}

$d = $d.Replace($old, $new)
$d = $d.Replace("Step 1: install PyTorch CPU build first from the official index.", "Step 1: install CUDA-enabled PyTorch first from the official index.")
$d = $d.Replace("already-installed torch and download matching wheels.", "already-installed CUDA-enabled torch and download matching wheels.")
Set-Content $dockerfile $d -Encoding UTF8

# 2. docker-compose.yml
$c = Get-Content $compose -Raw

# Remove obsolete Compose version declaration.
$c = $c -replace '(?m)^version\s*:\s*.*\r?\n', ''

# Add GPU access to backend and worker exactly once.
if ($c -notmatch '(?ms)^  backend:\r?\n(?:[^\r\n]*\r?\n){0,8}\s+gpus:\s*all\b') {
    $c = [regex]::Replace($c, '(?m)^  backend:\r?$', "  backend:`r`n    gpus: all", 1)
}

if ($c -notmatch '(?ms)^  worker:\r?\n(?:[^\r\n]*\r?\n){0,8}\s+gpus:\s*all\b') {
    $c = [regex]::Replace($c, '(?m)^  worker:\r?$', "  worker:`r`n    gpus: all", 1)
}

Set-Content $compose $c -Encoding UTF8

Write-Host ""
Write-Host "CUDA configuration applied successfully." -ForegroundColor Green
Write-Host "Backups:"
Write-Host "  $dockerfile.bak_cuda_$stamp"
Write-Host "  $compose.bak_cuda_$stamp"
Write-Host ""

Write-Host "CUDA install configuration:" -ForegroundColor Cyan
Get-Content $dockerfile | Select-String -Pattern "cu124|torch==2.4.1|torch-geometric==2.6.1"

Write-Host ""
Write-Host "Compose GPU configuration:" -ForegroundColor Cyan
docker compose config | Select-String -Pattern "gpus: all|backend:|worker:"

Write-Host ""
Write-Host "Now run:"
Write-Host "docker compose down"
Write-Host "docker compose build --no-cache backend worker"
Write-Host "docker compose up -d"
