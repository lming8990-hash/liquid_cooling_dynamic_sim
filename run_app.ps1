param(
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    throw "未找到虚拟环境。请先在项目目录运行 .\setup.ps1。"
}

$env:PYTHONPATH = Join-Path $ProjectRoot "src"
& $VenvPython -m streamlit run (Join-Path $ProjectRoot "app.py") --server.port $Port --server.headless true --browser.gatherUsageStats false
