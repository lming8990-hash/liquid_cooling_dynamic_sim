param(
    [string]$Python = "py",
    [string]$IndexUrl = "https://mirrors.aliyun.com/pypi/simple"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    if ($Python -eq "py") {
        & py -3.12 -m venv (Join-Path $ProjectRoot ".venv")
        if ($LASTEXITCODE -ne 0) {
            throw "Python 3.12 虚拟环境创建失败（py -3.12，退出码 $LASTEXITCODE）。"
        }
    } else {
        & $Python -m venv (Join-Path $ProjectRoot ".venv")
        if ($LASTEXITCODE -ne 0) {
            throw "Python 虚拟环境创建失败（$Python，退出码 $LASTEXITCODE）。"
        }
    }
}

if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
    throw "虚拟环境创建后未找到 Python：$VenvPython"
}

& $VenvPython -m pip install --upgrade pip --index-url $IndexUrl
if ($LASTEXITCODE -ne 0) {
    throw "pip 升级失败（退出码 $LASTEXITCODE）。"
}
& $VenvPython -m pip install -e "${ProjectRoot}[test]" --index-url $IndexUrl
if ($LASTEXITCODE -ne 0) {
    throw "项目及测试依赖安装失败（退出码 $LASTEXITCODE）。"
}
& $VenvPython -m pytest -q $ProjectRoot
if ($LASTEXITCODE -ne 0) {
    throw "测试失败（退出码 $LASTEXITCODE）。"
}

Write-Host "环境与测试已完成。运行 .\run_app.ps1 启动网页。" -ForegroundColor Green
