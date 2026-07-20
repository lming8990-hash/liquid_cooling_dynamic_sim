param(
    [ValidateSet("standard", "high")]
    [string]$Precision = "standard",
    [double]$DurationSeconds = 3600.0,
    [double]$OutputPeriodSeconds = 2.0,
    [int]$TimeoutSeconds = 0,
    [string]$OutputJson = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$validator = Join-Path $projectRoot "scripts\validate_long_run.py"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Project virtual environment not found. Run setup.ps1 first: $python"
}
if (-not (Test-Path -LiteralPath $validator)) {
    throw "Long-run validator not found: $validator"
}
if ($DurationSeconds -le 0.0 -or $OutputPeriodSeconds -le 0.0) {
    throw "DurationSeconds and OutputPeriodSeconds must be positive."
}

if ([string]::IsNullOrWhiteSpace($OutputJson)) {
    $artifactDirectory = Join-Path $projectRoot "artifacts"
    $OutputJson = Join-Path $artifactDirectory (
        "long_run_{0}_{1}s.json" -f $Precision, [int]$DurationSeconds
    )
}
if (-not [System.IO.Path]::IsPathRooted($OutputJson)) {
    $OutputJson = Join-Path $projectRoot $OutputJson
}
$outputDirectory = Split-Path -Parent $OutputJson
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null

if ($TimeoutSeconds -eq 0 -and $Precision -eq "high") {
    $TimeoutSeconds = 120
}

$performanceWallLimitSeconds = $null
if ($Precision -eq "high") {
    $performanceWallLimitSeconds = 120.0
}
elseif ($TimeoutSeconds -gt 0) {
    $performanceWallLimitSeconds = [double]$TimeoutSeconds
}

$arguments = @(
    $validator,
    "--precision", $Precision,
    "--duration-s", ([string]$DurationSeconds),
    "--output-period-s", ([string]$OutputPeriodSeconds),
    "--output-json", $OutputJson
)
if ($null -ne $performanceWallLimitSeconds) {
    $arguments += @(
        "--wall-limit-s", ([string]$performanceWallLimitSeconds)
    )
}

Set-Location -LiteralPath $projectRoot

if ($TimeoutSeconds -le 0) {
    & $python @arguments
    exit $LASTEXITCODE
}

$job = Start-Job -ScriptBlock {
    param($PythonPath, $ArgumentValues, $WorkingDirectory)
    Set-Location -LiteralPath $WorkingDirectory
    & $PythonPath @ArgumentValues
    if ($LASTEXITCODE -ne 0) {
        throw "Long-run acceptance failed with exit code $LASTEXITCODE."
    }
} -ArgumentList $python, $arguments, $projectRoot

try {
    $finished = Wait-Job -Job $job -Timeout $TimeoutSeconds
    if ($null -eq $finished) {
        Stop-Job -Job $job
        $timeoutPayload = [ordered]@{
            schema_version = 1
            overall_passed = $false
            numerical_conservation_passed = $null
            startup_goal_passed = $null
            protection_passed = $null
            performance_passed = $false
            status = "hard_timeout"
            precision = $Precision
            requested_duration_s = $DurationSeconds
            timeout_s = $TimeoutSeconds
            performance_wall_limit_s = $performanceWallLimitSeconds
            supervisor = "run_long_run_acceptance.ps1"
            note = "A hard timeout fails only the performance gate; conservation remains undetermined."
        }
        $timeoutPayload | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $OutputJson -Encoding UTF8
        throw "The run exceeded the $TimeoutSeconds s hard limit. Performance failed; conservation is undetermined."
    }
    # Native applications write Python/SciPy warnings to stderr.  Keep those
    # warnings visible, but let the validator exit code and job state decide
    # success instead of turning a non-fatal warning into a wrapper failure.
    Receive-Job -Job $job -ErrorAction Continue
    if ($job.State -ne "Completed") {
        throw "The long-run acceptance background process failed."
    }
}
finally {
    Remove-Job -Job $job -Force -ErrorAction SilentlyContinue
}
