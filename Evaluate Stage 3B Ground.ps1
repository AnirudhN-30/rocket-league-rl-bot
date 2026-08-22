param(
    [ValidateRange(1, 100000)]
    [int]$Episodes = 1000,

    [string]$CheckpointDirectory = "training/checkpoints/stage-03b-multidiscrete-ground"
)

$ErrorActionPreference = "Stop"

$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot "..\rocket\.venv-training\Scripts\python.exe"
$evaluatorPath = Join-Path $projectRoot "training\evaluate.py"
$checkpointPath = Join-Path $projectRoot $CheckpointDirectory

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw "Training Python was not found: $pythonPath"
}

if (-not (Test-Path -LiteralPath $evaluatorPath)) {
    throw "Evaluator was not found: $evaluatorPath"
}

if (-not (Test-Path -LiteralPath $checkpointPath)) {
    throw "Checkpoint directory was not found: $checkpointPath"
}

$selectedCheckpoint = Get-ChildItem -LiteralPath $checkpointPath -Directory |
    Where-Object { $_.Name -match '^\d+$' -and (Test-Path -LiteralPath (Join-Path $_.FullName "PPO_POLICY.pt")) } |
    Sort-Object { [long]$_.Name } -Descending |
    Select-Object -First 1

if ($null -eq $selectedCheckpoint) {
    throw "No valid numeric checkpoint was found in: $checkpointPath"
}

Write-Host "Using checkpoint $($selectedCheckpoint.Name) for every scenario." -ForegroundColor Green

$targets = [ordered]@{
    stationary        = 0.95
    slow              = 0.95
    medium            = 0.95
    fast              = 0.95
    escaping          = 0.95
    adverse_momentum  = 0.95
    combined_challenge = 0.95
}

$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$resultDirectory = Join-Path $projectRoot "results\stage-3b-ground\$timestamp"
New-Item -ItemType Directory -Path $resultDirectory -Force | Out-Null

$rows = @()

Push-Location $projectRoot
try {
    foreach ($scenario in $targets.Keys) {
        Write-Host ""
        Write-Host "=== Evaluating $scenario ($Episodes episodes) ===" -ForegroundColor Cyan

        $output = & $pythonPath -u $evaluatorPath `
            --scenario $scenario `
            --episodes $Episodes `
            --checkpoint-dir $CheckpointDirectory `
            --checkpoint $selectedCheckpoint.FullName 2>&1

        $exitCode = $LASTEXITCODE
        $outputText = ($output | Out-String)
        $rawOutputPath = Join-Path $resultDirectory "$scenario.txt"
        $outputText | Set-Content -LiteralPath $rawOutputPath -Encoding utf8

        if ($exitCode -ne 0) {
            throw "Evaluation failed for $scenario. See $rawOutputPath"
        }

        $jsonStart = $outputText.IndexOf("{")
        if ($jsonStart -lt 0) {
            throw "No JSON result was found for $scenario. See $rawOutputPath"
        }

        $metrics = $outputText.Substring($jsonStart) | ConvertFrom-Json
        $successRate = [double]$metrics.interception_success_rate
        $target = [double]$targets[$scenario]
        $averageSeconds = $metrics.average_seconds_to_interception

        $rows += [pscustomobject]@{
            Scenario                  = $scenario
            Checkpoint                = $metrics.policy
            Episodes                  = $metrics.episodes
            SuccessPercent            = [math]::Round($successRate * 100, 2)
            TargetPercent             = [math]::Round($target * 100, 2)
            Passed                    = $successRate -ge $target
            ForwardPercent            = [math]::Round([double]$metrics.control_usage.throttle.forward * 100, 2)
            ReversePercent            = [math]::Round([double]$metrics.control_usage.throttle.reverse * 100, 2)
            BoostPercent              = [math]::Round([double]$metrics.control_usage.boost.on * 100, 2)
            HandbrakePercent          = [math]::Round([double]$metrics.control_usage.handbrake.on * 100, 2)
            ReverseBoostPercent       = [math]::Round([double]$metrics.reverse_plus_boost_rate * 100, 2)
            ControlChangesPerSecond   = [math]::Round([double]$metrics.control_changes_per_second, 3)
            SteeringReversalsPerSecond = [math]::Round([double]$metrics.steering_reversals_per_second, 3)
            UniqueCombinations        = [int]$metrics.unique_control_combinations
            MaskedRequestPercent      = [math]::Round([double]$metrics.requested_masked_control_rate * 100, 2)
            AppliedJumpPercent        = [math]::Round([double]$metrics.applied_jump_rate * 100, 2)
            AverageInterceptionSeconds = if ($null -eq $averageSeconds) {
                $null
            } else {
                [math]::Round([double]$averageSeconds, 3)
            }
        }
    }
}
finally {
    Pop-Location
}

$csvPath = Join-Path $resultDirectory "summary.csv"
$jsonPath = Join-Path $resultDirectory "summary.json"
$rows | Export-Csv -LiteralPath $csvPath -NoTypeInformation -Encoding utf8
$rows | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $jsonPath -Encoding utf8

Write-Host ""
Write-Host "=== Stage 3B Ground-Parity Summary ===" -ForegroundColor Green
$rows | Format-Table -AutoSize

$requiredScenariosPassed = @(
    $rows | Where-Object { -not $_.Passed }
).Count -eq 0

if ($requiredScenariosPassed) {
    Write-Host "All Stage 3B ground targets passed." -ForegroundColor Green
} else {
    Write-Host "One or more Stage 3B ground targets need improvement." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Results saved to: $resultDirectory"
Write-Host "CSV summary: $csvPath"
Write-Host "JSON summary: $jsonPath"
