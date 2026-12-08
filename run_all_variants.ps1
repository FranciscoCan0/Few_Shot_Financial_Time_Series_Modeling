<#
Train the cost-aware variants (X-Trend-TC and Baseline-TC) at lambda = 1, 2, 3, 5, 10,
one after another. The cost-blind replication runs are NOT retrained or overwritten.

Put this file in the repo root (next to README.md) and run, from that folder:
    powershell -ExecutionPolicy Bypass -File .\run_all_variants.ps1

What it does:
  1. Checks the venv, the data arrays, and that PyTorch can see the GPU.
  2. Copies results\replication and results\extension to *_backup_<timestamp> folders
     (skip with -NoBackup).
  3. Runs the 10 variants in order, in X-Trend-TC / Baseline-TC pairs per lambda (lambda=2,
     the current best, first), so stopping early still leaves complete pairs. Each one logs
     to logs\NN_<run>.log and saves its results as soon as it finishes.
     If a variant crashes, it is marked FAILED and the next one starts.
  4. Writes start/end/duration of every variant to logs\run_all_summary.log.

Settings (context size, backtest end) come from configs\model.json: 20 CPD contexts,
backtest through 2025, so X-Trend runs are named xtrend_sharpe_cpd21_c20_tc<lambda>.
Baseline-TC runs are named baseline_sharpe_tc<lambda> and replace the Dec 2 versions
(backed up first, and in git).

Default: --seeds 10 --search-iterations 2 --max-steps-per-epoch 300 --device cuda
  = 20 models per window, best of 2 per seed by validation loss, 10-model ensemble
  (the paper's ensemble size).

Options:
  -Seeds 3 -SearchIterations 2   the smaller budget (Dec 2 run: 17.6 h for 8 variants)
  -StartAt 3              resume from variant 3 (after a reboot or Ctrl+C)
  -Skip 6                 leave out variant 6 (e.g. -Skip 6,8)
  -MaxStepsPerEpoch 0     no cap (paper setting; MUCH slower, not what the timing assumes)
  -NoBackup               don't back up the results folders first
#>
param(
    [int]$Seeds = 10,
    [int]$SearchIterations = 2,
    [int]$StartAt = 1,
    [int[]]$Skip = @(),
    [int]$MaxStepsPerEpoch = 300,
    [switch]$NoBackup
)

$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot

# --- the 10 variants: X-Trend-TC / Baseline-TC pairs, lambda 2 first, 10 last -----------
$Variants = @()
foreach ($lam in 2, 5, 3, 1, 10) {
    $Variants += @{ Name = "xtrend_sharpe_cpd21_c20_tc$lam"; Args = "--tc-lambda $lam" }
    $Variants += @{ Name = "baseline_sharpe_tc$lam";         Args = "--model baseline --tc-lambda $lam" }
}

$Common = "--seeds $Seeds --search-iterations $SearchIterations --device cuda"
if ($MaxStepsPerEpoch -gt 0) { $Common += " --max-steps-per-epoch $MaxStepsPerEpoch" }

$Python  = ".venv\Scripts\python.exe"
$LogDir  = "logs"
$Summary = Join-Path $LogDir "run_all_summary.log"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Summary([string]$text) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $text
    Write-Host $line
    Add-Content -Path $Summary -Value $line
}

# --- pre-flight checks -------------------------------------------------------------------
if (-not (Test-Path $Python)) {
    Write-Host "Can't find $Python. Run this from the repo root with the .venv set up." -ForegroundColor Red
    exit 1
}
if (-not (Test-Path "data\processed\xtrend_arrays.npz")) {
    Write-Host "data\processed\xtrend_arrays.npz is missing. Run steps 1-2 first." -ForegroundColor Red
    exit 1
}
& $Python -c "import torch, sys; ok = torch.cuda.is_available(); print('CUDA:', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "PyTorch can't see the GPU. Install the CUDA build of torch (see README) before training." -ForegroundColor Red
    exit 1
}

# --- back up existing results before anything is overwritten ------------------------------
if (-not $NoBackup -and (Test-Path "results\replication")) {
    $Backup = "results\replication_backup_{0}" -f (Get-Date -Format "yyyyMMdd_HHmmss")
    Write-Host "Backing up results\replication -> $Backup ..."
    Copy-Item -Path "results\replication" -Destination $Backup -Recurse -ErrorAction Stop
    $src = (Get-ChildItem "results\replication" -Recurse -File | Measure-Object).Count
    $dst = (Get-ChildItem $Backup -Recurse -File | Measure-Object).Count
    if ($src -ne $dst) {
        Write-Host "Backup file count mismatch ($src vs $dst). Stopping." -ForegroundColor Red
        exit 1
    }
    Write-Summary "backup: $src files copied to $Backup"
}
if (-not $NoBackup -and (Test-Path "results\extension")) {
    $ExtBackup = "results\extension_backup_{0}" -f (Get-Date -Format "yyyyMMdd_HHmmss")
    Copy-Item -Path "results\extension" -Destination $ExtBackup -Recurse -ErrorAction Stop
    Write-Summary "backup: results\extension copied to $ExtBackup"
}

# --- keep Windows awake while this script runs (on top of the power settings) -------------
Add-Type -Namespace Win32 -Name Power -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # CONTINUOUS | SYSTEM_REQUIRED

$env:PYTHONUNBUFFERED = "1"   # so the logs update live
Write-Summary "=== run started: variants $StartAt..$($Variants.Count), skip [$($Skip -join ',')], flags: $Common ==="

$results = @()
for ($i = 0; $i -lt $Variants.Count; $i++) {
    $n = $i + 1
    $v = $Variants[$i]
    if ($n -lt $StartAt -or $Skip -contains $n) {
        Write-Summary ("[{0}/{2}] {1}: skipped" -f $n, $v.Name, $Variants.Count)
        continue
    }

    $log = Join-Path $LogDir ("{0:D2}_{1}.log" -f $n, $v.Name)
    if (Test-Path $log) { Move-Item -Force $log ($log -replace "\.log$", ".old.log") }

    $cmdArgs = ("scripts\03_replicate.py {0} {1}" -f $v.Args, $Common).Trim()
    Write-Summary ("[{0}/{3}] {1}: START  ({2})" -f $n, $v.Name, $cmdArgs, $Variants.Count)
    $t0 = Get-Date

    # cmd /c gives one plain-text log with stdout + stderr (relative paths, so no quoting issues)
    & cmd /c "$Python -u $cmdArgs > $log 2>&1"
    $code = $LASTEXITCODE

    $hours = ((Get-Date) - $t0).TotalHours
    $status = if ($code -eq 0) { "OK" } else { "FAILED (exit $code)" }
    Write-Summary ("[{0}/{5}] {1}: {2}  {3:N2} h  log: {4}" -f $n, $v.Name, $status, $hours, $log, $Variants.Count)
    $results += [pscustomobject]@{ N = $n; Run = $v.Name; Status = $status; Hours = [math]::Round($hours, 2) }
}

[Win32.Power]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null   # allow sleep again
Write-Summary "=== run finished ==="
$results | Format-Table -AutoSize | Out-String | Tee-Object -FilePath $Summary -Append
Write-Host "Next: python scripts\04_extend.py --blind-ctx cpd21_c10   (run it any time; unfinished runs are skipped)"
