param(
    [ValidateSet("default", "large-only", "tiny-only", "base-only", "all-ultralytics", "meta-official", "skip")]
    [string]$SamVariant = "default",

    [string]$SamDir = "",
    [switch]$DryRun,
    [switch]$ForceLowDisk
)

$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Arguments = @("$ScriptRoot/download_vlm_and_sam.py", "--sam-variant", $SamVariant)

if ($SamDir) { $Arguments += @("--sam-dir", $SamDir) }
if ($DryRun) { $Arguments += "--dry-run" }
if ($ForceLowDisk) { $Arguments += "--force-low-disk" }

python @Arguments
exit $LASTEXITCODE
