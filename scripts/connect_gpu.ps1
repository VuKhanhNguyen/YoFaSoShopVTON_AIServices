# Lấy host/port/key từ .env laptop; -Tunnel giữ cửa sổ mở để forward API cho cả Local và Docker Desktop.
param([switch]$Tunnel)
$serviceRoot = Split-Path -Parent $PSScriptRoot
$gpuConfig = @{}
foreach ($line in Get-Content -LiteralPath (Join-Path $serviceRoot '.env')) {
    if ($line -match '^\s*(GPU_[A-Z0-9_]+)\s*=(.*)$') {
        $gpuConfig[$matches[1]] = $matches[2].Trim().Trim('"').Trim("'")
    }
}
$sshArgs = @('-i', $gpuConfig.GPU_SSH_KEY_PATH, '-p', $gpuConfig.GPU_SSH_PORT)
$destination = '{0}@{1}' -f $gpuConfig.GPU_SSH_USER, $gpuConfig.GPU_SSH_HOST
if ($Tunnel) {
    # Bind 0.0.0.0 để container Backend trên Docker Desktop (http://host.docker.internal:18000) kết nối không bị Connection refused
    $localPort = $gpuConfig.GPU_LOCAL_FORWARD_PORT
    $remotePort = $gpuConfig.GPU_REMOTE_API_PORT
    $forward = '0.0.0.0:{0}:127.0.0.1:{1}' -f $localPort, $remotePort
    Write-Host "[SSH Tunnel] $destination (remote :$remotePort) -> Laptop :$localPort (Local: http://127.0.0.1:$localPort | Docker: http://host.docker.internal:$localPort)" -ForegroundColor Cyan
    Write-Host "Giu nguyen cua so nay trong suot qua trinh chay. Nhan Ctrl+C de ngat tunnel." -ForegroundColor Yellow
    & ssh @sshArgs -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -L $forward $destination
} else {
    & ssh @sshArgs $destination
}
