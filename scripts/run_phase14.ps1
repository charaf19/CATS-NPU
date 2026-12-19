param([string]$Destination="results/phase14")
$ErrorActionPreference="Stop"
$env:PYTHONPATH="$PWD\src"
$env:PYTHONNOUSERSITE="1"
$env:PYTHONDONTWRITEBYTECODE="1"
$protocol=Get-Content -Raw results/phase14/protocol.json | ConvertFrom-Json
$log="$Destination/logs"
if ((Test-Path $log) -or (Test-Path "$Destination/execution_log.json")) {throw "Existing evidence"}
New-Item -ItemType Directory -Path $log | Out-Null
$records=@()
foreach($row in $protocol.schedule){
    $v,$s=$row
    $start=[DateTime]::UtcNow.ToString("o")
    Write-Output "Starting $v / $s at $start"
    $python=".venv-phase14-$v/Scripts/python.exe"
    & $python -m scripts.phase14_run $v $s $Destination *> "$log/$v-$s.txt"
    $code=$LASTEXITCODE
    $records+=@{version=$v;session=$s;start=$start;end=[DateTime]::UtcNow.ToString("o");exit=$code}
    ConvertTo-Json -InputObject $records | Set-Content "$Destination/execution_log.json" -Encoding utf8
    if($code -ne 0){throw "Stopped, see $log/$v-$s.txt"}
}
