$footballvisionRoot = Split-Path -Parent $PSScriptRoot
$footballvisionData = Join-Path $footballvisionRoot '.data\local'

Set-Location $footballvisionRoot
$pythonPaths = @(
    (Join-Path $footballvisionRoot 'backend\src'),
    (Join-Path $footballvisionRoot 'worker\src'),
    $env:PYTHONPATH
) | Where-Object { $_ }
$env:PYTHONPATH = [string]::Join([IO.Path]::PathSeparator, $pythonPaths)
$env:FOOTBALLVISION_DATABASE_PATH = Join-Path $footballvisionData 'footballvision.sqlite3'
$env:FOOTBALLVISION_LOCAL_STORAGE_ROOT = Join-Path $footballvisionData 'uploads'
$env:FOOTBALLVISION_ANALYSIS_ROOT = Join-Path $footballvisionData 'analysis'
$env:YOLO_CONFIG_DIR = Join-Path $footballvisionData 'ultralytics'
