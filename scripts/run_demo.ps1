param(
    [string]$PythonExe = ".\.venv\Scripts\python.exe",
    [string]$OutDir = "out\demo",
    [string]$MasterCsv = "Master_Microphone_Frequency_Data.csv"
)

if (-not (Test-Path $PythonExe)) {
    Write-Error "Python executable not found at $PythonExe"
    exit 1
}

& $PythonExe -m pip install -e .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PythonExe -m atkfc_app demo --out $OutDir --master-csv $MasterCsv
exit $LASTEXITCODE
