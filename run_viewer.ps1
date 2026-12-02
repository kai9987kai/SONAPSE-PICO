# Start the SONAPSE-PICO GUI on http://127.0.0.1:5185
Set-Location $PSScriptRoot
$env:PYTHONPATH = "src"
python -m sonapse_pico.viewer --port 5185
