# Local build; no machine-wide changes, dependencies or live-game integration.
$ErrorActionPreference = 'Stop'
$before = $env:Path
Push-Location $PSScriptRoot
try {
    if ($env:BROTATO_RUST_BIN) { $env:Path = "$env:BROTATO_RUST_BIN;$before" }
    cargo build --locked --release --offline
    if ($LASTEXITCODE) { throw 'Rust build failed' }
    cargo test --locked --release --offline
    if ($LASTEXITCODE) { throw 'Rust tests failed' }
    $py = "$env:USERPROFILE\miniconda3\envs\bota_ai\python.exe"
    & $py -B test_adapter.py
    if ($LASTEXITCODE) { throw 'Adapter tests failed' }
} finally {
    $env:Path = $before
    Pop-Location
}
