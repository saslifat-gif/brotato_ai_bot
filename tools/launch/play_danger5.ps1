# Run a single local game. Only this checkout's bridge is visible to its loader.
[CmdletBinding()]
param(
    [string]$GameDir = 'C:\Program Files (x86)\Steam\steamapps\common\Brotato',
    [string]$Python = "$env:USERPROFILE\miniconda3\envs\bota_ai\python.exe",
    [string]$UserDir = "$env:APPDATA\Brotato",
    [string]$Models = 'models\online-learning-20261216-222804-horde-boss-upaiozuf',
    [string]$ResultsDir,
    [ValidatePattern('^[0-9]+$')][string]$WorkshopId = '3741034628',
    [int]$Seed = 25,
    [ValidatePattern('^(WellRounded|Ranger|Demon|Entrepreneur|character_[a-z0-9_]+)$')][string]$Character = 'WellRounded',
    [switch]$ManualStart,
    [switch]$PickCharacter,
    [switch]$Fullscreen,
    [switch]$Borderless,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
if ($ManualStart -and $PickCharacter) { throw 'Use either -ManualStart or -PickCharacter.' }
if ($Fullscreen -and $Borderless) { throw 'Select one display mode.' }
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (!$CheckOnly -and (Get-Process -Name Brotato -ErrorAction SilentlyContinue)) {
    throw 'Close the open game before connecting another player to the local bridge.'
}
foreach ($path in @($Python, "$GameDir\Brotato.exe")) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing $path" }
}
$profiles = @(Get-ChildItem -LiteralPath $UserDir -Directory -Filter '765*' |
    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'save_v3_2.json') })
if ($profiles.Count -ne 1) { throw 'Expected one local Steam player with a version 3.2 save.' }
$source = $profiles[0].FullName
$settings = Get-Content -Raw -Encoding UTF8 -LiteralPath "$source\settings.json" | ConvertFrom-Json
$settings.settings.endless_mode_toggled = $false
$settings.settings.coop_mode_toggled = $false
$settings.settings.fullscreen = [bool]$Fullscreen
$settings.settings.pause_on_focus_lost = $false
$settings.settings.retry_wave = $false
$settings.settings.volume.master = 0
foreach ($key in 'damage','health','speed') { $settings.settings.enemy_scaling.$key = 1 }
$tag = (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
$lab = Join-Path $root "models\danger5-$tag"
if (!$ResultsDir) { $ResultsDir = "$lab\attempt" }
if (Test-Path -LiteralPath $ResultsDir) { throw 'Choose an unused results directory.' }
$ResultsDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ResultsDir)
if (!$CheckOnly) {
    Push-Location -LiteralPath $root
    try {
        $GameDir = & $Python -m v4.d5_runtime $GameDir $lab $WorkshopId
        if ($LASTEXITCODE -ne 0) { throw 'Could not stage the separate game and mod directory.' }
    } finally {
        Pop-Location
    }
}
$profile = "$lab\profile\Brotato"
$player = Join-Path $profile $profiles[0].Name
New-Item -ItemType Directory -Path $player | Out-Null
if (!$CheckOnly) { Copy-Item -LiteralPath "$source\save_v3_2.json" -Destination $player }
$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText("$player\settings.json", ($settings | ConvertTo-Json -Depth 30 -Compress), $utf8)
$oldApp = $env:APPDATA
$oldSteam = $env:SteamAppId
$oldGame = $env:SteamGameId
$oldEvaluation = $env:BROTATO_EVAL_NO_RETRY
$oldBorderless = $env:BROTATO_EVAL_BORDERLESS
$oldPath = $env:PYTHONPATH
$oldEncoding = $env:PYTHONUTF8
Push-Location -LiteralPath $root
try {
    $env:PYTHONPATH = "$root\src;$root"
    $env:PYTHONUTF8 = '1'
    $characterId = switch ($Character) {
        'Ranger' { 'character_ranger' }
        'Demon' { 'character_demon' }
        'Entrepreneur' { 'character_entrepreneur' }
        'WellRounded' { 'character_well_rounded' }
        default { $Character }
    }
    $weapon = switch ($Character) {
        'Demon' { 'Ghost Axe' }
        'Entrepreneur' { 'Double Barrel Shotgun' }
        { $_ -like 'character_*' } { 'a compatible starting loadout' }
        default { 'SMG' }
    }
    $opts = @('--profile', $profile, '--models', $Models, '--seed', "$Seed", '--character', $characterId)
    if ($Borderless) { $opts += '--require-borderless' }
    if ($PickCharacter) { $opts += '--pick-character' }
    elseif (!$ManualStart) { $opts += '--auto-start' }
    Write-Host "Isolated run folder is $lab"
    if ($CheckOnly) {
        & $Python -u -m v4.danger5 @opts --output "$lab\preflight" --check
        if ($LASTEXITCODE -ne 0) { throw 'Checkpoint preflight failed.' }
        return
    }
    $env:APPDATA = "$lab\profile"
    $env:SteamAppId = '1942280'
    $env:SteamGameId = '1942280'
    $env:BROTATO_EVAL_NO_RETRY = '1'
    $env:BROTATO_EVAL_BORDERLESS = if ($Borderless) { '1' } else { '0' }
    $gameArgs = @('--enable-mods', '--audio-driver', 'Dummy')
    if ($Fullscreen) { $gameArgs += '--fullscreen' }
    elseif ($Borderless) { $gameArgs += '--windowed' }
    else { $gameArgs += '--windowed', '--resolution', '1280x720' }
    $game = Start-Process -FilePath "$GameDir\Brotato.exe" -WorkingDirectory $GameDir -PassThru -WindowStyle Normal -ArgumentList $gameArgs
    $env:APPDATA = $oldApp
    $env:SteamAppId = $oldSteam
    $env:SteamGameId = $oldGame
    $env:BROTATO_EVAL_NO_RETRY = $oldEvaluation
    $env:BROTATO_EVAL_BORDERLESS = $oldBorderless
    if ($PickCharacter) {
        Write-Host 'Choose Start, then Entrepreneur, Demon, Well-Rounded or Ranger. Leave the weapon to the bot.'
    } elseif ($ManualStart) {
        Write-Host "After the bridge connects, choose Start, $Character, $weapon and Danger 5 in Crash Zone."
    } else {
        Write-Host "The bot will select $Character, $weapon and Danger 5 in Crash Zone and play one game."
    }
    & $Python -u -m v4.danger5 @opts --output $ResultsDir
    if ($LASTEXITCODE -ne 0) { throw 'Controller failed. See the attempt folder.' }
    & $Python -m v4.verify_danger5 $ResultsDir
    if ($LASTEXITCODE -ne 0) { throw 'The recorded result could not be verified.' }
    Write-Host "Match report saved to $ResultsDir\report.html"
} finally {
    $env:BROTATO_EVAL_NO_RETRY = $oldEvaluation
    $env:BROTATO_EVAL_BORDERLESS = $oldBorderless
    $env:APPDATA = $oldApp
    $env:SteamAppId = $oldSteam
    $env:SteamGameId = $oldGame
    $env:PYTHONPATH = $oldPath
    $env:PYTHONUTF8 = $oldEncoding
    Pop-Location
}
