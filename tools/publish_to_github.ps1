# Publishes this repository to GitHub in one go.
#
#   powershell -ExecutionPolicy Bypass -File F:\ElegansSoftwareX\tools\publish_to_github.ps1
#
# It asks for a personal access token, creates the repository if it does not exist yet,
# pushes `main` and the `v1.0.0` tag, then removes the temporary credentials it used.
# The token is never written to .git\config, to the remote URL, or to disk after the run.

param(
    [string]$Owner = "",
    [string]$Repo = "nematode-check",
    [string]$Visibility = "public",
    [switch]$FromClipboard
)

$ErrorActionPreference = "Stop"

$git = Join-Path $env:LOCALAPPDATA "PortableGit\cmd\git.exe"
if (-not (Test-Path $git)) { $git = (Get-Command git).Source }
$root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path (Join-Path $root ".git"))) { throw "Not a git repository: $root" }

if (-not $Owner) { $Owner = (Read-Host "GitHub user or organisation") }
if (-not $Owner) { throw "An owner is required" }

$token = $env:GITHUB_TOKEN
if (-not $token -and $FromClipboard) { $token = (Get-Clipboard -Raw) }
if ($token) { $token = $token.Trim() }
if (-not $token) {
    $secure = Read-Host "Personal access token (input is hidden)" -AsSecureString
    $token = [Runtime.InteropServices.Marshal]::PtrToStringAuto(
        [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
}
if (-not $token) { throw "A token is required" }

$headers = @{ Authorization = "Bearer $token"; "User-Agent" = "NematodeCheck-release" }
$api = "https://api.github.com"

# --- 1. the repository ----------------------------------------------------------
try {
    Invoke-RestMethod "$api/repos/$Owner/$Repo" -Headers $headers | Out-Null
    "repository exists: https://github.com/$Owner/$Repo"
} catch {
    "creating https://github.com/$Owner/$Repo ..."
    $body = @{
        name        = $Repo
        private     = ($Visibility -ne "public")
        description = "Interactive desktop review of C. elegans viability in time-lapse plate recordings"
        has_issues  = $true
        has_wiki    = $false
    } | ConvertTo-Json
    Invoke-RestMethod "$api/user/repos" -Method Post -Headers $headers -Body $body | Out-Null
    "created"
}

# --- 2. push, with the token supplied through a throw-away askpass file ----------
$askpass = Join-Path $env:TEMP "git-askpass-$PID.cmd"
try {
    Set-Content -Path $askpass -Encoding ascii -Value "@echo off`r`necho $token"
    $env:GIT_ASKPASS = $askpass
    $env:GIT_TERMINAL_PROMPT = "0"

    Push-Location $root
    & $git remote remove origin 2>$null
    & $git remote add origin "https://github.com/$Owner/$Repo.git"
    $url = "https://github.com/$Owner/$Repo.git"

    "pushing main ..."
    & $git push -u origin main
    if ($LASTEXITCODE -ne 0) { throw "push of main failed" }

    "pushing tag v1.0.0 ..."
    & $git push origin v1.0.0
    if ($LASTEXITCODE -ne 0) { throw "push of the tag failed" }

    "done: https://github.com/$Owner/$Repo/tree/v1.0.0"
} finally {
    Remove-Item $askpass -Force -ErrorAction SilentlyContinue
    Remove-Item Env:\GIT_ASKPASS -ErrorAction SilentlyContinue
    Remove-Item Env:\GIT_TERMINAL_PROMPT -ErrorAction SilentlyContinue
    Pop-Location
    $token = $null
}
