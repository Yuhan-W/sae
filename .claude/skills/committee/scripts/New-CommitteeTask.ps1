<#
.SYNOPSIS
Create a local committee working folder under .agent_work/<author>/ (gitignored) and record the baseline.

.PARAMETER Difficulty
simple | standard | complex. Selects the Codex model tier (see $script:Tiers in Common.ps1).

.EXAMPLE
.\New-CommitteeTask.ps1 -Slug add-filename-check -Title "Add ASCII filename check" -Difficulty simple
#>
param(
    [Parameter(Mandatory = $true)][ValidatePattern('^[a-z0-9][a-z0-9-]*$')][string]$Slug,
    [Parameter(Mandatory = $true)][string]$Title,
    [Parameter(Mandatory = $true)][ValidateSet('simple', 'standard', 'complex')][string]$Difficulty,
    [switch]$NoGemini   # skip the optional Gemini reviewer even if the CLI is ready
)
. "$PSScriptRoot\Common.ps1"

Assert-CodexReady

$reviewers = @('codex', 'claude')
if (-not $NoGemini) {
    if (Test-GeminiReady) { $reviewers = @('codex', 'gemini', 'claude') }
    elseif (Get-GeminiExecutable) { Write-Warning 'Gemini CLI is installed but not signed in (run `gemini` once, or set GEMINI_API_KEY); continuing without the Gemini reviewer.' }
}

$tier = $script:Tiers[$Difficulty]
Assert-CodexModel $tier.impl_model $tier.impl_effort
Assert-CodexModel $tier.review_model $tier.review_effort

$date = Get-Date -Format 'yyyy-MM-dd'
$taskDir = Join-Path $script:AuthorWorkRoot "$date-$Slug"
if (Test-Path -LiteralPath $taskDir) { throw "Task folder already exists: $taskDir" }
New-Item -ItemType Directory -Path $taskDir -Force | Out-Null

$status = [ordered]@{
    title          = $Title
    author         = $script:LogAuthor
    slug           = $Slug
    difficulty     = $Difficulty
    created        = (Get-Date).ToString('yyyy-MM-ddTHH:mm:sszzz')
    git_head       = (& git -C $script:RepoRoot rev-parse HEAD).Trim()
    base_tree      = New-TreeSnapshot
    codex_version  = (& (Get-CodexExecutable) --version 2>$null | Out-String).Trim()
    python         = Get-PythonCommand
    reviewers      = $reviewers
    max_rounds     = $script:MaxRounds
    rounds         = @()
    state          = 'planning'
    final_verdict  = $null
}
Save-TaskStatus $taskDir $status
Write-Output $taskDir
Write-Output "implementer: $($tier.impl_model) ($($tier.impl_effort)); codex reviewer: $($tier.review_model) ($($tier.review_effort))"
Write-Output "committee: $($reviewers -join ', ')"
