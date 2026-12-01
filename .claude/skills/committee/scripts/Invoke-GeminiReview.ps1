<#
.SYNOPSIS
Optional third committee review by Gemini CLI in a fresh, read-only (plan mode) headless session.

Runs only for tasks whose status.json lists "gemini" in reviewers (set by New-CommitteeTask.ps1
when the Gemini CLI is installed and signed in).

Writes into <TaskDir>/round-<N>/:
  review_gemini_prompt.md, review_gemini_raw.json, review_gemini_stderr.txt, review_gemini.json
#>
param(
    [Parameter(Mandatory = $true)][string]$TaskDir,
    [Parameter(Mandatory = $true)][int]$Round,
    [string]$Model,   # overrides $script:GeminiTiers (default: CLI model routing)
    [string]$Focus    # optional: the key code or risks the reviewer should concentrate on
)
. "$PSScriptRoot\Common.ps1"

$TaskDir = (Resolve-Path -LiteralPath $TaskDir).Path
$roundDir = Get-RoundDir $TaskDir $Round
$planPath = Join-Path $TaskDir 'plan.md'
$diffPath = Join-Path $roundDir 'diff_cumulative.patch'
if (-not (Test-Path -LiteralPath $diffPath)) { throw "Run Invoke-CodexImplement.ps1 for round $Round first." }

$status = Get-TaskStatus $TaskDir
if ((Get-TaskReviewers $status) -notcontains 'gemini') {
    throw 'This task does not list gemini as a reviewer (see status.json reviewers).'
}
$geminiExe = Get-GeminiExecutable
if (-not $geminiExe) { throw 'Gemini CLI not found. Run: npm install -g @google/gemini-cli' }
if (-not (Test-GeminiReady)) { throw 'Gemini CLI is not signed in. Run `gemini` once in a terminal, or set GEMINI_API_KEY.' }

$d = if ($status.difficulty) { $status.difficulty } else { 'standard' }
if (-not $Model) { $Model = $script:GeminiTiers[$d] }
$python = if ($status.python) { $status.python } else { Get-PythonCommand }
$plan = Read-Utf8File $planPath
$diff = Read-Utf8File $diffPath
$schema = Read-Utf8File (Join-Path $script:SkillDir 'review_schema.json')
$focusText = if ($Focus) { "Focus areas named by the planner: $Focus" } else { 'Focus: the changed code paths and every acceptance criterion.' }

$prompt = @"
You are an independent reviewer on an acceptance committee. The other members are a
Codex reviewer and Claude, each reviewing separately. Work is accepted only if every
member approves. You did not write this change. Be skeptical and concrete, and be efficient.

Repository root: $($script:RepoRoot)
Python interpreter: $python
$focusText

Instructions:
- The plan and the full diff are included below; do not re-read them from disk.
  Open other files only when the diff alone cannot settle a criterion.
- You are in read-only mode: do not edit files. Record verification commands you could
  not run as not_run and say why.
- Check every acceptance criterion and AGENTS.md conventions (English-only files,
  recorded seeds/configs, no scope creep).
- Mark an issue "blocking" only if an acceptance criterion fails, the change is incorrect,
  or it violates AGENTS.md. Style preferences are "non_blocking".
- Think about the environment the code will run in (Windows, locale encoding, paths with
  spaces) and about inputs the tests do not cover.
- verdict = "approve" only if there are no blocking issues. Set reviewer to "gemini".
  Evidence must quote real command output or file lines.

Output format: reply with ONE JSON object and nothing else (no prose, no code fence),
conforming to this JSON schema:
$schema

=== PLAN ===
$plan

=== CUMULATIVE DIFF ===
$diff
"@
$promptFile = Join-Path $roundDir 'review_gemini_prompt.md'
Write-Utf8File $promptFile $prompt

$rawFile = Join-Path $roundDir 'review_gemini_raw.json'
$errFile = Join-Path $roundDir 'review_gemini_stderr.txt'
# The prompt arrives on stdin; -p adds a one-line instruction and selects headless mode.
$argList = @('-p', '"Review the change described on stdin and answer with the JSON object only."',
             '--approval-mode', 'plan', '--skip-trust', '-o', 'json')
if ($Model) { $argList += @('-m', $Model) }
$proc = Start-Process -FilePath $geminiExe -ArgumentList ($argList -join ' ') `
    -WorkingDirectory $script:RepoRoot -RedirectStandardInput $promptFile `
    -RedirectStandardOutput $rawFile -RedirectStandardError $errFile -NoNewWindow -Wait -PassThru
Protect-SecretsInFile $rawFile
Protect-SecretsInFile $errFile
$exit = $proc.ExitCode

# -o json prints {"response": "...", "stats": {...}}; the review JSON is inside "response".
$rawText = Read-Utf8File $rawFile
$start = $rawText.IndexOf('{')
if ($exit -ne 0 -or $start -lt 0) {
    $why = ((Read-Utf8File $errFile) -split "`r?`n" | Where-Object { $_ -match '(?i)error' } | Select-Object -Last 2) -join ' | '
    throw "Gemini exited with code $exit and no JSON output. $why (full log: $errFile)"
}
$envelope = $rawText.Substring($start) | ConvertFrom-Json
$text = [string]$envelope.response
$text = ($text -replace '(?m)^\s*```(?:json)?\s*$', '').Trim()
$i = $text.IndexOf('{'); $j = $text.LastIndexOf('}')
if ($i -lt 0 -or $j -le $i) { throw "Gemini response contains no JSON object. See $rawFile" }
$review = $text.Substring($i, $j - $i + 1) | ConvertFrom-Json
foreach ($k in 'verdict', 'summary', 'issues', 'verification') {
    if ($null -eq $review.$k) { throw "Gemini review is missing field '$k'. See $rawFile" }
}
if (@('approve', 'request_changes') -notcontains $review.verdict) { throw "Gemini verdict '$($review.verdict)' is not approve/request_changes." }
$review | Add-Member -Force -NotePropertyName reviewer -NotePropertyValue 'gemini'
$outJson = Join-Path $roundDir 'review_gemini.json'
Write-Utf8File $outJson (Protect-Secrets ($review | ConvertTo-Json -Depth 6))

# Token usage per model from the CLI stats block.
$usage = [ordered]@{}
if ($envelope.stats.models) {
    foreach ($p in $envelope.stats.models.PSObject.Properties) { $usage[$p.Name] = $p.Value.tokens }
}
foreach ($e in $status.rounds) {
    if ($e.round -eq $Round) {
        $e | Add-Member -Force -NotePropertyName gemini_model -NotePropertyValue ($(if ($Model) { $Model } else { 'cli-default' }))
        $e | Add-Member -Force -NotePropertyName gemini_usage -NotePropertyValue ([pscustomobject]$usage)
    }
}
Save-TaskStatus $TaskDir $status

Write-Output "gemini models used: $(($usage.Keys) -join ', '); exit code: $exit"
Write-Output "gemini verdict: $($review.verdict)"
Write-Output "review: $outJson"
