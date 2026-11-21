<#
.SYNOPSIS
Independent Codex committee review in a fresh, read-only, ephemeral session.

Writes into <TaskDir>/round-<N>/:
  review_codex_prompt.md, review_codex_events.jsonl, review_codex_stderr.txt, review_codex.json
#>
param(
    [Parameter(Mandatory = $true)][string]$TaskDir,
    [Parameter(Mandatory = $true)][int]$Round,
    [string]$Model,   # overrides the difficulty tier
    [string]$Effort,  # overrides the difficulty tier
    [string]$Focus    # optional: the key code or risks the reviewer should concentrate on
)
. "$PSScriptRoot\Common.ps1"

$TaskDir = (Resolve-Path -LiteralPath $TaskDir).Path
$roundDir = Get-RoundDir $TaskDir $Round
$planPath = Join-Path $TaskDir 'plan.md'
$diffPath = Join-Path $roundDir 'diff_cumulative.patch'
if (-not (Test-Path -LiteralPath $diffPath)) { throw "Run Invoke-CodexImplement.ps1 for round $Round first." }

$status = Get-TaskStatus $TaskDir
$tier = Get-TaskTier $status
if (-not $Model) { $Model = $tier.review_model }
if (-not $Effort) { $Effort = $tier.review_effort }
$python = if ($status.python) { $status.python } else { Get-PythonCommand }
$plan = Read-Utf8File $planPath
$diff = Read-Utf8File $diffPath
$focusText = if ($Focus) { "Focus areas named by the planner: $Focus" } else { 'Focus: the changed code paths and every acceptance criterion.' }

$prompt = @"
You are an independent reviewer on a two-member acceptance committee. The other
member is Claude, reviewing separately. Work is accepted only if both approve.
You did not write this change. Be skeptical and concrete, and be efficient.

Repository root: $($script:RepoRoot)
Python interpreter: $python
$focusText

Instructions:
- The plan and the full diff are included below; do not re-read them from disk.
  Open other files only when the diff alone cannot settle a criterion.
- Check every acceptance criterion. Run a verification command only if it is read-only
  (your sandbox is read-only); otherwise record it as not_run and say why.
- Check AGENTS.md conventions (English-only files, recorded seeds/configs, no scope creep).
- Mark an issue "blocking" only if an acceptance criterion fails, the change is incorrect,
  or it violates AGENTS.md. Style preferences are "non_blocking".
- Think about the environment the code will run in (Windows, locale encoding, paths with
  spaces) and about inputs the tests do not cover.
- verdict = "approve" only if there are no blocking issues. Set reviewer to "codex".
  Evidence must quote real command output or file lines.

=== PLAN ===
$plan

=== CUMULATIVE DIFF ===
$diff
"@
$promptFile = Join-Path $roundDir 'review_codex_prompt.md'
Write-Utf8File $promptFile $prompt

$outJson = Join-Path $roundDir 'review_codex.json'
$codexArgs = (Get-CodexBaseArgs $Model $Effort) + @('--ephemeral', '-s', 'read-only',
               '--output-schema', (Join-Path $script:SkillDir 'review_schema.json'),
               '-o', $outJson)
$eventsFile = Join-Path $roundDir 'review_codex_events.jsonl'
$exit = Invoke-Codex $codexArgs $promptFile $eventsFile (Join-Path $roundDir 'review_codex_stderr.txt')
Protect-SecretsInFile $outJson
$usage = Get-CodexUsage $eventsFile
foreach ($e in $status.rounds) {
    if ($e.round -eq $Round) {
        $e | Add-Member -Force -NotePropertyName review_model -NotePropertyValue $Model
        $e | Add-Member -Force -NotePropertyName review_effort -NotePropertyValue $Effort
        $e | Add-Member -Force -NotePropertyName review_usage -NotePropertyValue $usage
    }
}
Save-TaskStatus $TaskDir $status

$review = (Read-Utf8File $outJson) | ConvertFrom-Json
Write-Output "model: $Model ($Effort); codex exit code: $exit"
Write-Output "tokens: input $($usage.input_tokens) (cached $($usage.cached_input_tokens)), output $($usage.output_tokens)"
Write-Output "codex verdict: $($review.verdict)"
Write-Output "review: $outJson"
