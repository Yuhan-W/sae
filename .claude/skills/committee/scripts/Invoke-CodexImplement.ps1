<#
.SYNOPSIS
Have Codex implement plan.md (plus feedback from the previous round) in the repo.

Writes into <TaskDir>/round-<N>/:
  impl_prompt.md, codex_impl_events.jsonl, codex_impl_stderr.txt,
  codex_impl_summary.md, diff_round.patch, diff_cumulative.patch
#>
param(
    [Parameter(Mandatory = $true)][string]$TaskDir,
    [Parameter(Mandatory = $true)][int]$Round,
    [string]$Model,   # overrides the difficulty tier
    [string]$Effort   # overrides the difficulty tier
)
. "$PSScriptRoot\Common.ps1"

$TaskDir = (Resolve-Path -LiteralPath $TaskDir).Path
$status = Get-TaskStatus $TaskDir
if ($Round -gt $status.max_rounds) { throw "Round $Round exceeds max_rounds ($($status.max_rounds)). Escalate to the user." }
$plan = Read-Utf8File (Join-Path $TaskDir 'plan.md')
if (-not $plan.Trim()) { throw "plan.md is missing or empty in $TaskDir" }

$roundDir = Get-RoundDir $TaskDir $Round
$feedback = ''
if ($Round -gt 1) {
    $feedback = Read-Utf8File (Join-Path (Get-RoundDir $TaskDir ($Round - 1)) 'feedback.md')
    if (-not $feedback.Trim()) { throw "Round $Round needs round-$($Round - 1)/feedback.md" }
}

$tier = Get-TaskTier $status
if (-not $Model) { $Model = $tier.impl_model }
if (-not $Effort) { $Effort = $tier.impl_effort }
$python = if ($status.python) { $status.python } else { Get-PythonCommand }

$prompt = @"
You are the implementer in a plan -> implement -> committee-review workflow.
The plan below is complete and self-contained: it lists the context you need, the exact
files to touch, the constraints, the acceptance criteria and the verification commands.

Repository root: $($script:RepoRoot)
Python interpreter: $python  (use this exact command; ``python`` may not be on PATH in your sandbox)

Rules:
- Follow AGENTS.md (all files, comments and docstrings in English).
- Implement exactly the plan. Do not expand scope or refactor unrelated code.
- Read only the files the plan names unless one is genuinely needed; do not survey the repository.
- Do not modify anything under agent_log/, .agent_work/ or .claude/.
- Do not run git commit, git push, git checkout, git reset, git stash, or edit git config.
- Run each verification command in the plan once after implementing; fix and rerun only on failure,
  at most twice. Report real output.
- Finish with a short summary: files changed, each verification command with its result,
  and anything you could not do.

=== PLAN ===
$plan
"@
if ($feedback) {
    $prompt += @"

=== COMMITTEE FEEDBACK FROM ROUND $($Round - 1) (address every blocking item) ===
$feedback
"@
}
$promptFile = Join-Path $roundDir 'impl_prompt.md'
Write-Utf8File $promptFile $prompt

$before = New-TreeSnapshot
$codexArgs = (Get-CodexBaseArgs $Model $Effort) + @('-s', 'workspace-write',
          '-o', (Join-Path $roundDir 'codex_impl_summary.md'))
$eventsFile = Join-Path $roundDir 'codex_impl_events.jsonl'
$exit = Invoke-Codex $codexArgs $promptFile $eventsFile (Join-Path $roundDir 'codex_impl_stderr.txt')
$usage = Get-CodexUsage $eventsFile
Protect-SecretsInFile (Join-Path $roundDir 'codex_impl_summary.md')
$after = New-TreeSnapshot

Write-Utf8File (Join-Path $roundDir 'diff_round.patch') (Get-TreeDiff $before $after)
Write-Utf8File (Join-Path $roundDir 'diff_cumulative.patch') (Get-TreeDiff $status.base_tree $after)

$entry = [ordered]@{ round = $Round; impl_model = $Model; impl_effort = $Effort; impl_exit = $exit; impl_usage = $usage
                     tree_before = $before; tree_after = $after; review_model = $null; review_effort = $null; review_usage = $null
                     codex = $null; claude = $null; verdict = $null }
$status.rounds = @($status.rounds | Where-Object { $_.round -ne $Round }) + @([pscustomobject]$entry)
$status.state = 'implemented'
Save-TaskStatus $TaskDir $status

Write-Output "model: $Model ($Effort); codex exit code: $exit"
Write-Output "tokens: input $($usage.input_tokens) (cached $($usage.cached_input_tokens)), output $($usage.output_tokens)"
Write-Output "summary: $(Join-Path $roundDir 'codex_impl_summary.md')"
Write-Output "cumulative diff: $(Join-Path $roundDir 'diff_cumulative.patch')"
if ($before -eq $after) { Write-Output 'WARNING: Codex made no changes to the working tree.' }
