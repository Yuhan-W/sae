<#
.SYNOPSIS
Combine review_<reviewer>.json files (status.json "reviewers": codex, claude, optionally
gemini) into the committee verdict.

Accepted only if EVERY reviewer approves and neither lists a blocking issue.
Writes round-<N>/verdict.md and, when rejected, round-<N>/feedback.md for the
next implementation round. Updates status.json.
Exit code: 0 = accepted, 1 = changes requested, 2 = rejected at max rounds.
#>
param(
    [Parameter(Mandatory = $true)][string]$TaskDir,
    [Parameter(Mandatory = $true)][int]$Round
)
. "$PSScriptRoot\Common.ps1"

$TaskDir = (Resolve-Path -LiteralPath $TaskDir).Path
$roundDir = Get-RoundDir $TaskDir $Round
$status = Get-TaskStatus $TaskDir

function Read-Review([string]$Name) {
    $p = Join-Path $roundDir "review_$Name.json"
    if (-not (Test-Path -LiteralPath $p)) { throw "Missing $p" }
    $r = (Read-Utf8File $p) | ConvertFrom-Json
    foreach ($k in 'verdict', 'summary', 'issues', 'verification') {
        if ($null -eq $r.$k) { throw "$p is missing field '$k'" }
    }
    $blocking = @($r.issues | Where-Object { $_.severity -eq 'blocking' })
    $effective = if ($r.verdict -eq 'approve' -and $blocking.Count -eq 0) { 'approve' } else { 'request_changes' }
    return [pscustomobject]@{ Name = $Name; Review = $r; Blocking = $blocking; Effective = $effective }
}

$reviews = @(Get-TaskReviewers $status | ForEach-Object { Read-Review $_ })
$accepted = (@($reviews | Where-Object { $_.Effective -ne 'approve' })).Count -eq 0

$lines = @("# Committee verdict: round $Round", '')
$lines += "| Reviewer | Stated verdict | Blocking issues | Effective vote |"
$lines += "| --- | --- | --- | --- |"
foreach ($r in $reviews) {
    $lines += "| $($r.Name) | $($r.Review.verdict) | $($r.Blocking.Count) | $($r.Effective) |"
}
$lines += ''
$decision = if ($accepted) { 'ACCEPTED' } elseif ($Round -ge $status.max_rounds) { 'REJECTED (max rounds reached; escalate to the user)' } else { 'CHANGES REQUESTED' }
$lines += "**Decision: $decision**"
$lines += ''
foreach ($r in $reviews) {
    $lines += "## $($r.Name)"
    $lines += ''
    $lines += $r.Review.summary
    $lines += ''
    if (@($r.Review.issues).Count) {
        $lines += 'Issues:'
        foreach ($i in $r.Review.issues) { $lines += "- [$($i.severity)] $($i.location): $($i.description) Fix: $($i.suggested_fix)" }
        $lines += ''
    }
    $lines += 'Verification:'
    foreach ($v in $r.Review.verification) { $lines += "- [$($v.result)] $($v.check): $($v.evidence)" }
    $lines += ''
}
Write-Utf8File (Join-Path $roundDir 'verdict.md') ($lines -join "`n")

if (-not $accepted) {
    $fb = @("Committee feedback for round $Round (every reviewer must approve).", '')
    foreach ($r in $reviews) {
        $fb += "## From $($r.Name) (vote: $($r.Effective))"
        $fb += $r.Review.summary
        foreach ($i in $r.Review.issues) { $fb += "- [$($i.severity)] $($i.location): $($i.description) Suggested fix: $($i.suggested_fix)" }
        foreach ($v in @($r.Review.verification | Where-Object { $_.result -eq 'fail' })) { $fb += "- [failed check] $($v.check): $($v.evidence)" }
        $fb += ''
    }
    Write-Utf8File (Join-Path $roundDir 'feedback.md') ($fb -join "`n")
}

foreach ($e in $status.rounds) {
    if ($e.round -eq $Round) {
        foreach ($r in $reviews) { $e | Add-Member -Force -NotePropertyName $r.Name -NotePropertyValue $r.Effective }
        $e.verdict = $decision
    }
}
if ($accepted) { $status.state = 'accepted'; $status.final_verdict = "accepted in round $Round" }
elseif ($Round -ge $status.max_rounds) { $status.state = 'escalated'; $status.final_verdict = "rejected after $Round rounds" }
else { $status.state = 'changes_requested' }
Save-TaskStatus $TaskDir $status


Write-Output "Decision: $decision"
Write-Output "verdict: $(Join-Path $roundDir 'verdict.md')"
if ($accepted) { exit 0 } elseif ($Round -ge $status.max_rounds) { exit 2 } else { exit 1 }
