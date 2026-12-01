# Shared helpers for the committee workflow scripts.
# Windows PowerShell 5.1 compatible.

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$script:Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$script:SkillDir = Split-Path -Parent $PSScriptRoot
$script:RepoRoot = (& git -C $PSScriptRoot rev-parse --show-toplevel).Trim() -replace '/', '\'
$script:LogRoot = Join-Path $script:RepoRoot 'agent_log'

# Logs are kept per person (agent_log/<author>/) so teammates do not share one folder.
# Author = $env:COMMITTEE_AUTHOR if set, else the git user.name, as a lowercase slug.
function Get-LogAuthor {
    $name = $env:COMMITTEE_AUTHOR
    if (-not $name) { $name = (& git -C $script:RepoRoot config user.name | Out-String).Trim() }
    $slug = ($name.ToLowerInvariant() -replace '[^a-z0-9]+', '-').Trim('-')
    if (-not $slug) { throw 'Cannot determine the log author. Set COMMITTEE_AUTHOR (ASCII name) or git user.name.' }
    return $slug
}
$script:LogAuthor = Get-LogAuthor
$script:AuthorLogRoot = Join-Path $script:LogRoot $script:LogAuthor
# Working files (prompts, transcripts, diffs, reviews) stay local in a gitignored folder;
# only the short summary in agent_log/<author>/LOG.md is committed.
$script:WorkRoot = Join-Path $script:RepoRoot '.agent_work'
$script:AuthorWorkRoot = Join-Path $script:WorkRoot $script:LogAuthor
$script:MaxRounds = 3

# Model tiers by task difficulty. Slugs must exist in $CODEX_HOME/models_cache.json
# (checked by Assert-CodexModel). Edit here to change the policy.
$script:Tiers = @{
    simple   = @{ impl_model = 'gpt-6-luna';    impl_effort = 'low';    review_model = 'gpt-6-luna';    review_effort = 'low' }
    standard = @{ impl_model = 'gpt-6.2-sol';   impl_effort = 'medium'; review_model = 'gpt-6.2-sol';   review_effort = 'low' }
    complex  = @{ impl_model = 'gpt-6.2-astra'; impl_effort = 'high';   review_model = 'gpt-6.2-astra'; review_effort = 'medium' }
}

# Locate the Codex CLI (npm installs codex.cmd on Windows, codex elsewhere).
function Get-CodexExecutable {
    foreach ($name in 'codex.cmd', 'codex') {
        $c = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c) { return $c.Source }
    }
    throw 'Codex CLI not found. Install Node.js 18+ and run: npm install -g @openai/codex, then codex login. See docs/agent-workflow.md (Setup).'
}

# Fail early with a clear message if Codex is missing or not logged in.
function Assert-CodexReady {
    $exe = Get-CodexExecutable
    # `codex login status` writes to stderr; PowerShell 5.1 would turn that into an error record.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { $out = (& $exe login status 2>&1 | ForEach-Object { "$_" }) -join "`n"; $code = $LASTEXITCODE }
    finally { $ErrorActionPreference = $prev }
    if ($code -ne 0 -or $out -notmatch 'Logged in') {
        throw "Codex CLI is not logged in. Run: codex login (ChatGPT account) or codex login --with-api-key. See docs/agent-workflow.md (Setup)."
    }
}

# Optional third reviewer: Gemini CLI (npm install -g @google/gemini-cli, then run `gemini`
# once to sign in, or set GEMINI_API_KEY). Returns $null when it is not installed.
function Get-GeminiExecutable {
    foreach ($name in 'gemini.cmd', 'gemini') {
        $c = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c) { return $c.Source }
    }
    return $null
}

# Gemini has no "login status" command; treat it as ready when an API key is set or the
# Google sign-in left cached OAuth credentials in ~/.gemini.
function Test-GeminiReady {
    if (-not (Get-GeminiExecutable)) { return $false }
    if ($env:GEMINI_API_KEY -or $env:GOOGLE_API_KEY -or $env:GOOGLE_GENAI_USE_VERTEXAI) { return $true }
    $gDir = Join-Path $(if ($env:GEMINI_CLI_HOME) { $env:GEMINI_CLI_HOME } else { $env:USERPROFILE }) '.gemini'
    $auth = $null
    try { $auth = ((Read-Utf8File (Join-Path $gDir 'settings.json')) | ConvertFrom-Json).security.auth.selectedType } catch { }
    # A key stored through /auth in the CLI.
    if ($auth -eq 'gemini-api-key') { return $true }
    # Personal Google sign-in ("oauth-personal") is rejected by Google as of 2026-11-30
    # ("no longer supported for Gemini Code Assist for individuals"), so it does not count.
    if ($auth -eq 'oauth-personal') { return $false }
    return (Test-Path -LiteralPath (Join-Path $gDir 'oauth_creds.json'))
}

# Gemini model per difficulty tier. $null = the CLI's default model routing.
# List available IDs with: gemini --list-models
$script:GeminiTiers = @{ simple = $null; standard = $null; complex = $null }

# Reviewers that must vote for a task (older tasks without the field: codex + claude).
function Get-TaskReviewers($Status) {
    if ($Status.reviewers) { return @($Status.reviewers) }
    return @('codex', 'claude')
}

function Get-CodexHome {
    if ($env:CODEX_HOME) { return $env:CODEX_HOME }
    return (Join-Path $env:USERPROFILE '.codex')
}

# Fail fast if a model slug is not offered to this account (never guess model IDs).
function Assert-CodexModel([string]$Model, [string]$Effort) {
    $cache = Join-Path (Get-CodexHome) 'models_cache.json'
    if (-not (Test-Path -LiteralPath $cache)) {
        Write-Warning "models_cache.json not found; cannot verify model '$Model'."
        return
    }
    $models = ((Read-Utf8File $cache) | ConvertFrom-Json).models
    $m = $models | Where-Object { $_.slug -eq $Model } | Select-Object -First 1
    if (-not $m) { throw "Codex model '$Model' is not in models_cache.json. Available: $(($models | ForEach-Object slug) -join ', ')" }
    $efforts = @($m.supported_reasoning_levels | ForEach-Object effort)
    if ($Effort -and ($efforts -notcontains $Effort)) { throw "Model '$Model' does not support effort '$Effort' (supported: $($efforts -join ', '))." }
}

# Common `codex exec` flags. --ignore-user-config skips the user's desktop plugins and
# MCP servers (fewer tool definitions per turn); auth still comes from CODEX_HOME.
function Get-CodexBaseArgs([string]$Model, [string]$Effort) {
    Assert-CodexModel $Model $Effort
    # Unquoted values: codex falls back to a literal string when TOML parsing fails,
    # which avoids quote escaping through the codex.cmd shim.
    return @('--json', '--ignore-user-config', '-c', 'windows.sandbox=elevated',
             '-m', $Model, '-c', "model_reasoning_effort=$Effort", '-C', $script:RepoRoot)
}

function Get-TaskTier($Status) {
    $d = if ($Status.difficulty) { $Status.difficulty } else { 'standard' }
    return $script:Tiers[$d]
}

# Sum token usage over all turn.completed events in a Codex JSONL stream.
function Get-CodexUsage([string]$EventsFile) {
    $u = [ordered]@{ input_tokens = 0; cached_input_tokens = 0; output_tokens = 0 }
    if (Test-Path -LiteralPath $EventsFile) {
        foreach ($line in [System.IO.File]::ReadAllLines($EventsFile, $script:Utf8NoBom)) {
            if ($line -notmatch '"turn\.completed"') { continue }
            $e = $line | ConvertFrom-Json
            foreach ($k in @($u.Keys)) { if ($e.usage.$k) { $u[$k] += [int64]$e.usage.$k } }
        }
    }
    return [pscustomobject]$u
}

function Get-PythonCommand {
    foreach ($name in 'python', 'python3') {
        $py = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($py) { return $py.Source }
    }
    return 'py -3.10'
}

function Write-Utf8File([string]$Path, [string]$Text) {
    [System.IO.File]::WriteAllText($Path, $Text, $script:Utf8NoBom)
}

function Read-Utf8File([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return '' }
    return [System.IO.File]::ReadAllText($Path, $script:Utf8NoBom)
}

function Get-RoundDir([string]$TaskDir, [int]$Round) {
    $dir = Join-Path $TaskDir ("round-{0}" -f $Round)
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
    return $dir
}

# Remove anything that looks like a credential before it is stored in the log.
function Protect-Secrets([string]$Text) {
    if (-not $Text) { return $Text }
    $patterns = @(
        'sk-[A-Za-z0-9_\-]{16,}',
        'eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}',
        '(?i)bearer\s+[A-Za-z0-9_\-\.=]{16,}',
        'gh[pousr]_[A-Za-z0-9]{20,}'
    )
    foreach ($p in $patterns) { $Text = [regex]::Replace($Text, $p, '[REDACTED]') }
    # key=value / "key": "value" forms: keep the key, hide the value.
    $kv = '(?i)((?:api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token|client[_-]?secret|password)\\?["'']?\s*[:=]\s*\\?["'']?)[^\s"''\\,}]{6,}'
    $Text = [regex]::Replace($Text, $kv, '$1[REDACTED]')
    return $Text
}

function Protect-SecretsInFile([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        Write-Utf8File $Path (Protect-Secrets (Read-Utf8File $Path))
    }
}

# Snapshot the working tree (tracked + untracked, honoring .gitignore, excluding
# agent_log/ and .agent_work/) as a git tree object without touching the real index.
function New-TreeSnapshot {
    $tmpIndex = [System.IO.Path]::GetTempFileName()
    Remove-Item -LiteralPath $tmpIndex
    $old = $env:GIT_INDEX_FILE
    try {
        $env:GIT_INDEX_FILE = $tmpIndex
        & git -C $script:RepoRoot add -A -- . ':(exclude)agent_log' ':(exclude).agent_work' | Out-Null
        $tree = (& git -C $script:RepoRoot write-tree).Trim()
    } finally {
        $env:GIT_INDEX_FILE = $old
        Remove-Item -LiteralPath $tmpIndex -ErrorAction SilentlyContinue
    }
    return $tree
}

function Get-TreeDiff([string]$FromTree, [string]$ToTree) {
    $lines = & git -C $script:RepoRoot diff --no-color --stat --patch $FromTree $ToTree
    return ($lines -join "`n") + "`n"
}

# Run `codex exec` with a prompt file on stdin; capture stdout and stderr to files.
function Invoke-Codex([string[]]$CodexArgs, [string]$PromptFile, [string]$StdoutFile, [string]$StderrFile) {
    $quoted = $CodexArgs | ForEach-Object {
        if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
    }
    $argLine = 'exec ' + ($quoted -join ' ') + ' -'
    $codexCmd = Get-CodexExecutable
    $proc = Start-Process -FilePath $codexCmd -ArgumentList $argLine `
        -RedirectStandardInput $PromptFile -RedirectStandardOutput $StdoutFile `
        -RedirectStandardError $StderrFile -NoNewWindow -Wait -PassThru
    Protect-SecretsInFile $StdoutFile
    Protect-SecretsInFile $StderrFile
    return $proc.ExitCode
}

function Get-TaskStatus([string]$TaskDir) {
    $p = Join-Path $TaskDir 'status.json'
    return (Read-Utf8File $p) | ConvertFrom-Json
}

function Save-TaskStatus([string]$TaskDir, $Status) {
    Write-Utf8File (Join-Path $TaskDir 'status.json') ($Status | ConvertTo-Json -Depth 6)
}
