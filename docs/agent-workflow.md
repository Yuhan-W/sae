# Agent workflow: plan, implement, committee review

This project uses two AI coding agents with separated roles, and a two-member review
committee that must agree before work is accepted. The resulting logs feed the
Agent Log appendix of the final report.

## Roles

| Step | Who | How |
| --- | --- | --- |
| Plan | Claude (Claude Code) | Writes `plan.md`: goal, scope, numbered acceptance criteria, verification commands |
| Implement | Codex CLI | `codex exec -s workspace-write`, a fresh session per round |
| Review A | Codex CLI | `codex exec -s read-only --ephemeral --output-schema`, a separate session that never saw the implementation conversation |
| Review B | Claude | Reads the diff, reruns the verification commands, writes a review in the same JSON schema |
| Verdict | Script | Accepted only if both reviewers approve with no blocking issues |

## Model selection

Codex models are chosen by task difficulty to conserve the Codex usage quota:

| Difficulty | Implementer | Codex reviewer |
| --- | --- | --- |
| simple | `gpt-6-luna`, low effort | `gpt-6-luna`, low effort |
| standard | `gpt-6.2-sol`, medium effort | `gpt-6.2-sol`, low effort |
| complex | `gpt-6.2-astra`, high effort | `gpt-6.2-astra`, medium effort |

Model IDs are validated against the Codex CLI's model cache before each run. Claude does the
detailed design in `plan.md` (context, files, design, constraints, acceptance criteria and
verification), so that a low-cost implementer can follow it without exploring the repository.

If either reviewer requests changes, both reviews are merged into `feedback.md` and the
implementer runs again. After three rejected rounds the task is escalated to a human.

## Log layout

```
agent_log/
  README.md                     layout and conventions (shared)
  <author>/                     one folder per person
    INDEX.md                    generated summary of that person's tasks
    <date>-<slug>/
      status.json                 git HEAD, baseline tree, Codex version, votes per round
      plan.md                     acceptance contract
      task.md                     human-readable record for the appendix
      round-<N>/
        impl_prompt.md            exact prompt sent to the implementer
        codex_impl_events.jsonl   full Codex event stream (commands, outputs)
        codex_impl_summary.md     implementer's final message
        diff_round.patch          change made in this round
        diff_cumulative.patch     change relative to the task baseline
        review_codex.json         independent Codex review
        claude_verification.txt   raw output of Claude's verification commands
        review_claude.json        Claude review
        verdict.md                combined decision
        feedback.md               only when changes were requested
```

Token-like strings are redacted before files are written. Files ending in `.log` are
gitignored in this repository, so the workflow uses `.txt` and `.jsonl`.

Logs are separated by person: `agent_log/<author>/`, where the author is the
`COMMITTEE_AUTHOR` environment variable or, by default, the git `user.name` as a lowercase
slug. The workflow is optional; teammates who use other tools can keep their own logs in
their own folder.

## Setup

The workflow is optional. Each person who uses it runs Codex on their own machine with
their own account; nothing in this repository contains credentials or a shared subscription.

Requirements:

- [Claude Code](https://claude.com/claude-code), opened in the repository root, so it can load
  the skill in `.claude/skills/committee/`.
- Node.js 18 or newer, then the Codex CLI: `npm install -g @openai/codex`.
- A Codex login: `codex login` signs in with a ChatGPT plan (usage counts against that plan's
  Codex limits), or `codex login --with-api-key` reads an OpenAI API key from stdin (usage is
  billed to that key). Check with `codex login status`. Credentials stay in `~/.codex/`.
- Windows PowerShell 5.1 (built into Windows) and Git. The scripts were developed and tested on
  Windows only; on macOS or Linux they need PowerShell 7 (`pwsh`) and are untested.
- Python 3.10 for the project's own code. The scripts record the interpreter they find
  (`python`, `python3`, otherwise `py -3.10`) in each task's `status.json`.

If the Codex CLI is missing or not logged in, `New-CommitteeTask.ps1` stops with a message
pointing to this section before anything is created.

Model availability depends on the account. The tier table in
`.claude/skills/committee/scripts/Common.ps1` (`$script:Tiers`) names the default models, and
every run checks the chosen model against `~/.codex/models_cache.json`, which Codex refreshes
after login. If a model is not offered to your account, the error lists the available IDs;
either edit `$script:Tiers` locally or pass `-Model <id> -Effort <level>` to
`Invoke-CodexImplement.ps1` and `Invoke-CodexReview.ps1`. Codex runs use
`--ignore-user-config`, so personal Codex settings (default model, plugins, MCP servers) do not
change the workflow's behavior; on Windows the scripts request the `elevated` sandbox.

Logs go to `agent_log/<author>/`. Set `COMMITTEE_AUTHOR` to choose the folder name if your
git `user.name` is not what you want to use.

## Usage

The workflow is packaged as the Claude Code skill `.claude/skills/committee/`. Ask Claude to
"do X through the committee". The scripts can also be run by hand from PowerShell; see
`.claude/skills/committee/SKILL.md` for the step order and arguments.

## Limitations

- Both reviewers are AI models; agreement is evidence of quality, not proof of correctness.
  Human review is still required for scientific claims.
- The Codex reviewer runs in a read-only sandbox, so verification commands that write files
  are reported as `not_run` by that reviewer and are covered by Claude's review.
- The Codex JSON event stream does not report which model served a run. `status.json` records
  the model and effort requested with `-m`; the token usage per run comes from the event stream.
- The Codex sandbox may see a different PATH than the user's shell (in the dry run, `python`
  was not found inside the sandbox and Codex used `py -3.10`). Claude's review reruns the
  plan's commands exactly as written.
