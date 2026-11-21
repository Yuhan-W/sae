---
name: committee
description: Plan -> Codex implements -> two-member committee review (Claude + an independent read-only Codex session); work is accepted only when both approve, otherwise it loops back with feedback (max 3 rounds). Working files stay local in .agent_work/; a short entry in agent_log/<author>/LOG.md feeds the report's Agent Log appendix. Use when the user asks to "use the committee", "have Codex implement", or wants a code change done through this plan/implement/review workflow.
---

# Committee workflow

Prerequisites (per user, on their own machine): Codex CLI installed and logged in with their
own ChatGPT plan or API key. See the Setup section of `docs/agent-workflow.md`. If
`New-CommitteeTask.ps1` reports that Codex is missing or not logged in, relay that to the user
instead of working around it.

Roles:
- **Claude (you)**: writes the plan, is one committee member, writes the Agent Log entry.
- **Codex implementer**: `codex exec -s workspace-write`, fresh session each round.
- **Codex reviewer**: `codex exec -s read-only --ephemeral --output-schema`, a fresh session
  that never sees the implementer's conversation.

Acceptance rule: both reviewers vote `approve` with zero `blocking` issues. Anything else
sends combined feedback back to the implementer. After round 3, stop and ask the user.

All scripts live in `.claude/skills/committee/scripts/` and run in Windows PowerShell 5.1:
`powershell -NoProfile -ExecutionPolicy Bypass -File <script> ...`.
All log files are English (AGENTS.md). Never write credentials into the log; the scripts
redact token-like strings, but do not paste secrets into plans or reviews.

## Steps

1. **Classify difficulty and create the task**
   Pick the cheapest tier that can do the job (the user's Codex quota is limited):

   | Difficulty | Use for | Implementer | Codex reviewer |
   | --- | --- | --- | --- |
   | `simple` | One or two files, clear spec, no research logic (scripts, docs, tests, small fixes) | `gpt-6-luna`, low | `gpt-6-luna`, low |
   | `standard` | Several files or moderate logic, existing patterns to follow | `gpt-6.2-sol`, medium | `gpt-6.2-sol`, low |
   | `complex` | New experiment or model code, numerics, subtle correctness, cross-module design | `gpt-6.2-astra`, high | `gpt-6.2-astra`, medium |

   The tier table lives in `Common.ps1` (`$script:Tiers`); model slugs are checked against
   `~/.codex/models_cache.json` so a wrong ID fails fast. Override per run with `-Model`/`-Effort`
   only with a reason. Split complex work into simple pieces when
   possible: cheap implementer plus a precise plan beats an expensive model guessing.

   `New-CommitteeTask.ps1 -Slug <kebab-name> -Title "<one line>" -Difficulty simple|standard|complex`
   prints the local working folder `.agent_work/<author>/<date>-<slug>/` (gitignored; author =
   `COMMITTEE_AUTHOR` or the git user.name as a slug) and records git HEAD, a baseline tree
   snapshot, the Codex CLI version and the Python command.

2. **Plan** (you). The plan is the entire prompt the implementer gets, so make it detailed and
   self-contained. Doing the thinking here is what lets a cheap model implement it, and it stops
   Codex from spending tokens exploring the repository. Write `<task>/plan.md` with:
   - `## Goal`: one paragraph, including why.
   - `## Context`: what exists already, with exact paths, the relevant function signatures or
     short excerpts, data formats, and conventions to follow. Anything Codex would otherwise
     have to search for.
   - `## Files`: each file to create or change, and what goes in it. Out-of-scope files.
   - `## Design`: the approach, function signatures, algorithm steps, edge cases (Windows paths
     and encodings, empty inputs, seeds), error handling. For simple tasks a few bullets.
   - `## Constraints`: dependencies allowed, Python version, style, things not to touch.
   - `## Acceptance criteria`: numbered, each objectively checkable.
   - `## Verification`: exact commands using the interpreter in `status.json` (`python` may be
     missing inside the Codex sandbox) and the expected output.
   - `## Notes`: seeds, configs, data provenance if relevant.
   Keep each task to one focused Codex session.

3. **Implement**
   `Invoke-CodexImplement.ps1 -TaskDir <task> -Round <N>` (run in the background; it can take
   several minutes). Outputs in `round-N/`: prompt, JSONL event stream, stderr, Codex summary,
   `diff_round.patch`, `diff_cumulative.patch` (relative to the task baseline).

4. **Codex review**
   `Invoke-CodexReview.ps1 -TaskDir <task> -Round <N> [-Focus "<key code or risks>"]` writes
   `round-N/review_codex.json`. The plan and diff are embedded in its prompt so it does not
   spend turns re-reading them. Use `-Focus` to point it at the code that matters most.

5. **Claude review** (you, independently; do not read `review_codex.json` before writing yours).
   Read `plan.md` and `diff_cumulative.patch`, open the changed files, and run every
   verification command yourself. Also try at least one input or environment the tests do not
   cover (the dry run's real bug was a Windows encoding crash both the tests and the Codex
   reviewer missed). Save the raw command output to `round-N/claude_verification.txt`.
   Write `round-N/review_claude.json` that conforms to `review_schema.json`
   (`reviewer: "claude"`, `verdict`, `summary`, `issues[]` with `severity` blocking/non_blocking,
   `verification[]` with `pass`/`fail`/`not_run` and quoted evidence). Use the same blocking
   standard as the Codex reviewer: failed acceptance criterion, incorrect behavior, or AGENTS.md
   violation.

6. **Verdict**
   `Get-CommitteeVerdict.ps1 -TaskDir <task> -Round <N>` writes `verdict.md` and updates
   `status.json`. Exit 0 = accepted; 1 = changes requested
   (`feedback.md` written, go to step 3 with N+1); 2 = rejected at max rounds (stop, report to
   the user with the verdict and feedback).
   If a reviewer is plainly wrong (for example misreads the plan), do not override the vote.
   Clarify the plan in `plan.md`, note the change under `## Plan revisions`, and run another round.

7. **Agent Log entry** (you). Append one short entry to `agent_log/<author>/LOG.md` (create the
   file with a `# Agent Log: <author>` heading if missing). It feeds the report appendix, which
   asks only for: tooling and division of work, where the agent failed, and what was diagnosed
   or verified by hand. Keep it to about 10-15 lines, plain facts, no transcripts, token counts
   or file listings:

   ```markdown
   ## <date>: <task title>

   - **Tooling and division of work:** who decided what (human), what Claude planned/reviewed,
     what Codex implemented (model), how many review rounds.
   - **Where the agent failed:** bugs it introduced, wrong approaches, confident claims that
     were false, and which reviewer or check caught each. Write "none observed" if so.
   - **Diagnosed or built by hand / verification:** what a human or Claude had to work out,
     and the checks that show the result works (key commands and numbers).
   ```

   The detailed files in `.agent_work/` stay on the local machine as evidence; cite them only
   if the user asks.

8. **Report** to the user: decision, rounds, the new LOG.md entry. Do not commit or push unless
   the user asks; when they do, commit the code change together with the LOG.md entry. Never
   edit another person's folder.

## Cost rules

- No retry loops beyond `max_rounds` (3). Do not rerun a Codex step just to get a different vote.
- Run Codex steps one at a time, in the background.
- `--ignore-user-config` drops the user's desktop plugins and MCP servers from Codex runs.
- Each run reports its token usage (also kept in `status.json`). If a simple task costs much
  more than its peers, tighten the plan rather than upgrading the model.

## Notes

- Codex reads `AGENTS.md` automatically; the implement prompt also forbids git commits and edits
  to `agent_log/`, `.agent_work/` and `.claude/`.
- The baseline snapshot uses a temporary git index, so the user's staging area is never touched.
  Pre-existing uncommitted changes are part of the baseline and do not appear in the diffs.
- If Codex exits non-zero or makes no changes, note it under "Where the agent failed"
  and decide whether to retry the round or revise the plan.
