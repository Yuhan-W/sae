# Agent logs

Each person's log records only cases where they disagreed with an AI tool: the AI proposed a
plan, method, interpretation or claim, and the person proposed something different. Routine
progress and per-task summaries are not logged.

## Layout

Each person keeps one file in their own folder:

```
agent_log/
  README.md          this file
  <author>/LOG.md    one short entry per disagreement (lowercase ASCII folder name)
```

Only edit your own folder. Any tool is fine; keep entries short and factual.

## Entry format

```markdown
## <date>: <topic>

- **AI proposal:** ...
- **User's view:** ...
- **Outcome:** ...
```

## Committee workflow (optional)

The Claude Code skill in `.claude/skills/committee/` appends an entry to
`agent_log/<author>/LOG.md` only when the user disagreed with the AI during a task. Its
detailed working files (prompts, transcripts, diffs, reviews) stay local in the gitignored
`.agent_work/` folder. The author is the `COMMITTEE_AUTHOR` environment variable or, by
default, the git `user.name` as a lowercase slug. See
[docs/agent-workflow.md](../docs/agent-workflow.md).
