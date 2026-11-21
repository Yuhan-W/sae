# Agent logs

Records of AI tool use for the report's Agent Log appendix: prompts, agent outputs,
failed attempts, reviews and verification evidence.

## Layout

Each person keeps logs in their own folder, so contributions stay separate:

```
agent_log/
  README.md          this file
  <author>/          one folder per team member (lowercase ASCII name)
    INDEX.md         that person's task summary
    <date>-<slug>/   one folder per task
```

Only edit your own folder. Any tool or format is fine inside it; if your logs follow a
different structure, add a short note at the top of your `INDEX.md`.

## Committee workflow (optional)

The Claude Code skill in `.claude/skills/committee/` writes to `agent_log/<author>/`
automatically. The author is the `COMMITTEE_AUTHOR` environment variable or, by default,
the git `user.name` as a lowercase slug. It also generates that folder's `INDEX.md`.
See [docs/agent-workflow.md](../docs/agent-workflow.md).
