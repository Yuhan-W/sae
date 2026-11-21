# Agent logs

Short records for the report's Agent Log appendix (Agent Track). The appendix asks for:

1. What tooling was used, and how work was divided between people and tools.
2. Where it failed: bugs it introduced, approaches it got wrong, confident claims that were false.
3. What had to be diagnosed or built by hand, and how the final system was verified.

## Layout

Each person keeps one file in their own folder:

```
agent_log/
  README.md          this file
  <author>/LOG.md    one short entry per task (lowercase ASCII folder name)
```

Only edit your own folder. Any tool is fine; keep entries short and factual.

## Entry format

```markdown
## <date>: <task title>

- **Tooling and division of work:** ...
- **Where the agent failed:** ... (or "none observed")
- **Diagnosed or built by hand / verification:** ...
```

## Committee workflow (optional)

The Claude Code skill in `.claude/skills/committee/` appends entries to
`agent_log/<author>/LOG.md`. Its detailed working files (prompts, transcripts, diffs,
reviews) stay local in the gitignored `.agent_work/` folder. The author is the
`COMMITTEE_AUTHOR` environment variable or, by default, the git `user.name` as a lowercase
slug. See [docs/agent-workflow.md](../docs/agent-workflow.md).
