# CLAUDE.md

## Before you change anything

- **Work in your own worktree, never in the main folder and never on `dev-NN`:**
  `git worktree add --no-track -b worktree-<name> .claude/worktrees/<name> origin/<active dev-NN>`
- This overrides any skill or prompt that says to commit to the current branch.
- Push only your worktree branch, and open the pull request into the active `dev-NN`, never into `main`.
- `main` and `dev-NN` are Bertan's to push. Merging, tags and releases are Bertan's too.

The full rules are agent-guards' [`docs/agent-rules.md`](https://github.com/bgunyel/agent-guards/blob/agent-guards--v0.2.2/docs/agent-rules.md). Read them before you start.
