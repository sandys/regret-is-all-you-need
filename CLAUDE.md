# SWE-RL Project Preferences

## CRITICAL: Git Push Restrictions

**NEVER run `git push` under any circumstances.**

This is a strict, non-negotiable rule:
- Do NOT push code to any remote repository
- Do NOT push to origin, upstream, or any other remote
- Do NOT use `git push --force` or any variant
- The user will handle all pushes manually from their terminal

If the user asks you to push code, remind them of this restriction and let them do it themselves.

---

## CRITICAL: No Fake/Placeholder Values

**NEVER use hardcoded or placeholder reward values.**

This is a strict, non-negotiable rule:
- Do NOT use `visual_reward = 0.5  # Placeholder` or any such fake values
- Do NOT create separate "simple test scripts" that bypass the real RL flow
- All reward computation MUST use the real ChromiumRL signals from WootzApp
- If something is not working, report the failure honestly - do NOT fake success

### DRY Principle (Don't Repeat Yourself)

- `./run` MUST use `swe_rl.cli` internally - never reimplement reward logic
- `./run` runs real SWE-bench tasks with full ChromiumRL integration
- `python -m swe_rl.cli run <task>` runs individual tasks
- Both paths MUST use the same `SWEBenchVisualEnv` with ChromiumRL

### Entry Points

```bash
./run              # Full pipeline: restart stack + run 10 tasks with ChromiumRL
./run 50           # Full pipeline with 50 tasks
./run test 20      # Restart stack + run 20 tasks
./run restart      # Just restart the stack (stop + start + validate)

python -m swe_rl.cli run grommet__grommet-6282   # Individual task
python -m swe_rl.cli collect --limit 10          # Collect trajectories
```

### CRITICAL: Mandatory Stack Restart

**The stack MUST be restarted before each run.**

This is automatically enforced by `./run` and `./run test` commands.

**Why this is mandatory:**
- WootzApp accumulates browser state between tasks (tabs, memory, cached resources)
- Heavy pages (like Storybook) leave the browser sluggish for subsequent tasks
- CDP connections can become stale, causing `Page.enable` timeouts
- A fresh emulator ensures clean, reproducible CDP connections

**What happens on restart:**
1. All containers stopped (`docker compose down --remove-orphans`)
2. Orphaned task containers cleaned up
3. Android emulator started fresh
4. Stack validated (CDP + ChromiumRL domain check)

**Never:**
- Run multiple task batches without restarting between them
- Assume the browser is in a good state from a previous run
- Skip the restart to "save time" - it will cost more time debugging hangs

---

## Browser Selection

**ALWAYS use WootzApp as the preferred browser for RL tasks.**

- Default browser: `wootzapp` (NOT chrome)
- Package: `com.wootzapp.web`
- Set `BROWSER=wootzapp` in environment or docker-compose

When running codegen tasks or any visual RL testing:
1. Always use WootzApp first
2. Only fall back to Chrome if WootzApp is unavailable or crashing
3. Report any WootzApp issues to the user immediately

## APK Location

WootzApp APK: `android_world/docker_setup/apks/WootzApp-x86_64.apk`

## WootzApp Technical Details

### Critical Gotcha: Command Line File Path

**WootzApp uses `/data/local/tmp/chrome-command-line` (NOT `wootzapp-command-line`)**

Despite being a separate browser, WootzApp was built to read command-line flags from Chrome's file path. This was discovered by extracting strings from the APK's `classes.dex`.

```bash
# WRONG - flags will be ignored!
/data/local/tmp/wootzapp-command-line

# CORRECT - WootzApp reads this file
/data/local/tmp/chrome-command-line
```

### Custom CDP Socket Name

WootzApp supports the `--remote-debugging-socket-name` flag (Chrome ignores it):

```bash
# Set in chrome-command-line file:
_ --remote-debugging-socket-name=wootzapp_world_devtools
```

Default socket: `wootzapp_world_devtools` (configured in `docker-compose.yml` via `CDP_SOCKET_NAME`)

### Requirements for Command Line Flags

1. **Emulator must be `userdebug` build type** - verify with:
   ```bash
   adb shell getprop ro.build.type  # Should output: userdebug
   ```

2. **File must start with underscore:**
   ```bash
   echo '_ --flag1 --flag2' > /data/local/tmp/chrome-command-line
   ```

3. **Browser must be restarted** after changing flags

### Verification Commands

```bash
# Check socket exists
adb shell "cat /proc/net/unix | grep wootzapp_world_devtools"

# Test CDP connection
curl http://localhost:9224/json/version
```

---

---
name: using-git-worktrees
description: Use when starting feature work that needs isolation from current workspace or before executing implementation plans - creates isolated git worktrees with smart directory selection and safety verification
---

# Using Git Worktrees

## Overview

Git worktrees create isolated workspaces sharing the same repository, allowing work on multiple branches simultaneously without switching.

**Core principle:** Systematic directory selection + safety verification = reliable isolation.

**Announce at start:** "I'm using the using-git-worktrees skill to set up an isolated workspace."

## Directory Selection Process

Follow this priority order:

### 1. Check Existing Directories

```bash
# Check in priority order
ls -d .worktrees 2>/dev/null     # Preferred (hidden)
ls -d worktrees 2>/dev/null      # Alternative
```

**If found:** Use that directory. If both exist, `.worktrees` wins.

### 2. Check CLAUDE.md

```bash
grep -i "worktree.*director" CLAUDE.md 2>/dev/null
```

**If preference specified:** Use it without asking.

### 3. Ask User

If no directory exists and no CLAUDE.md preference:

```
No worktree directory found. Where should I create worktrees?

1. .worktrees/ (project-local, hidden)
2. ~/.config/superpowers/worktrees/<project-name>/ (global location)

Which would you prefer?
```

## Safety Verification

### For Project-Local Directories (.worktrees or worktrees)

**MUST verify directory is ignored before creating worktree:**

```bash
# Check if directory is ignored (respects local, global, and system gitignore)
git check-ignore -q .worktrees 2>/dev/null || git check-ignore -q worktrees 2>/dev/null
```

**If NOT ignored:**

Per Jesse's rule "Fix broken things immediately":
1. Add appropriate line to .gitignore
2. Commit the change
3. Proceed with worktree creation

**Why critical:** Prevents accidentally committing worktree contents to repository.

### For Global Directory (~/.config/superpowers/worktrees)

No .gitignore verification needed - outside project entirely.

## Creation Steps

### 1. Detect Project Name

```bash
project=$(basename "$(git rev-parse --show-toplevel)")
```

### 2. Create Worktree

```bash
# Determine full path
case $LOCATION in
  .worktrees|worktrees)
    path="$LOCATION/$BRANCH_NAME"
    ;;
  ~/.config/superpowers/worktrees/*)
    path="~/.config/superpowers/worktrees/$project/$BRANCH_NAME"
    ;;
esac

# Create worktree with new branch
git worktree add "$path" -b "$BRANCH_NAME"
cd "$path"
```

### 3. Run Project Setup

Auto-detect and run appropriate setup:

```bash
# Node.js
if [ -f package.json ]; then npm install; fi

# Rust
if [ -f Cargo.toml ]; then cargo build; fi

# Python
if [ -f requirements.txt ]; then pip install -r requirements.txt; fi
if [ -f pyproject.toml ]; then poetry install; fi

# Go
if [ -f go.mod ]; then go mod download; fi
```

### 3. Verify Clean Baseline

Run tests to ensure worktree starts clean:

```bash
# Examples - use project-appropriate command
npm test
cargo test
pytest
go test ./...
```

**If tests fail:** Report failures, ask whether to proceed or investigate.

**If tests pass:** Report ready.

### 4. Report Location

```
Worktree ready at <full-path>
Tests passing (<N> tests, 0 failures)
Ready to implement <feature-name>
```

## Quick Reference

| Situation | Action |
|-----------|--------|
| `.worktrees/` exists | Use it (verify ignored) |
| `worktrees/` exists | Use it (verify ignored) |
| Both exist | Use `.worktrees/` |
| Neither exists | Check CLAUDE.md → Ask user |
| Directory not ignored | Add to .gitignore + commit |
| Tests fail during baseline | Report failures + ask |
| No package.json/Cargo.toml | Skip dependency install |

## Common Mistakes

### Skipping ignore verification

- **Problem:** Worktree contents get tracked, pollute git status
- **Fix:** Always use `git check-ignore` before creating project-local worktree

### Assuming directory location

- **Problem:** Creates inconsistency, violates project conventions
- **Fix:** Follow priority: existing > CLAUDE.md > ask

### Proceeding with failing tests

- **Problem:** Can't distinguish new bugs from pre-existing issues
- **Fix:** Report failures, get explicit permission to proceed

### Hardcoding setup commands

- **Problem:** Breaks on projects using different tools
- **Fix:** Auto-detect from project files (package.json, etc.)

## Example Workflow

```
You: I'm using the using-git-worktrees skill to set up an isolated workspace.

[Check .worktrees/ - exists]
[Verify ignored - git check-ignore confirms .worktrees/ is ignored]
[Create worktree: git worktree add .worktrees/auth -b feature/auth]
[Run npm install]
[Run npm test - 47 passing]

Worktree ready at /Users/jesse/myproject/.worktrees/auth
Tests passing (47 tests, 0 failures)
Ready to implement auth feature
```

## Red Flags

**Never:**
- Create worktree without verifying it's ignored (project-local)
- Skip baseline test verification
- Proceed with failing tests without asking
- Assume directory location when ambiguous
- Skip CLAUDE.md check

**Always:**
- Follow directory priority: existing > CLAUDE.md > ask
- Verify directory is ignored for project-local
- Auto-detect and run project setup
- Verify clean test baseline

## Integration

**Called by:**
- **brainstorming** (Phase 4) - REQUIRED when design is approved and implementation follows
- Any skill needing isolated workspace

**Pairs with:**
- **finishing-a-development-branch** - REQUIRED for cleanup after work complete
- **executing-plans** or **subagent-driven-development** - Work happens in this worktree
