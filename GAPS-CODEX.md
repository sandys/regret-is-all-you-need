# Gap Analysis (Codex)

## Scope
- Reviewed core Python packages (`swe_rl/`, `android_world/`), scripts, Docker and task build files, and top-level configuration/docs for security, compliance with `CLAUDE.md`, and evaluation correctness.
- Focused on areas that could mask failures, bypass Gemini-only requirements, or expose infrastructure.

## Findings (Ordered by Severity)

### Critical
- **Committed live credentials**: `secrets/gcp-service-account.json` appears to contain a real service-account private key. This should never be in-repo; rotate the key and remove the file from version control. (`secrets/gcp-service-account.json:1`)
- **Non-Gemini LLM pathways still present**: OpenAI and local vLLM backends remain reachable despite the Gemini-only rule, creating an easy policy bypass. Examples include OpenAI request paths and GPT wrappers in Android agents plus a selectable `local_vlm` backend in rollout. (`android_world/android_world/agents/seeact_utils.py:297`, `android_world/android_world/agents/infer.py:114`, `android_world/android_world/agents/infer.py:388`, `swe_rl/rollout/config.py:61`, `swe_rl/rollout/policy_backend.py:337`, `swe_rl/openhands/cli.py:266`)

### High
- **NodeManager runs unauthenticated on all interfaces**: The API is exposed without auth, bound to `0.0.0.0`, and can pull/run arbitrary images via Docker socket access. This is a direct remote-control risk. (`swe_rl/nodemanager/api.py:1`, `swe_rl/nodemanager/config.py:16`)
- **No hard cap enforcement on worker count**: `max_workers` is defined but not enforced, so a single request can request unbounded worker creation and exhaust host resources. (`swe_rl/nodemanager/manager.py:138`)
- **Patch extraction undermined by removing `.git`**: `_setup_workspace()` deletes the `.git` directory, but `_extract_patch_from_host()` relies on git to generate diffs. This likely returns empty patches or errors, masking agent changes. (`swe_rl/openhands/agent.py:232`, `swe_rl/openhands/agent.py:242`)
- **Placeholder rewards on `--skip-visual`**: Visual/semantic/ChromiumRL rewards are hardcoded to defaults when visual collection is skipped, violating the "no placeholder rewards" rule and skewing metrics. (`swe_rl/openhands/reward_collector.py:531`)
- **Silent fallback to mock datasets**: Evaluation paths return mock instances when datasets are unavailable, which can be misread as real results. This should fail fast. (`swe_rl/openhands/cli.py:141`, `scripts/eval_skyrl.py:282`)

### Medium
- **Patch application errors are ignored**: `git apply` in task containers does not check exit codes, so failed patch application can still proceed as "success," corrupting reward/test validity. (`swe_rl/openhands/reward_collector.py:825`, `swe_rl/openhands/reward_collector.py:846`)
- **Shell command injection surface**: `serve_cmd` is executed via `sh -c` without validation, and `adb_shell()` constructs commands via shell interpolation. If task metadata or inputs are untrusted, this allows arbitrary commands in containers. (`swe_rl/openhands/reward_collector.py:857`, `swe_rl/rollout/env_reset.py:33`)
- **Supply-chain risk in task Dockerfiles**: Several task Dockerfiles execute remote shell scripts (`curl | sh`) and pull repos without pinning commits or checksums. Example: `tasks/django__django-10914/Dockerfile:18`.

### Low
- **Host-run examples conflict with Docker-only rule**: CLI docstrings show `python -m swe_rl...` host usage, which contradicts `CLAUDE.md`'s "Docker-only" policy and can lead to untrusted runs. (`swe_rl/openhands/cli.py:1`)
- **Unimplemented signals**: ChromiumRL DOM depth is still TODO, so parts of the reward model are incomplete. (`swe_rl/rewards/chromiumrl.py:898`)

## Testing Gaps
- No tests ensure credentials are absent from the repo or block non-Gemini backends.
- No tests cover patch extraction with workspace cloning (the `.git` removal regression).
- No tests fail on mock dataset fallbacks or placeholder rewards.
- NodeManager has no tests for auth/ACL or `max_workers` enforcement.

## Suggested Remediations (Short List)
- Remove `secrets/gcp-service-account.json` from the repo, rotate the key, and add a guard to fail if credentials are present in-tree.
- Hard-disable non-Gemini backends and delete or gate OpenAI/vLLM code paths; ensure CLI/docs only reference Gemini models.
- Add authentication/ACL to NodeManager and enforce `max_workers` limits at request time.
- Stop deleting `.git` in workspaces or switch to a non-git diff extractor; add regression tests.
- Replace mock-dataset fallbacks with explicit errors unless an explicit `--allow-mock` flag is set.
