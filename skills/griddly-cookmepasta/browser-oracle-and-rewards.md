# Browser Oracle And Rewards

## Principle

The browser is the source of truth for generated CookMePasta scoring.

Python calls CDP and coordinates files, but browser CDP performs:

- generated grid validation
- oracle planning
- grid reward computation
- oracle-normalized policy ratio
- learnability computation

## CDP Commands

### `ChromiumRL.validateGridLevel`

Checks the board shape and character set inside ChromiumRL.

Inputs:

```json
{
  "levelGrid": ["wwww...", "wA..."],
  "rulesJson": "{...}",
  "avatarChar": "A"
}
```

Returns:

```json
{
  "valid": true,
  "issues": [],
  "width": 14,
  "height": 7,
  "avatarCount": 1,
  "unknownCellCount": 0
}
```

This is structural validation, not a solvability proof.

### `ChromiumRL.solveGridOracle`

Generates oracle actions inside the browser.

Inputs include:

```json
{
  "levelGrid": ["..."],
  "rulesJson": "{...}",
  "avatarChar": "A",
  "winChars": "m",
  "traversableChars": ".k",
  "blockingChars": "wl",
  "maxSteps": 100
}
```

Success:

```json
{
  "valid": true,
  "actions": ["d", "d", "s"],
  "oracleReward": 25,
  "finalGrid": ["...m..."],
  "expandedStates": 163,
  "info": {
    "source": "browser_cdp_oracle",
    "planner": "browser_dependency_bfs"
  }
}
```

Failure:

```json
{
  "valid": false,
  "actions": [],
  "oracleReward": 0,
  "info": {
    "reason": "oracle_planner_failed"
  }
}
```

### `ChromiumRL.computeGridReward`

Compares previous and current grid states and returns the reward implied by the
CookMePasta YAML-derived rules.

This is used during oracle replay through the real WootzApp game path.

### `ChromiumRL.computeLevelMetrics`

Computes curriculum metrics inside the browser.

Inputs:

```json
{
  "oracleReward": 25.0,
  "policyReward": 12.5
}
```

Returns:

```json
{
  "valid": true,
  "policyRatio": 0.5,
  "learnability": 1.0,
  "info": {
    "oracle_reward": 25.0,
    "policy_reward": 12.5,
    "policy_ratio": 0.5,
    "learnability": 1.0
  }
}
```

Formula:

```text
p = clip(policyReward / oracleReward, 0, 1)
learnability = 4 * p * (1 - p)
```

## Oracle Algorithm

The current browser oracle is a dependency planner plus BFS:

1. Parse positive YAML-derived transitions.
2. Build producer dependencies:
   ```text
   p + b -> c
   o + t -> s
   c + s -> m
   ```
3. Recursively build required products for the win character `m`.
4. For each target product, run BFS over grid states to find a push sequence
   that creates that product.
5. Replay the full planned action sequence through browser grid simulation.
6. Score the replay using browser reward logic.

The planner name in output is:

```text
browser_dependency_bfs
```

## What The Oracle Can Reject

The oracle rejects if:

- The grid is empty or missing `A`.
- No positive transitions can be extracted from YAML-derived rules.
- A required product cannot be built.
- A product can be built, but the final action sequence cannot be replayed.
- The resulting grid never reaches a win character.

Common failure reasons:

| Reason | Meaning |
|--------|---------|
| `level_grid_empty_or_avatar_missing` | Bad board input |
| `no_positive_oracle_transitions` | Reward rules not extracted correctly |
| `oracle_planner_failed` | No supported solution path found |
| `oracle_replay_failed` | Planned actions did not reproduce a win in replay |

## Policy Reward

Gemini policy reward comes from the existing eval flow:

```text
scripts/run_all_tasks.sh --task <task_id> --model gemini-2.5-pro
```

The scoring CLI parses the grid reward values from eval output, especially:

```text
(Grid: <value>
```

It sums grid rewards rather than using the exploration or step shaping terms.

## Oracle Reward

The oracle reward used for final metrics is not only the planner's internal
estimate. The scoring flow replays oracle actions in the real WootzApp game path
and sums browser grid rewards:

```text
replay_oracle_actions_with_browser()
  -> push griddly.yaml to Android
  -> navigate to wootzapp://wootz-griddly
  -> input oracle actions through adb
  -> capture previous/current grid with CDP
  -> compute reward with ChromiumRL.computeGridReward
```

This catches planner/reward drift.

## Learnability Meaning

```text
learnability = 4 * p * (1 - p)
p = policyReward / oracleReward
```

Interpretation:

| `p` | Meaning | Learnability |
|-----|---------|--------------|
| `0.0` | policy cannot solve | `0.0` |
| `0.5` | policy halfway succeeds | `1.0` |
| `1.0` | policy matches oracle | `0.0` |

High learnability means the level is useful for training. Very easy and
impossible levels both have low learnability.
