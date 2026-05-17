# CookMePasta Level Generation

## Goal

Generate new CookMePasta boards that are valid, solvable, and useful for
curriculum scoring.

The pipeline supports two sources:

1. `openai`: model-generated board candidates.
2. `human`: a board string supplied by an operator.

Both sources create normal task folders and use the same browser validation and
scoring path.

## Board Alphabet

The current CookMePasta board characters are read from `griddly.yaml`.

Common characters:

| Char | Meaning |
|------|---------|
| `A` | chef avatar |
| `.` | empty floor |
| `w` | wall |
| `p` | raw pasta |
| `b` | boiling water |
| `o` | tomato |
| `t` | tuna |
| `c` | cooked pasta |
| `s` | pasta sauce |
| `m` | complete meal |
| `k` | key |
| `l` | lock |
| `x` | wrong combination |

New generation code should not hardcode this list. It should derive allowed
characters from the YAML object map.

## Required Board Shape

Current generator prompt and validation expect:

```text
7 rows
14 columns
outer border of walls
exactly one A
at least one p, b, o, and t
if l exists, k must also exist
```

Example:

```text
wwwwwwwwwwwwww
wA.pb.ot.....w
w............w
w............w
w............w
w............w
wwwwwwwwwwwwww
```

## CookMePasta Mechanics

CookMePasta is a push-and-combine grid game.

The chef moves with `up`, `down`, `left`, and `right`.

Useful combinations:

```text
p + b -> c
b + p -> c
o + t -> s
t + o -> s
c + s -> m
s + c -> m
```

Important rule:

```text
Ingredients do not combine just by touching.
The chef must push one ingredient directly into the other along a row or column.
```

Bad level pattern:

```text
wA..p....b...w
w..w.wwwww.oww
wp...k...l..tw
w..wwwwwwww..w
w...o....t.b.w
```

This can pass structural validation, but still be unsolvable because `c` and
`s` cannot later be brought into a straight push line.

## OpenAI Generation Command

```bash
set -a
. ./.env
set +a

python3 -m w8_rl.griddly.cookmepasta_cli openai \
  --count 3 \
  --model "${OPENAI_MODEL:-gpt-4.1-mini}"
```

Output:

```text
tasks/cookmepasta_openai_<timestamp>_<sequence>_<slug>/
generated_tasks/cookmepasta/latest_generation.json
```

## Human Generation Command

```bash
python3 -m w8_rl.griddly.cookmepasta_cli human \
  --name easy_push_line \
  --description "Short solvable CookMePasta board" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

Human boards can use newline escapes, actual newlines, semicolons, slashes, or
comma-separated rows. The CLI normalizes them before validation.

## Prompt Guidance For OpenAI

A good generation prompt should require:

1. Return JSON only.
2. Use `levels` as the top-level array.
3. Each level has `name`, `description`, and `rows`.
4. Every row is exactly 14 characters.
5. There are exactly 7 rows.
6. The outer border is all `w`.
7. Include one `A`, at least one `p`, `b`, `o`, and `t`.
8. Prefer layouts where each required pair can be pushed together.
9. Leave enough floor around ingredients to stand behind them.
10. Avoid isolated chambers unless the key/lock route is obviously solvable.
11. Avoid placing all useful objects against walls.
12. Avoid making `c` and `s` in disconnected zones.

## Generation Quality Rules

Good candidates:

- Have clear floor corridors.
- Put at least one `p/b` pair in a region where either object can be pushed into
  the other.
- Put at least one `o/t` pair in a region where either object can be pushed into
  the other.
- Preserve enough space to move the resulting `c` and `s` into a final push line.
- Use walls and locks sparingly.

Poor candidates:

- Split the map into chambers where intermediate products cannot meet.
- Place an ingredient in a dead corner with no push direction.
- Place two useful ingredients side by side but with no outside standing square.
- Put locks between all useful regions without a reachable key path.
- Create maze complexity before the base mechanics are reliable.

## Acceptance Standard

Structural validation is not enough.

A candidate is accepted for scoring only if:

```text
ChromiumRL.validateGridLevel(valid=true)
ChromiumRL.solveGridOracle(valid=true)
```

If `solveGridOracle` fails, discard the task. It might be truly unsolvable or
outside the current browser planner's supported search shape. Either way it is
not useful for scoring.
