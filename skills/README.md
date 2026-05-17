# Skills

Local operator skills for this repository.

The canonical Griddly/2D Embodied Manipulation With Inventory skill lives in the portable Agent Skills
workspace path:

```text
.agents/skills/griddly-2d-embodied-inventory/SKILL.md
```

This `skills/` directory keeps a legacy symlink only:

```text
skills/griddly-2d-embodied-inventory -> ../.agents/skills/griddly-2d-embodied-inventory
```

Do not create copies of the skill in tool-specific folders. Use symlinks so
updates are made in one place.

## Discovery Symlinks

```text
.claude/skills/griddly-2d-embodied-inventory -> ../../.agents/skills/griddly-2d-embodied-inventory
.gemini/skills/griddly-2d-embodied-inventory -> ../../.agents/skills/griddly-2d-embodied-inventory
skills/griddly-2d-embodied-inventory -> ../.agents/skills/griddly-2d-embodied-inventory
```

Codex and Gemini discover `.agents/skills` directly. Claude Code discovers the
`.claude/skills` symlink.
