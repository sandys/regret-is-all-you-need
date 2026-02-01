# Adding Support for New Griddly Games

## Quick Start

The action parser automatically handles most games. For new games:

### 1. Add the YAML file
```bash
cp your_game.yaml griddly_games/YourCategory/
```

### 2. Test automatic detection
```python
from w8_rl.env.griddly_action_parser import GriddlyActionParser

parser = GriddlyActionParser("griddly_games/YourCategory/your_game.yaml")
print(f"Detected scheme: {parser.action_scheme}")
print(parser.get_control_description())
```

### 3. If detection fails, add custom logic

Edit `griddly_action_parser.py`:

```python
def _analyze_actions(self):
    """Analyze Actions section to determine control scheme."""
    actions = self.config.get('Actions', [])
    
    for action in actions:
        action_name = action.get('Name', '')
        
        # Add your custom detection here
        if self._is_your_custom_scheme(action_name, action):
            self.action_scheme = "your_scheme"
            self.action_map = self._build_your_custom_map(action)
            return
        
        # ... existing detection logic
```

## Common Game Patterns

### Pattern 1: Simple WASD (like Sokoban)
```yaml
Actions:
  - Name: move
    Behaviours:
      - Src:
          Object: avatar
          Commands: [mov: _dest]
```
**Auto-detected as**: `CARDINAL`

### Pattern 2: Rotation + Forward (like Zelda)
```yaml
Actions:
  - Name: move
    InputMapping:
      Inputs:
        1: {Description: "Rotate left", OrientationVector: [-1, 0]}
        2: {Description: "Move forwards", VectorToDest: [0, -1]}
        3: {Description: "Rotate right", OrientationVector: [1, 0]}
```
**Auto-detected as**: `ORIENTED`

### Pattern 3: Custom Actions
```yaml
Actions:
  - Name: shoot
    InputMapping:
      Inputs:
        1: {Description: "Fire weapon"}
  - Name: move
    # ... standard movement
```

Add to parser:
```python
def _is_combat_game(self, actions):
    return any(a.get('Name') in ['shoot', 'attack', 'fire'] for a in actions)
```

## Troubleshooting

### Action not recognized
**Problem**: LLM outputs `<action>jump</action>`, game doesn't respond

**Solution**: Add to action map
```python
self.action_map['jump'] = 'space'
```

### Wrong scheme detected
**Problem**: Parser thinks grid game is oriented

**Solution**: Add explicit detection
```python
# In _analyze_actions, before oriented check
if game_name in ['YourGame', 'AnotherGame']:
    self.action_scheme = GriddlyActionScheme.CARDINAL
    return
```

### Multiple control schemes
**Problem**: Game has both movement and actions

**Solution**: Return composite mapping
```python
self.action_map = {
    # Movement
    'w': 'up', 'a': 'left', 's': 'down', 'd': 'right',
    # Actions  
    'space': 'jump', 'e': 'use', 'q': 'inventory'
}
```

## Testing Checklist

- [ ] Parser detects correct scheme
- [ ] All game inputs mapped
- [ ] LLM receives accurate prompt
- [ ] Actions execute correctly in game
- [ ] Test with numeric inputs (1-4)
- [ ] Test with letter inputs (WASD)
- [ ] Test with word inputs (up, left, forward)
- [ ] Add test case to test_action_parser.py

## Example: Adding RTS Game

```python
# 1. Detect RTS pattern
def _is_rts_game(self, actions):
    rts_keywords = ['gather', 'build', 'attack', 'select']
    return any(
        kw in str(action.get('InputMapping', {})).lower()
        for kw in rts_keywords
        for action in actions
    )

# 2. Build RTS action map
def _build_rts_map(self, actions):
    return {
        # Movement
        'w': 'up', 'a': 'left', 's': 'down', 'd': 'right',
        # RTS actions
        'g': 'gather', 'b': 'build', 'space': 'select',
        'q': 'unit_1', 'e': 'unit_2'
    }

# 3. Add to detection chain
if self._is_rts_game(actions):
    self.action_scheme = GriddlyActionScheme.CUSTOM
    self.action_map = self._build_rts_map(actions)
    return
```
