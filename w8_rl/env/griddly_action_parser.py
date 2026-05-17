"""
Intelligent YAML-based action parser for Griddly games.

Analyzes game YAML to determine the correct control scheme:
- Cardinal movement (WASD) for grid-based games (Sokoban, Bait, 2D Embodied Manipulation With Inventory)
- Forward/Rotate (W=forward, A=rotate left, D=rotate right) for oriented games (Zelda)
"""

import yaml
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class GriddlyActionScheme:
    """Detected action scheme for a Griddly game."""
    
    # Cardinal movement: 4-directional grid movement
    CARDINAL = "cardinal"
    
    # Oriented movement: forward/backward with rotation
    ORIENTED = "oriented"
    
    # Custom: game-specific actions
    CUSTOM = "custom"


class GriddlyActionParser:
    """Parses Griddly YAML files to determine optimal key mapping."""
    
    def __init__(self, yaml_path: Optional[str] = None):
        """
        Initialize parser.
        
        Args:
            yaml_path: Path to griddly.yaml file
        """
        self.yaml_path = yaml_path
        self.config = None
        self.action_scheme = None
        self.action_map = {}
        
        if yaml_path:
            self.load_yaml(yaml_path)
    
    def load_yaml(self, yaml_path: str) -> bool:
        """
        Load and parse YAML file.
        
        Args:
            yaml_path: Path to griddly.yaml
            
        Returns:
            True if loaded successfully
        """
        try:
            with open(yaml_path, 'r') as f:
                self.config = yaml.safe_load(f)
            
            self._analyze_actions()
            return True
        except Exception as e:
            logger.error(f"Failed to load YAML from {yaml_path}: {e}")
            return False
    
    def _analyze_actions(self):
        """Analyze Actions section to determine control scheme."""
        if not self.config:
            return
        
        actions = self.config.get('Actions', [])
        
        for action in actions:
            action_name = action.get('Name', '')
            input_mapping = action.get('InputMapping', {})
            
            # Skip internal actions (NPC movement, etc.)
            if input_mapping.get('Internal'):
                continue
            
            inputs = input_mapping.get('Inputs', {})
            
            # Check for oriented movement (rotation + forward)
            if self._is_oriented_movement(action_name, inputs):
                self.action_scheme = GriddlyActionScheme.ORIENTED
                self.action_map = self._build_oriented_map(inputs)
                logger.info(f"Detected ORIENTED scheme for {action_name}")
                return
            
            # Check for cardinal movement (4-direction grid)
            if self._is_cardinal_movement(action_name, inputs):
                self.action_scheme = GriddlyActionScheme.CARDINAL
                self.action_map = self._build_cardinal_map(inputs)
                logger.info(f"Detected CARDINAL scheme for {action_name}")
                return
        
        # Default to cardinal if no explicit inputs (Sokoban, Bait, 2D Embodied Manipulation With Inventory)
        if not self.action_scheme:
            self.action_scheme = GriddlyActionScheme.CARDINAL
            self.action_map = {
                "w": "up",
                "a": "left",
                "s": "down",
                "d": "right",
                "1": "left",   # Alternate numeric input
                "2": "up",
                "3": "right",
                "4": "down"
            }
            logger.info("Defaulting to CARDINAL scheme (no explicit InputMapping)")
    
    def _is_oriented_movement(self, action_name: str, inputs: Dict) -> bool:
        """
        Detect oriented movement (rotation-based like Zelda).
        
        Characteristics:
        - Has "Rotate left" and "Rotate right" inputs
        - Has "Move forwards" or similar
        - Uses OrientationVector
        
        Args:
            action_name: Name of the action
            inputs: InputMapping.Inputs dict
            
        Returns:
            True if oriented movement detected
        """
        # if action_name.lower() != 'move':
        #     return False
        
        if not inputs:
            return False
        
        # Check for rotation keywords
        has_rotate_left = False
        has_rotate_right = False
        has_forward = False
        
        for input_id, input_data in inputs.items():
            desc = input_data.get('Description', '').lower()
            orientation = input_data.get('OrientationVector')
            
            if 'rotate left' in desc or 'turn left' in desc:
                has_rotate_left = True
            if 'rotate right' in desc or 'turn right' in desc:
                has_rotate_right = True
            if 'forward' in desc or 'move forward' in desc:
                has_forward = True
            
            # Check for OrientationVector usage (strong indicator)
            if orientation and isinstance(orientation, list):
                if orientation in [[-1, 0], [1, 0]]:  # Rotation vectors
                    return True
        
        return has_rotate_left and has_rotate_right and has_forward
    
    def _is_cardinal_movement(self, action_name: str, inputs: Dict) -> bool:
        """
        Detect cardinal movement (grid-based like Sokoban).
        
        Characteristics:
        - Action named "move"
        - No rotation mechanics
        - Simple 4-directional or no explicit inputs
        
        Args:
            action_name: Name of the action
            inputs: InputMapping.Inputs dict
            
        Returns:
            True if cardinal movement detected
        """
        # if action_name.lower() != 'move':
        #     return False
        
        # If no inputs specified, assume cardinal (default WASD)
        if not inputs:
            return action_name.lower() == 'move'
        
        # Check for cardinal direction keywords
        cardinal_keywords = ['up', 'down', 'left', 'right', 'north', 'south', 'east', 'west']
        
        # Check for VectorToDest usage (strong indicator)
        has_vector_movement = False

        for input_id, input_data in inputs.items():
            desc = input_data.get('Description', '').lower()
            if any(keyword in desc for keyword in cardinal_keywords):
                return True
            
            vector = input_data.get('VectorToDest')
            if vector and isinstance(vector, list) and len(vector) == 2:
                # Check for unit vectors [0,1], [0,-1], [1,0], [-1,0]
                if all(val in [-1, 0, 1] for val in vector):
                    has_vector_movement = True

        return has_vector_movement
    
    def _build_oriented_map(self, inputs: Dict) -> Dict[str, str]:
        """
        Build key mapping for oriented movement.
        
        Scheme: W=forward, A=rotate left, D=rotate right, S=backward
        Maps to numeric inputs (1-4) that the game expects.
        
        Args:
            inputs: InputMapping.Inputs dict
            
        Returns:
            Key mapping dict
        """
        mapping = {}
        
        for input_id, input_data in inputs.items():
            desc = input_data.get('Description', '').lower()
            
            # Map letter keys to the numeric input IDs that Griddly expects
            if 'rotate left' in desc or 'turn left' in desc:
                mapping['a'] = input_id  # Usually '1'
                mapping['1'] = input_id
            elif 'rotate right' in desc or 'turn right' in desc:
                mapping['d'] = input_id  # Usually '3'
                mapping['3'] = input_id
            elif 'forward' in desc or 'move forward' in desc:
                mapping['w'] = input_id  # Usually '2'
                mapping['2'] = input_id
            elif 'backward' in desc or 'move backward' in desc:
                mapping['s'] = input_id  # Usually '4'
                mapping['4'] = input_id
        
        logger.info(f"Oriented mapping: {mapping}")
        return mapping
    
    def _build_cardinal_map(self, inputs: Dict) -> Dict[str, str]:
        """
        Build key mapping for cardinal movement.
        
        Scheme: W=up, A=left, S=down, D=right
        
        Args:
            inputs: InputMapping.Inputs dict
            
        Returns:
            Key mapping dict
        """
        # Default WASD mapping
        mapping = {
            "w": "up",
            "a": "left",
            "s": "down",
            "d": "right",
            "1": "left",
            "2": "up",
            "3": "right",
            "4": "down"
        }
        
        # Try to detect specific direction mapping from YAML
        for input_id, input_data in inputs.items():
            desc = input_data.get('Description', '').lower()
            vector = input_data.get('VectorToDest')
            
            # 1. Check Description
            if 'up' in desc or 'north' in desc:
                mapping['w'] = input_id
                mapping['2'] = input_id
            elif 'down' in desc or 'south' in desc:
                mapping['s'] = input_id
                mapping['4'] = input_id
            elif 'left' in desc or 'west' in desc:
                mapping['a'] = input_id
                mapping['1'] = input_id
            elif 'right' in desc or 'east' in desc:
                mapping['d'] = input_id
                mapping['3'] = input_id
            
            # 2. Check VectorToDest [x, y]
            # Standard Griddly: y increases downwards (0,1 is Down)
            elif vector and isinstance(vector, list) and len(vector) == 2:
                x, y = vector
                if x == 0 and y == -1: # Up
                    mapping['w'] = input_id
                    mapping['2'] = input_id
                elif x == 0 and y == 1: # Down
                    mapping['s'] = input_id
                    mapping['4'] = input_id
                elif x == -1 and y == 0: # Left
                    mapping['a'] = input_id
                    mapping['1'] = input_id
                elif x == 1 and y == 0: # Right
                    mapping['d'] = input_id
                    mapping['3'] = input_id
        
        logger.info(f"Cardinal mapping: {mapping}")
        return mapping
    
    def map_action(self, action: Any) -> str:
        """Map a logical action or key to the correct game key."""
        if action is None:
            return "w"
            
        # Ensure action is a string for case-insensitive lookup
        action_str = str(action).lower().strip()
        
        # Direct mapping if available.
        if action_str in self.action_map:
            return self.action_map[action_str]
        
        # Fallback: return as-is
        return action
    
    def get_control_description(self) -> str:
        """
        Get human-readable description of controls.
        
        Returns:
            Control description string
        """
        if self.action_scheme == GriddlyActionScheme.ORIENTED:
            return """ORIENTED CONTROLS:
- W or 2: Move forward
- A or 1: Rotate left
- D or 3: Rotate right
- S or 4: Move backward"""
        
        elif self.action_scheme == GriddlyActionScheme.CARDINAL:
            return """CARDINAL CONTROLS:
- W or 2: Move up
- A or 1: Move left
- S or 4: Move down
- D or 3: Move right"""
        
        else:
            return "CONTROLS: Standard WASD movement"
    
    def get_available_actions(self) -> List[str]:
        """
        Get list of available action strings.
        
        Returns:
            List of valid action strings
        """
        if self.action_scheme == GriddlyActionScheme.ORIENTED:
            return ["w", "a", "d", "s", "1", "2", "3", "4", "forward", "left", "right", "backward"]
        
        elif self.action_scheme == GriddlyActionScheme.CARDINAL:
            return ["w", "a", "s", "d", "1", "2", "3", "4", "up", "down", "left", "right"]
        
        else:
            return ["w", "a", "s", "d"]


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        yaml_path = sys.argv[1]
        parser = GriddlyActionParser(yaml_path)
        
        print(f"Game: {parser.config.get('Environment', {}).get('Name', 'Unknown')}")
        print(f"Scheme: {parser.action_scheme}")
        print(f"\n{parser.get_control_description()}")
        print(f"\nAction Map: {parser.action_map}")
        print(f"\nAvailable Actions: {parser.get_available_actions()}")
    else:
        print("Usage: python griddly_action_parser.py <path_to_griddly.yaml>")
