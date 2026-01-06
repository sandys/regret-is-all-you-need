"""
CodeAct-style agent using Gemini via Vertex AI.

Implements a ReAct-style agent that reasons about code and takes actions
to fix bugs in frontend applications.
"""

import base64
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

import vertexai
from google.api_core import exceptions as google_exceptions
from vertexai.generative_models import GenerativeModel, Part, Content

from ..config import LLMConfig

logger = logging.getLogger(__name__)

# Retry configuration for API errors
MAX_RETRIES = 5
INITIAL_RETRY_DELAY = 2.0  # seconds
MAX_RETRY_DELAY = 60.0  # seconds

# System prompt for the code-fixing agent
SYSTEM_PROMPT = """You are an expert software engineer specialized in debugging and fixing frontend bugs.

You are given a bug report from a GitHub issue and must fix the bug in the codebase.
You have access to the following actions:

1. **search** - Search for files or code patterns
   ```json
   {"type": "search", "query": "search pattern", "path": "optional/path"}
   ```

2. **read** - Read a file's contents
   ```json
   {"type": "read", "path": "path/to/file"}
   ```

3. **edit** - Edit a file (provide full new content)
   ```json
   {"type": "edit", "path": "path/to/file", "content": "new file content"}
   ```

4. **exec** - Execute a shell command
   ```json
   {"type": "exec", "command": "npm test"}
   ```

5. **navigate** - Navigate the browser to a URL
   ```json
   {"type": "navigate", "url": "http://..."}
   ```

6. **submit** - Submit your fix (use when you're confident the bug is fixed)
   ```json
   {"type": "submit"}
   ```

For each step:
1. Think about what you need to do next
2. Take ONE action
3. Wait for the observation before proceeding

Format your response as:
<thought>
Your reasoning about what to do next...
</thought>

<action>
{"type": "action_type", ...}
</action>

Important guidelines:
- Always read relevant files before making edits
- Make minimal, focused changes to fix the bug
- Test your changes before submitting
- The codebase is a Node.js/JavaScript frontend project
"""


class CodeActAgent:
    """
    Agent that uses Gemini to reason about code and take actions.

    Implements the CodeAct paradigm where the agent reasons in natural language
    and produces structured actions.
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        """
        Initialize the agent.

        Args:
            config: LLM configuration
        """
        self.config = config or LLMConfig()
        # Initialize Vertex AI with GCP credentials
        vertexai.init(
            project=self.config.gcp_project,
            location=self.config.gcp_location,
        )
        self.model = GenerativeModel(
            self.config.model,
            system_instruction=SYSTEM_PROMPT,
        )
        self.conversation_history: List[Content] = []

    def reset(self, problem_statement: str, golden_reasoning_trace: Optional[str] = None):
        """
        Reset the agent for a new task.

        Args:
            problem_statement: The bug report/problem to solve
            golden_reasoning_trace: Optional human-curated reasoning (Chain of Thought)
        """
        initial_message = f"Please fix the following issue:\n\n{problem_statement}"

        # Inject golden reasoning if available (from Problem Design Engineer)
        if golden_reasoning_trace:
            initial_message += f"""

## Expert Analysis (Reference)

The following analysis is provided by a human expert. Use this reasoning
as guidance for your approach:

{golden_reasoning_trace}

---

Now analyze the codebase and implement the fix based on this guidance.
"""

        self.conversation_history = [
            Content(
                role="user",
                parts=[Part.from_text(initial_message)],
            )
        ]

    async def act(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate an action based on the current observation.

        Args:
            observation: Current environment observation

        Returns:
            Action dictionary
        """
        # Add observation to conversation (if we have one from previous step)
        if len(self.conversation_history) > 1:
            obs_text = self._format_observation(observation)
            self.conversation_history.append(
                Content(
                    role="user",
                    parts=[Part.from_text(f"<observation>\n{obs_text}\n</observation>")],
                )
            )

        # Manage context window to prevent token overflow
        self._manage_context_window()

        # Generate response from Gemini with retry logic for transient errors
        generation_config = {
            "max_output_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }

        response = None
        last_error = None
        retry_delay = INITIAL_RETRY_DELAY

        for attempt in range(MAX_RETRIES):
            try:
                response = self.model.generate_content(
                    self.conversation_history,
                    generation_config=generation_config,
                )
                break  # Success, exit retry loop
            except google_exceptions.ResourceExhausted as e:
                last_error = e
                if attempt < MAX_RETRIES - 1:
                    logger.warning(
                        f"Rate limited (429), retrying in {retry_delay:.1f}s "
                        f"(attempt {attempt + 1}/{MAX_RETRIES})"
                    )
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, MAX_RETRY_DELAY)
                else:
                    logger.error(f"Rate limit exceeded after {MAX_RETRIES} retries")
                    raise
            except google_exceptions.ServiceUnavailable as e:
                last_error = e
                if attempt < MAX_RETRIES - 1:
                    logger.warning(
                        f"Service unavailable (503), retrying in {retry_delay:.1f}s "
                        f"(attempt {attempt + 1}/{MAX_RETRIES})"
                    )
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, MAX_RETRY_DELAY)
                else:
                    logger.error(f"Service unavailable after {MAX_RETRIES} retries")
                    raise

        if response is None:
            raise last_error or RuntimeError("Failed to generate response")

        # Extract the response text (handle multiple content parts)
        try:
            response_text = response.text
        except ValueError:
            # Gemini sometimes returns multiple content parts - concatenate them
            parts = response.candidates[0].content.parts
            response_text = "\n".join(part.text for part in parts if hasattr(part, 'text'))

        # Add to conversation history
        self.conversation_history.append(
            Content(
                role="model",
                parts=[Part.from_text(response_text)],
            )
        )

        # Parse thought and action from response
        thought, action = self._parse_response(response_text)

        # Add thought to the action for logging
        action["thought"] = thought

        logger.info(f"Agent thought: {thought[:200]}...")
        logger.info(f"Agent action: {action.get('type', 'unknown')}")

        return action

    def _manage_context_window(self):
        """
        Manage conversation history to keep it within token limits.
        
        Strategy: Keep the first message (problem statement) and the most recent messages.
        Discard the middle if the estimated token count exceeds the safe threshold.
        """
        # Safe threshold for Gemini 1.5 Pro/Flash (1M context window)
        # Using 900k as a safe upper bound
        MAX_TOKENS = 900000
        # Estimate: 4 characters per token
        EST_CHARS_PER_TOKEN = 4
        
        # Calculate total characters in text parts
        current_chars = 0
        for msg in self.conversation_history:
            for part in msg.parts:
                if hasattr(part, 'text'):
                    current_chars += len(part.text)
                    
        estimated_tokens = current_chars // EST_CHARS_PER_TOKEN
        
        if estimated_tokens > MAX_TOKENS:
            logger.warning(f"Context size ({estimated_tokens} tokens) exceeds limit. Pruning history.")
            
            # Keep first message (problem statement)
            pruned_history = [self.conversation_history[0]]
            
            # Keep last N messages that fit in the remaining budget
            # We reserve 20% for the first message + generation
            budget_chars = (MAX_TOKENS * 0.8) * EST_CHARS_PER_TOKEN
            
            recent_msgs = []
            current_recent_chars = 0
            
            # Iterate backwards through history (skipping the first one)
            for msg in reversed(self.conversation_history[1:]):
                msg_chars = 0
                for part in msg.parts:
                    if hasattr(part, 'text'):
                        msg_chars += len(part.text)
                
                if current_recent_chars + msg_chars < budget_chars:
                    recent_msgs.insert(0, msg)
                    current_recent_chars += msg_chars
                else:
                    break
            
            # Add a placeholder message indicating skipped context
            skipped_count = len(self.conversation_history) - 1 - len(recent_msgs)
            if skipped_count > 0:
                pruned_history.append(
                    Content(
                        role="user", 
                        parts=[Part.from_text(f"[... {skipped_count} intermediate messages summarized/omitted for brevity ...]")]
                    )
                )
            
            pruned_history.extend(recent_msgs)
            self.conversation_history = pruned_history
            
            logger.info(f"History pruned.")

    def _format_observation(self, observation: Dict[str, Any]) -> str:
        """Format observation for the agent."""
        parts = []

        for key, value in observation.items():
            if key == "screenshot":
                # Don't include raw screenshot in text
                parts.append("screenshot: [captured]")
            elif key == "exec_result":
                parts.append(f"Command output:\n```\n{value}\n```")
            elif key == "error":
                parts.append(f"Error: {value}")
            elif key == "files":
                files_list = "\n".join(f"  - {f}" for f in value[:50])
                parts.append(f"Available files:\n{files_list}")
            elif isinstance(value, str) and len(value) > 10000:
                parts.append(f"{key}:\n{value[:10000]}...[truncated]")
            else:
                parts.append(f"{key}: {value}")

        return "\n".join(parts)

    def _parse_response(self, response: str) -> tuple[str, Dict[str, Any]]:
        """
        Parse thought and action from agent response.

        Args:
            response: Raw response text

        Returns:
            Tuple of (thought, action_dict)
        """
        thought = ""
        action = {"type": "unknown"}

        # Extract thought
        thought_match = re.search(r"<thought>(.*?)</thought>", response, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()

        # Extract action
        action_match = re.search(r"<action>(.*?)</action>", response, re.DOTALL)
        if action_match:
            action_text = action_match.group(1).strip()

            # Try multiple parsing strategies
            parsed = False

            # Strategy 1: Direct JSON parse
            try:
                action = json.loads(action_text)
                parsed = True
            except json.JSONDecodeError:
                pass

            # Strategy 2: Extract from code block
            if not parsed:
                json_match = re.search(r"```(?:json)?\s*(.*?)\s*```", action_text, re.DOTALL)
                if json_match:
                    try:
                        action = json.loads(json_match.group(1))
                        parsed = True
                    except json.JSONDecodeError:
                        pass

            # Strategy 3: Find JSON object pattern (handles multi-line)
            if not parsed:
                # Match from first { to last }
                brace_match = re.search(r'\{.*\}', action_text, re.DOTALL)
                if brace_match:
                    try:
                        action = json.loads(brace_match.group(0))
                        parsed = True
                    except json.JSONDecodeError:
                        pass

            # Strategy 4: Special handling for edit actions with multi-line content
            # LLMs often produce JSON with literal newlines in content instead of \n
            if not parsed:
                action = self._parse_edit_action_with_raw_content(action_text)
                if action.get("type") != "unknown":
                    parsed = True

            # Strategy 5: Parse line by line for simple actions
            if not parsed:
                type_match = re.search(r'"type"\s*:\s*"(\w+)"', action_text)
                if type_match:
                    action = {"type": type_match.group(1)}
                    # Extract other simple fields
                    for field in ["query", "path", "command", "url"]:
                        field_match = re.search(rf'"{field}"\s*:\s*"([^"]*)"', action_text)
                        if field_match:
                            action[field] = field_match.group(1)
                    parsed = True

            if not parsed:
                logger.warning(f"Failed to parse action from response")

        return thought, action

    def _parse_edit_action_with_raw_content(self, action_text: str) -> Dict[str, Any]:
        """
        Parse edit actions where the LLM produced raw multi-line content.

        LLMs often produce:
        {"type": "edit", "path": "file.js", "content": "line1
        line2
        line3"}

        Instead of properly escaped JSON. This method handles that case.
        """
        action = {"type": "unknown"}

        # Check if this looks like an edit action
        if '"type"' not in action_text or '"edit"' not in action_text:
            return action

        # Extract type
        type_match = re.search(r'"type"\s*:\s*"(\w+)"', action_text)
        if not type_match or type_match.group(1) != "edit":
            return action

        action["type"] = "edit"

        # Extract path
        path_match = re.search(r'"path"\s*:\s*"([^"]+)"', action_text)
        if path_match:
            action["path"] = path_match.group(1)

        # Extract content using a character-by-character approach for robustness
        content = self._extract_content_field(action_text)
        if content is not None:
            action["content"] = content

        return action

    def _extract_content_field(self, action_text: str) -> Optional[str]:
        """
        Extract content field from malformed JSON by scanning character by character.

        Handles cases where LLMs produce literal newlines, embedded quotes, etc.
        """
        # Find the start of content field
        content_start_match = re.search(r'"content"\s*:\s*"', action_text)
        if not content_start_match:
            return None

        start_pos = content_start_match.end()

        # Scan forward to find the end of the string
        # The content ends at an unescaped " followed by whitespace and } or ,
        content_chars = []
        i = start_pos

        while i < len(action_text):
            char = action_text[i]

            # Check for escape sequence
            if char == '\\' and i + 1 < len(action_text):
                next_char = action_text[i + 1]
                if next_char == 'n':
                    content_chars.append('\n')
                    i += 2
                    continue
                elif next_char == 't':
                    content_chars.append('\t')
                    i += 2
                    continue
                elif next_char == '"':
                    content_chars.append('"')
                    i += 2
                    continue
                elif next_char == '\\':
                    content_chars.append('\\')
                    i += 2
                    continue
                elif next_char == 'r':
                    content_chars.append('\r')
                    i += 2
                    continue
                # Unknown escape - keep as is
                content_chars.append(char)
                i += 1
                continue

            # Check for unescaped quote - potential end
            if char == '"':
                # Look ahead to see if this is the end
                rest = action_text[i+1:].lstrip()
                if rest.startswith('}') or rest.startswith(','):
                    # This is the end of the content
                    break
                # Embedded quote in raw content - keep it
                content_chars.append(char)
                i += 1
                continue

            # Regular character
            content_chars.append(char)
            i += 1

        if content_chars:
            return ''.join(content_chars)
        return None

    def get_conversation_history(self) -> List[Content]:
        """Get the full conversation history."""
        return self.conversation_history.copy()

    def get_token_usage(self) -> Dict[str, int]:
        """
        Estimate token usage for the conversation.

        Returns rough estimates based on character count.
        """
        total_chars = 0
        for msg in self.conversation_history:
            for part in msg.parts:
                if hasattr(part, 'text'):
                    total_chars += len(part.text)
        # Rough estimate: ~4 chars per token
        estimated_tokens = total_chars // 4

        return {
            "estimated_tokens": estimated_tokens,
            "message_count": len(self.conversation_history),
        }


class MultimodalCodeActAgent(CodeActAgent):
    """
    Extended agent that can process screenshots.

    Uses Gemini's vision capabilities to analyze visual output.
    """

    async def act(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate an action, including screenshot analysis if available.

        Args:
            observation: Current environment observation (may include screenshot)

        Returns:
            Action dictionary
        """
        # If we have a screenshot and it's not the first message
        screenshot = observation.get("screenshot")
        if screenshot and len(self.conversation_history) > 1:
            # Create multimodal message with image
            parts = []

            # Add text observations
            text_obs = {k: v for k, v in observation.items() if k != "screenshot"}
            if text_obs:
                parts.append(
                    Part.from_text(f"<observation>\n{self._format_observation(text_obs)}\n</observation>")
                )

            # Add screenshot as image (Gemini uses inline_data for base64 images)
            image_bytes = base64.b64decode(screenshot)
            parts.append(Part.from_data(image_bytes, mime_type="image/png"))

            self.conversation_history.append(
                Content(role="user", parts=parts)
            )
        elif len(self.conversation_history) > 1:
            # Text-only observation
            obs_text = self._format_observation(observation)
            self.conversation_history.append(
                Content(
                    role="user",
                    parts=[Part.from_text(f"<observation>\n{obs_text}\n</observation>")],
                )
            )

        # Generate response from Gemini with retry logic for transient errors
        generation_config = {
            "max_output_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }

        response = None
        last_error = None
        retry_delay = INITIAL_RETRY_DELAY

        for attempt in range(MAX_RETRIES):
            try:
                response = self.model.generate_content(
                    self.conversation_history,
                    generation_config=generation_config,
                )
                break  # Success, exit retry loop
            except google_exceptions.ResourceExhausted as e:
                last_error = e
                if attempt < MAX_RETRIES - 1:
                    logger.warning(
                        f"Rate limited (429), retrying in {retry_delay:.1f}s "
                        f"(attempt {attempt + 1}/{MAX_RETRIES})"
                    )
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, MAX_RETRY_DELAY)
                else:
                    logger.error(f"Rate limit exceeded after {MAX_RETRIES} retries")
                    raise
            except google_exceptions.ServiceUnavailable as e:
                last_error = e
                if attempt < MAX_RETRIES - 1:
                    logger.warning(
                        f"Service unavailable (503), retrying in {retry_delay:.1f}s "
                        f"(attempt {attempt + 1}/{MAX_RETRIES})"
                    )
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, MAX_RETRY_DELAY)
                else:
                    logger.error(f"Service unavailable after {MAX_RETRIES} retries")
                    raise

        if response is None:
            raise last_error or RuntimeError("Failed to generate response")

        response_text = response.text

        self.conversation_history.append(
            Content(
                role="model",
                parts=[Part.from_text(response_text)],
            )
        )

        thought, action = self._parse_response(response_text)
        action["thought"] = thought

        return action
