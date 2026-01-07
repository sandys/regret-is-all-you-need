#!/usr/bin/env python3
"""
Test SkyRL Environment without Training.

Validates the SWE-bench SkyRL environment works correctly by:
1. Loading a task from parquet
2. Initializing the environment
3. Running a few mock actions
4. Verifying rewards are computed

This is much faster than running full training to validate the environment.

IMPORTANT: This script should be run inside Docker, not on the host machine.
Use the launch script for proper containerized execution:

Usage:
    # Quick mock test (runs in Docker, no emulator needed)
    ./scripts/launch_ray_cluster.sh test mock

    # Quick test with rebuild
    ./scripts/launch_ray_cluster.sh test quick

    # Full test with emulator and real task
    ./scripts/launch_ray_cluster.sh test full django__django-10097

    # Validate imports only
    ./scripts/launch_ray_cluster.sh validate

Direct execution (inside container only):
    python scripts/test_skyrl_env.py --mock
    python scripts/test_skyrl_env.py --task django__django-10097
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def test_imports():
    """Test that all SkyRL modules can be imported."""
    logger.info("Testing imports...")

    try:
        from swe_rl.skyrl import (
            SWEBenchSkyRLEnv,
            flatten_reward,
            DEFAULT_REWARD_WEIGHTS,
            convert_swebench_to_parquet,
        )
        logger.info("  ✓ swe_rl.skyrl imports OK")
    except ImportError as e:
        logger.error(f"  ✗ Import error: {e}")
        return False

    try:
        from swe_rl.skyrl.env import SWEBenchSkyRLEnv
        from swe_rl.skyrl.reward import RewardWeights, flatten_reward
        from swe_rl.skyrl.generator import SWEBenchGenerator
        from swe_rl.skyrl.data import SWEBENCH_PARQUET_SCHEMA
        logger.info("  ✓ All submodule imports OK")
    except ImportError as e:
        logger.error(f"  ✗ Submodule import error: {e}")
        return False

    return True


def test_reward_flattening():
    """Test reward flattening logic."""
    logger.info("Testing reward flattening...")

    from swe_rl.skyrl.reward import (
        flatten_reward,
        RewardWeights,
        DEFAULT_REWARD_WEIGHTS,
        extract_reward_components,
    )

    # Test with mock multi-signal reward
    mock_info = {
        "multi_signal_reward": {
            "visual": 0.95,
            "semantic_role_distribution": 0.8,
            "semantic_text_content": 0.7,
            "semantic_interactive": 0.9,
            "semantic_landmarks": 1.0,
            "semantic_hierarchical": 0.85,
            "semantic_form_state": 1.0,
            "cls": 1.0,
            "lcp": 0.9,
            "inp": 1.0,
            "console_errors": 1.0,
            "performance": 0.8,
            "layout_similarity": 0.7,
            "dom_structure": 0.75,
        },
        "chromiumrl_reward": {
            "layout_timing": 0.6,
            "cls_attribution": 0.8,
            "compositor": 1.0,
            "touch_fidelity": 1.0,
        },
        "patch_reward": {
            "similarity": 0.85,
        },
    }

    # Extract components
    components = extract_reward_components(mock_info)
    logger.info(f"  Extracted {len(components)} reward components")

    # Flatten with default weights
    scalar = flatten_reward(components)
    logger.info(f"  Flattened reward (default weights): {scalar:.4f}")

    # Test custom weights
    patch_only = RewardWeights.patch_only()
    scalar_patch = flatten_reward(components, patch_only)
    logger.info(f"  Flattened reward (patch only): {scalar_patch:.4f}")

    # Verify values are reasonable
    assert 0 <= scalar <= 1, f"Reward out of range: {scalar}"
    assert 0 <= scalar_patch <= 1, f"Patch reward out of range: {scalar_patch}"
    assert abs(scalar_patch - 0.85) < 0.01, f"Patch-only should be ~0.85, got {scalar_patch}"

    logger.info("  ✓ Reward flattening OK")
    return True


def test_parquet_schema():
    """Test parquet schema and conversion."""
    logger.info("Testing parquet schema...")

    from swe_rl.skyrl.data import SWEBENCH_PARQUET_SCHEMA

    # Check schema has expected fields
    field_names = [f.name for f in SWEBENCH_PARQUET_SCHEMA]
    required_fields = ["instance_id", "repo", "problem_statement", "gold_patch"]

    for field in required_fields:
        assert field in field_names, f"Missing required field: {field}"

    logger.info(f"  Schema has {len(field_names)} fields")
    logger.info(f"  ✓ Parquet schema OK")
    return True


def test_env_mock():
    """Test environment with mock actions (no Docker needed)."""
    logger.info("Testing environment (mock mode)...")

    from swe_rl.skyrl.env.swe_bench_env import SkyRLEnvStepOutput

    # Test step output dataclass
    output = SkyRLEnvStepOutput(
        observations=["Test observation"],
        reward=0.75,
        done=False,
        metadata={"turn": 1, "action_type": "read"},
    )

    assert output.reward == 0.75
    assert not output.done
    assert len(output.observations) == 1

    logger.info("  ✓ Environment dataclasses OK")
    return True


def test_env_real(task_id: str, cdp_url: str = "http://localhost:9224"):
    """Test environment with real Docker containers."""
    logger.info(f"Testing environment with real task: {task_id}")

    from swe_rl.skyrl.env import SWEBenchSkyRLEnv

    env = SWEBenchSkyRLEnv(
        instance_id=task_id,
        cdp_url=cdp_url,
        max_turns=5,  # Short test
    )

    try:
        # Initialize
        logger.info("  Initializing environment...")
        prompt, metadata = env.init()

        logger.info(f"  ✓ Environment initialized")
        logger.info(f"    Prompt length: {len(prompt)} chars")
        logger.info(f"    Metadata: {metadata}")

        # Test a few actions
        test_actions = [
            '<thought>Let me search for relevant files.</thought>\n<action>{"type": "search", "query": "test", "path": "."}</action>',
            '<thought>Let me read the README.</thought>\n<action>{"type": "read", "path": "README.md"}</action>',
        ]

        for i, action in enumerate(test_actions):
            logger.info(f"  Step {i+1}: Executing action...")
            result = env.step(action)

            logger.info(f"    Observations: {len(result.observations)} items")
            logger.info(f"    Reward: {result.reward:.4f}")
            logger.info(f"    Done: {result.done}")
            logger.info(f"    Metadata: {result.metadata.get('action_type')}")

            if result.done:
                break

        logger.info("  ✓ Environment step execution OK")
        return True

    except Exception as e:
        logger.error(f"  ✗ Environment error: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        env.close()


def test_generator_mock():
    """Test generator without actually running tasks."""
    logger.info("Testing generator (mock)...")

    from swe_rl.skyrl.generator import SWEBenchGenerator, TrajectoryResult

    # Test trajectory result
    result = TrajectoryResult(
        instance_id="test__test-123",
        prompt="Test prompt",
        turns=[{"response": "test", "observations": [], "reward": 0.5}],
        final_reward=0.75,
        success=True,
    )

    result_dict = result.to_dict()
    assert result_dict["instance_id"] == "test__test-123"
    assert result_dict["success"] == True

    logger.info("  ✓ Generator dataclasses OK")
    return True


def run_inference_test(
    task_id: str,
    model: str = "mock",
    cdp_url: str = "http://localhost:9224",
    max_turns: int = 10,
):
    """
    Run a full inference test with a model.

    This simulates what would happen during training evaluation.
    """
    logger.info(f"Running inference test: {task_id} with model={model}")

    from swe_rl.skyrl.env import SWEBenchSkyRLEnv

    env = SWEBenchSkyRLEnv(
        instance_id=task_id,
        cdp_url=cdp_url,
        max_turns=max_turns,
    )

    try:
        prompt, metadata = env.init()
        logger.info(f"Task: {task_id}")
        logger.info(f"Repo: {metadata.get('repo')}")

        if model == "mock":
            # Use predefined mock responses
            responses = get_mock_responses()
        else:
            # Use actual model for inference
            responses = get_model_responses(model, prompt, max_turns)

        trajectory = []
        for i, response in enumerate(responses):
            logger.info(f"Turn {i+1}/{max_turns}")
            result = env.step(response)

            trajectory.append({
                "turn": i + 1,
                "action_type": result.metadata.get("action_type"),
                "reward": result.reward,
                "done": result.done,
            })

            if result.done:
                logger.info(f"Episode ended at turn {i+1}")
                logger.info(f"Final reward: {result.reward:.4f}")
                logger.info(f"Tests passed: {result.metadata.get('tests_passed')}")
                break

        return {
            "task_id": task_id,
            "turns": len(trajectory),
            "final_reward": trajectory[-1]["reward"] if trajectory else 0,
            "trajectory": trajectory,
        }

    finally:
        env.close()


def get_mock_responses() -> List[str]:
    """Get predefined mock responses for testing."""
    return [
        '<thought>Let me search for relevant files.</thought>\n<action>{"type": "search", "query": "def ", "path": "."}</action>',
        '<thought>Reading the main file.</thought>\n<action>{"type": "read", "path": "setup.py"}</action>',
        '<thought>Running tests to see current state.</thought>\n<action>{"type": "exec", "command": "python --version"}</action>',
        '<thought>Submitting.</thought>\n<action>{"type": "submit"}</action>',
    ]


def get_model_responses(model: str, prompt: str, max_turns: int) -> List[str]:
    """Get responses from an actual model."""
    # This would integrate with the actual model
    # For now, just return mock responses
    logger.warning(f"Model inference not implemented for {model}, using mock responses")
    return get_mock_responses()


def main():
    parser = argparse.ArgumentParser(
        description="Test SkyRL environment without training"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run only mock tests (no Docker/emulator needed)",
    )
    parser.add_argument(
        "--task",
        type=str,
        help="Specific task ID to test (requires Docker)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mock",
        help="Model for inference test (default: mock)",
    )
    parser.add_argument(
        "--cdp-url",
        type=str,
        default="http://localhost:9224",
        help="CDP URL for browser connection",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=10,
        help="Maximum turns for inference test",
    )

    args = parser.parse_args()

    results = []

    # Always run basic tests
    results.append(("imports", test_imports()))
    results.append(("reward_flattening", test_reward_flattening()))
    results.append(("parquet_schema", test_parquet_schema()))
    results.append(("env_mock", test_env_mock()))
    results.append(("generator_mock", test_generator_mock()))

    # Run real environment test if task specified
    if args.task and not args.mock:
        results.append(("env_real", test_env_real(args.task, args.cdp_url)))

        # Run full inference test
        try:
            inference_result = run_inference_test(
                args.task,
                args.model,
                args.cdp_url,
                args.max_turns,
            )
            logger.info(f"Inference result: {json.dumps(inference_result, indent=2)}")
            results.append(("inference", True))
        except Exception as e:
            logger.error(f"Inference test failed: {e}")
            results.append(("inference", False))

    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)

    passed = 0
    failed = 0
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {name}: {status}")
        if result:
            passed += 1
        else:
            failed += 1

    print("=" * 50)
    print(f"Passed: {passed}/{len(results)}")

    if failed > 0:
        print(f"Failed: {failed}")
        sys.exit(1)
    else:
        print("All tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()
