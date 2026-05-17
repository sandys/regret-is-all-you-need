from pathlib import Path


TEST_FILES = sorted(
    str(path)
    for path in Path("tests").rglob("test_*.py")
    if "tests/lint/" not in str(path)
)


# Files with static lint equivalents (or already-lint tests).
LINT_EQUIVALENTS = {
    "tests/test_design2code_dataflow.py",
    "tests/openhands/test_workspace_setup.py",
    "tests/openhands/test_reward_collector.py",
    "tests/openhands/test_code_quality.py",
    "tests/rollout/test_cleanup_verification.py",
    "tests/rollout/test_config.py",
    # OpenEnv interface tests
    "tests/openenv/test_models.py",
    # SkyRL interface tests
    "tests/skyrl/test_base_text_env.py",
    # Tinker unit tests have lint equivalents
    "tests/tinker/test_dataset.py",
    "tests/tinker/test_renderer.py",
    "tests/tinker/test_types.py",
    "tests/tinker/test_hard_task_biasing.py",
    "tests/tinker/test_policy_config.py",
    "tests/docusaurus_lint/test_docusaurus_rules.py",
    # Rewards unit tests
    "tests/rewards/test_rubric_evaluator.py",
    # Griddly generated-level unit tests
    "tests/griddly/test_embodied_inventory_levels.py",
}


# Runtime-only or integration-heavy tests that are not statically lintable.
RUNTIME_ONLY = {
    "tests/openhands/test_reward_collector.py",  # Some cases remain runtime-only
    "tests/rollout/test_inference_router.py",
    "tests/rollout/test_flow_control.py",
    "tests/rollout/test_screenshot.py",
    "tests/rollout/test_coordinator.py",
    "tests/rollout/test_trajectory_integrity.py",
    "tests/rollout/test_coordinator_no_ray_hang.py",
    "tests/rollout/test_fault_injection.py",
    "tests/rollout/test_trainer_actor.py",
    "tests/rollout/test_env_actor.py",
    "tests/rollout/test_env_master.py",
    "tests/rollout/test_async_proof.py",
    "tests/rollout/test_spec_rollout_regressions.py",
    "tests/rollout/test_schedulers.py",
    "tests/rollout/test_messages.py",
    "tests/rollout/test_policy_backend.py",
    "tests/rollout/test_env_actor_correctness.py",
    "tests/rollout/test_ray_integration.py",
    "tests/rollout/test_env_reset.py",
    "tests/rollout/test_cdp_isolation.py",
    "tests/rollout/test_action_repetition.py",
    "tests/openhands/test_reward_collector.py",
    "tests/openhands/test_workspace_setup.py",
    # CDP/Browser tests require Ray/Docker
    "tests/test_cdp_browser_context.py",
    "tests/test_cdp_pool.py",
    "tests/test_clip_server.py",
}


def test_all_tests_accounted_for():
    missing = sorted(set(TEST_FILES) - LINT_EQUIVALENTS - RUNTIME_ONLY)
    assert not missing, f"Tests missing lint coverage classification: {missing}"
