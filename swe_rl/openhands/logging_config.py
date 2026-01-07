"""
Detailed Logging Configuration for Customer Proof.

Sets up comprehensive logging with separate files for:
- ChromiumRL signals
- Test execution
- Patch comparison
- Full debug log

Output directory structure:
output/run_20260107_143200/
├── full.log                    # Complete debug log
├── chromiumrl_signals.log      # All ChromiumRL captures
├── test_execution.log          # All test runs with output
├── patch_comparison.log        # All patch comparisons
├── summary.json                # JSON summary
├── summary.txt                 # Human-readable summary
└── instances/                  # Per-instance data
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_detailed_logging(
    output_dir: str = "output",
    run_id: Optional[str] = None,
    log_level: int = logging.DEBUG,
    console_level: int = logging.INFO,
) -> Path:
    """
    Setup customer-facing detailed logs.

    Creates timestamped log directory with separate log files
    for each reward type (ChromiumRL, Test, Patch).

    Args:
        output_dir: Base output directory
        run_id: Optional run identifier (default: timestamp)
        log_level: Log level for file handlers (default: DEBUG)
        console_level: Log level for console (default: INFO)

    Returns:
        Path to the created log directory
    """
    # Create timestamped run directory
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_dir = Path(output_dir) / f"run_{run_id}"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create instances directory
    (log_dir / "instances").mkdir(exist_ok=True)

    # =========================================================================
    # Root Logger Configuration
    # =========================================================================
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Clear existing handlers
    root_logger.handlers.clear()

    # Formatter with detailed timestamp
    detailed_formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-40s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    simple_formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S"
    )

    # =========================================================================
    # Console Handler (INFO level for readable output)
    # =========================================================================
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(simple_formatter)
    root_logger.addHandler(console_handler)

    # =========================================================================
    # Full Debug Log (ALL events)
    # =========================================================================
    full_log_handler = logging.FileHandler(log_dir / "full.log")
    full_log_handler.setLevel(logging.DEBUG)
    full_log_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(full_log_handler)

    # =========================================================================
    # ChromiumRL Signals Log
    # =========================================================================
    chromiumrl_logger = logging.getLogger("swe_rl.rewards.chromiumrl")
    chromiumrl_handler = logging.FileHandler(log_dir / "chromiumrl_signals.log")
    chromiumrl_handler.setLevel(logging.DEBUG)
    chromiumrl_handler.setFormatter(detailed_formatter)
    chromiumrl_logger.addHandler(chromiumrl_handler)

    # =========================================================================
    # Test Execution Log
    # =========================================================================
    test_logger = logging.getLogger("swe_rl.rewards.test")
    test_handler = logging.FileHandler(log_dir / "test_execution.log")
    test_handler.setLevel(logging.DEBUG)
    test_handler.setFormatter(detailed_formatter)
    test_logger.addHandler(test_handler)

    # =========================================================================
    # Patch Comparison Log
    # =========================================================================
    patch_logger = logging.getLogger("swe_rl.rewards.patch")
    patch_handler = logging.FileHandler(log_dir / "patch_comparison.log")
    patch_handler.setLevel(logging.DEBUG)
    patch_handler.setFormatter(detailed_formatter)
    patch_logger.addHandler(patch_handler)

    # =========================================================================
    # OpenHands Agent Log
    # =========================================================================
    agent_logger = logging.getLogger("swe_rl.openhands.agent")
    agent_handler = logging.FileHandler(log_dir / "agent.log")
    agent_handler.setLevel(logging.DEBUG)
    agent_handler.setFormatter(detailed_formatter)
    agent_logger.addHandler(agent_handler)

    # =========================================================================
    # Reward Collector Log
    # =========================================================================
    collector_logger = logging.getLogger("swe_rl.openhands.reward_collector")
    collector_handler = logging.FileHandler(log_dir / "reward_collector.log")
    collector_handler.setLevel(logging.DEBUG)
    collector_handler.setFormatter(detailed_formatter)
    collector_logger.addHandler(collector_handler)

    # Log startup information
    logging.info("=" * 80)
    logging.info("OPENHANDS EVALUATION STARTED")
    logging.info("=" * 80)
    logging.info(f"Run ID:        {run_id}")
    logging.info(f"Log Directory: {log_dir}")
    logging.info(f"Log Level:     {logging.getLevelName(log_level)}")
    logging.info("=" * 80)

    return log_dir


def log_reward_health_summary(
    visual_count: int,
    semantic_count: int,
    chromiumrl_count: int,
    patch_count: int,
    test_count: int,
    total: int,
):
    """Log reward generation health summary."""
    logger = logging.getLogger(__name__)

    logger.info("=" * 80)
    logger.info("REWARD GENERATION HEALTH SUMMARY")
    logger.info("=" * 80)

    def status(count):
        rate = count / total * 100 if total > 0 else 0
        if rate == 100:
            return "OK"
        elif rate >= 90:
            return "WARN"
        else:
            return "FAIL"

    logger.info(f"Visual (SSIM):      {visual_count}/{total} ({visual_count/total*100:.1f}%) [{status(visual_count)}]")
    logger.info(f"Semantic:           {semantic_count}/{total} ({semantic_count/total*100:.1f}%) [{status(semantic_count)}]")
    logger.info(f"ChromiumRL:         {chromiumrl_count}/{total} ({chromiumrl_count/total*100:.1f}%) [{status(chromiumrl_count)}]")
    logger.info(f"Patch Similarity:   {patch_count}/{total} ({patch_count/total*100:.1f}%) [{status(patch_count)}]")
    logger.info(f"Test (is_resolved): {test_count}/{total} ({test_count/total*100:.1f}%) [{status(test_count)}]")

    # Overall health
    all_generated = min(visual_count, semantic_count, chromiumrl_count, patch_count, test_count)
    overall_rate = all_generated / total * 100 if total > 0 else 0

    logger.info("-" * 80)
    logger.info(f"OVERALL:            {all_generated}/{total} fully valid ({overall_rate:.1f}%)")

    if overall_rate < 100:
        logger.warning("CRITICAL: Some rewards failed to generate!")
    else:
        logger.info("SUCCESS: All rewards generated for all attempts!")

    logger.info("=" * 80)


def log_instance_start(instance_id: str, attempt: int, temperature: float):
    """Log start of instance evaluation."""
    logger = logging.getLogger(__name__)

    logger.info("=" * 80)
    logger.info(f"INSTANCE: {instance_id} | Attempt {attempt} | Temperature: {temperature}")
    logger.info("=" * 80)


def log_instance_complete(
    instance_id: str,
    is_resolved: bool,
    combined_reward: float,
    all_rewards_valid: bool,
    validation_issues: list,
):
    """Log completion of instance evaluation."""
    logger = logging.getLogger(__name__)

    status = "RESOLVED" if is_resolved else "UNRESOLVED"
    valid_status = "ALL REWARDS OK" if all_rewards_valid else f"FAILED: {validation_issues}"

    logger.info("-" * 80)
    logger.info(f"INSTANCE COMPLETE: {instance_id}")
    logger.info(f"  Status:          {status}")
    logger.info(f"  Combined Reward: {combined_reward:.4f}")
    logger.info(f"  Rewards Valid:   {valid_status}")
    logger.info("=" * 80)
