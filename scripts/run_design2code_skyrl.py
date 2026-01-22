"""
Run a Design2Code task via the SkyRL Ray-backed interface.

Uses RayBackedTextEnv + OpenHands policy to ensure EnvActor path.
"""

import argparse
from pathlib import Path

from w8_rl.rollout.config import RolloutConfig
from w8_rl.skyrl.stub_runner import run_evaluation, print_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Design2Code via SkyRL Ray-backed interface")
    parser.add_argument("--instance-id", default="design2code_0000")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--policy", type=str, default="openhands", choices=["random", "stub", "openhands"])
    parser.add_argument("--output", type=str, default="/home/ray/app/output/skyrl_results.jsonl")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--cdp-isolation", type=str, default="per_worker_tabs")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config = RolloutConfig()
    config.max_steps = args.max_steps
    config.cdp_isolation = args.cdp_isolation

    results = run_evaluation(
        task_id=args.instance_id,
        num_episodes=args.episodes,
        output_path=output_path,
        policy_name=args.policy,
        config=config,
    )

    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
