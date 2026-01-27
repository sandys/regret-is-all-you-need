"""Lint: Ensure training script extracts loss/grad_norm from correct source.

Bug history (2026-01-27):
- Training showed loss=0.0 because code looked for 'loss' key instead of 'loss:sum'
- Training showed grad_norm=0.0 because:
  1. grad_clip_norm was not set (SDK only reports grad_norm when clipping is enabled)
  2. Code looked for 'grad_norm' key instead of 'unclipped_grad_l2:mean'
"""

import ast
from pathlib import Path


def test_training_script_extracts_metrics_from_optim_result():
    """
    Verify that train_design2code_tinker.py extracts loss/grad_norm from
    optim_result, not just from fwd_bwd_result which doesn't contain them.

    The Tinker SDK returns loss/grad_norm in optim_step() response, not
    in forward_backward() response.

    Bug context: Training showed loss=0.0 and grad_norm=0.0 at every step
    because the code was extracting from fwd_bwd_result which doesn't have
    those keys (only num_tokens, num_datums, has_logprobs).
    """
    script = Path("scripts/train_design2code_tinker.py")
    source = script.read_text()

    # Must reference optim_result when extracting loss
    assert "optim_result" in source, "Training script must reference optim_result"

    # Parse the AST to find calls to .get() on fwd_bwd_result
    tree = ast.parse(source)

    fwd_bwd_only_loss = False
    fwd_bwd_only_grad_norm = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # Look for pattern: fwd_bwd_result.get("loss", ...)
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "fwd_bwd_result"
            ):
                for arg in node.args:
                    if isinstance(arg, ast.Constant):
                        if arg.value == "loss":
                            # Check if this is a fallback (nested inside optim_result.get)
                            # by looking at the parent context
                            fwd_bwd_only_loss = True
                        if arg.value == "grad_norm":
                            fwd_bwd_only_grad_norm = True

    # If we call fwd_bwd_result.get("loss"...), we must ALSO call optim_result.get("loss"...)
    if fwd_bwd_only_loss:
        assert 'optim_result.get("loss"' in source or "optim_result.get('loss'" in source, (
            "If using fwd_bwd_result.get('loss'), must also check optim_result first. "
            "Tinker SDK returns loss in optim_step(), not forward_backward()."
        )

    if fwd_bwd_only_grad_norm:
        assert 'optim_result.get("grad_norm"' in source or "optim_result.get('grad_norm'" in source, (
            "If using fwd_bwd_result.get('grad_norm'), must also check optim_result first. "
            "Tinker SDK returns grad_norm in optim_step(), not forward_backward()."
        )


def test_training_client_optim_step_propagates_metrics():
    """
    Verify that TinkerTrainingClient.optim_step() propagates metrics from
    the Tinker SDK response.

    The SDK's OptimStepResponse contains a metrics dict with loss/grad_norm.
    """
    training_py = Path("w8_rl/tinker/training.py")
    source = training_py.read_text()

    # Must check result.metrics in optim_step
    assert "result.metrics" in source, (
        "TinkerTrainingClient.optim_step must check result.metrics for loss/grad_norm"
    )

    # Must propagate those metrics
    assert "step_result.update" in source or "update(result.metrics)" in source, (
        "TinkerTrainingClient.optim_step must propagate metrics from SDK response"
    )


def test_forward_backward_extracts_loss_sum_key():
    """
    Verify that forward_backward() checks for 'loss:sum' key in metrics.

    Bug: Tinker SDK returns loss in metrics['loss:sum'], NOT metrics['loss'].
    Code that only checks 'loss' key will get 0.0.
    """
    training_py = Path("w8_rl/tinker/training.py")
    source = training_py.read_text()

    assert "loss:sum" in source, (
        "forward_backward must check for 'loss:sum' key in metrics. "
        "Tinker SDK returns loss as metrics['loss:sum'], not metrics['loss']."
    )


def test_optim_step_extracts_unclipped_grad_key():
    """
    Verify that optim_step() checks for 'unclipped_grad_l2:mean' key.

    Bug: Tinker SDK returns grad_norm in metrics['unclipped_grad_l2:mean'],
    NOT metrics['grad_norm']. Code that only checks 'grad_norm' will get 0.0.
    """
    training_py = Path("w8_rl/tinker/training.py")
    source = training_py.read_text()

    assert "unclipped_grad_l2" in source, (
        "optim_step must check for 'unclipped_grad_l2:mean' key in metrics. "
        "Tinker SDK returns grad_norm as metrics['unclipped_grad_l2:mean']."
    )


def test_adam_params_has_grad_clip_norm():
    """
    Verify that AdamParams includes grad_clip_norm.

    Bug: Tinker SDK only computes/reports grad_norm when grad_clip_norm is set.
    Without this, grad_norm will always be 0.0. Use a large value (1e12) to
    effectively disable clipping while still getting the metric.
    """
    training_py = Path("w8_rl/tinker/training.py")
    source = training_py.read_text()

    # Check AdamParams dataclass has grad_clip_norm
    assert "grad_clip_norm" in source, (
        "AdamParams must include grad_clip_norm field. "
        "Tinker SDK only reports grad_norm when grad_clip_norm is set."
    )

    # Check it's passed to tinker.types.AdamParams
    assert "grad_clip_norm=params.grad_clip_norm" in source, (
        "grad_clip_norm must be passed to tinker.types.AdamParams. "
        "Without this, Tinker SDK will not compute/report grad_norm."
    )


def test_training_script_has_rollout_timeout():
    """
    Verify that training script has configurable rollout timeout.

    Bug: Without timeouts, rollouts can hang indefinitely if Tinker API
    or environment steps get stuck. This blocks the entire training loop.
    """
    script = Path("scripts/train_design2code_tinker.py")
    source = script.read_text()

    assert "rollout_timeout" in source or "rollout-timeout" in source, (
        "Training script must have configurable rollout timeout. "
        "Without timeouts, training can hang indefinitely on stuck rollouts."
    )

    # Check asyncio.wait_for is used for timeouts
    assert "asyncio.wait_for" in source or "wait_for" in source, (
        "Training script must use asyncio.wait_for() to implement timeouts. "
        "This prevents hanging on slow/stuck async operations."
    )
