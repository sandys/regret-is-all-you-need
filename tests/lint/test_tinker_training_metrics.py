"""Lint: Ensure training script extracts loss/grad_norm from correct source."""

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
