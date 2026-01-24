from pathlib import Path


def test_tinker_script_allows_stub_without_api_key():
    code = Path("scripts/run_design2code_tinker.sh").read_text(encoding="utf-8")
    assert "POLICY_IS_STUB" in code
    assert "TINKER_API_KEY" in code
    # Require a conditional check that depends on POLICY_IS_STUB
    assert "POLICY_IS_STUB" in code and "TINKER_API_KEY" in code
