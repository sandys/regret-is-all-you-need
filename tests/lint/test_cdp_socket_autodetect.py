from pathlib import Path


def test_cdp_bridge_autodetects_devtools_socket():
    content = Path("android_world/docker_setup/s6/cdp-bridge/run").read_text()

    assert "detect_cdp_socket" in content, "cdp-bridge should include socket autodetect helper"
    assert "/proc/net/unix" in content, "cdp-bridge should scan /proc/net/unix for sockets"
    assert "devtools" in content, "cdp-bridge should search for devtools sockets"
    assert "DevTools socket detected" in content, "cdp-bridge should log detected socket"
