from pathlib import Path


def test_install_apks_requires_wootzapp_when_configured():
    content = Path("android_world/docker_setup/s6/install-apks/run").read_text()

    assert "BROWSER=${BROWSER" in content, "install-apks should read BROWSER env"
    assert "com.wootzapp.web" in content, "install-apks must validate WootzApp package"
    assert "install-apks-failed" in content, "install-apks should emit a failure marker"
    assert "REQUIRE_WOOTZAPP" in content, "install-apks should gate requirements by browser"


def test_cdp_bridge_fails_fast_on_apk_install_failure():
    content = Path("android_world/docker_setup/s6/cdp-bridge/run").read_text()

    assert "install-apks-failed" in content, "cdp-bridge should detect APK failure marker"
    assert "wait_for_apk_install || exit 1" in content, "cdp-bridge should fail fast on APK errors"
