"""
Unit tests for environment reset utilities.

Tests userspace reboot, CDP reconnect, and fallback mechanisms.
"""

import asyncio
import os
import time
from unittest.mock import AsyncMock, Mock, patch

import pytest

from w8_rl.rollout.env_reset import (
    ResetMetrics,
    CDPReconnectFailed,
    UserspaceRebootFailed,
    adb_shell,
    adb_is_online,
    userspace_reboot,
    app_reset,
    start_browser,
    reconnect_cdp,
    reset_environment,
    EnvironmentResetter,
)


class TestResetMetrics:
    """Tests for ResetMetrics dataclass."""

    def test_reset_metrics_defaults(self):
        """ResetMetrics has correct defaults."""
        metrics = ResetMetrics()
        assert metrics.reset_time_ms == 0
        assert metrics.cdp_reconnect_attempts == 0
        assert metrics.userspace_reboot_success is False
        assert metrics.app_reset_fallback is False

    def test_reset_metrics_custom_values(self):
        """ResetMetrics accepts custom values."""
        metrics = ResetMetrics(
            reset_time_ms=5000,
            cdp_reconnect_attempts=3,
            userspace_reboot_success=True,
            app_reset_fallback=False,
        )
        assert metrics.reset_time_ms == 5000
        assert metrics.cdp_reconnect_attempts == 3
        assert metrics.userspace_reboot_success is True


class TestAdbShell:
    """Tests for adb_shell function."""

    @pytest.mark.asyncio
    async def test_adb_shell_success(self):
        """adb_shell returns output on success."""
        with patch("asyncio.create_subprocess_shell") as mock_create:
            mock_proc = AsyncMock()
            mock_proc.communicate = AsyncMock(return_value=(b"hello\n", b""))
            mock_proc.returncode = 0
            mock_create.return_value = mock_proc

            result = await adb_shell("localhost:5555", "echo hello")
            assert result == "hello"

    @pytest.mark.asyncio
    async def test_adb_shell_failure(self):
        """adb_shell raises on command failure."""
        with patch("asyncio.create_subprocess_shell") as mock_create:
            mock_proc = AsyncMock()
            mock_proc.communicate = AsyncMock(return_value=(b"", b"error"))
            mock_proc.returncode = 1
            mock_create.return_value = mock_proc

            with pytest.raises(RuntimeError, match="ADB command failed"):
                await adb_shell("localhost:5555", "invalid")

    @pytest.mark.asyncio
    async def test_adb_shell_timeout(self):
        """adb_shell raises TimeoutError on timeout."""
        with patch("asyncio.create_subprocess_shell") as mock_create:
            mock_proc = AsyncMock()

            async def slow_communicate():
                await asyncio.sleep(10)
                return (b"", b"")

            mock_proc.communicate = slow_communicate
            mock_proc.kill = Mock()
            mock_create.return_value = mock_proc

            with pytest.raises(asyncio.TimeoutError):
                await adb_shell("localhost:5555", "sleep 100", timeout_s=0.1)


class TestAdbIsOnline:
    """Tests for adb_is_online function."""

    @pytest.mark.asyncio
    async def test_adb_is_online_success(self):
        """adb_is_online returns True when device is ready."""
        with patch("asyncio.create_subprocess_shell") as mock_create:
            mock_proc = AsyncMock()
            mock_proc.communicate = AsyncMock(return_value=(b"device\n", b""))
            mock_proc.returncode = 0
            mock_create.return_value = mock_proc

            with patch(
                "w8_rl.rollout.env_reset.adb_shell",
                new_callable=AsyncMock,
                return_value="ok",
            ):
                result = await adb_is_online("localhost:5555")
                assert result is True

    @pytest.mark.asyncio
    async def test_adb_is_online_not_device(self):
        """adb_is_online returns False when state is not 'device'."""
        with patch("asyncio.create_subprocess_shell") as mock_create:
            mock_proc = AsyncMock()
            mock_proc.communicate = AsyncMock(return_value=(b"offline\n", b""))
            mock_proc.returncode = 0
            mock_create.return_value = mock_proc

            result = await adb_is_online("localhost:5555")
            assert result is False

    @pytest.mark.asyncio
    async def test_adb_is_online_timeout(self):
        """adb_is_online returns False on timeout."""
        with patch("asyncio.create_subprocess_shell") as mock_create:
            async def slow_communicate():
                await asyncio.sleep(10)
                return (b"", b"")

            mock_proc = AsyncMock()
            mock_proc.communicate = slow_communicate
            mock_create.return_value = mock_proc

            result = await adb_is_online("localhost:5555", timeout_s=0.1)
            assert result is False


class TestUserspaceReboot:
    """Tests for userspace_reboot function."""

    @pytest.mark.asyncio
    async def test_userspace_reboot_success(self):
        """userspace_reboot returns True on success."""
        call_count = 0

        async def mock_is_online(host, timeout_s=5.0):
            nonlocal call_count
            call_count += 1
            # Simulate device coming online after 2 checks
            return call_count >= 2

        with patch("asyncio.create_subprocess_shell") as mock_create:
            mock_proc = AsyncMock()
            mock_proc.communicate = AsyncMock(return_value=(b"", b""))
            mock_create.return_value = mock_proc

            with patch(
                "w8_rl.rollout.env_reset.adb_is_online",
                side_effect=mock_is_online,
            ):
                success, metrics = await userspace_reboot(
                    "localhost:5555",
                    timeout_s=10.0,
                    poll_interval_s=0.1,
                )

                assert success is True
                assert metrics.userspace_reboot_success is True
                assert metrics.reset_time_ms > 0

    @pytest.mark.asyncio
    async def test_userspace_reboot_timeout(self):
        """userspace_reboot returns False on timeout."""
        with patch("asyncio.create_subprocess_shell") as mock_create:
            mock_proc = AsyncMock()
            mock_proc.communicate = AsyncMock(return_value=(b"", b""))
            mock_create.return_value = mock_proc

            with patch(
                "w8_rl.rollout.env_reset.adb_is_online",
                new_callable=AsyncMock,
                return_value=False,  # Never comes online
            ):
                success, metrics = await userspace_reboot(
                    "localhost:5555",
                    timeout_s=0.5,
                    poll_interval_s=0.1,
                )

                assert success is False
                assert metrics.userspace_reboot_success is False

    @pytest.mark.asyncio
    async def test_userspace_reboot_returns_bool_not_exception(self):
        """userspace_reboot returns False (not exception) on failure."""
        with patch("asyncio.create_subprocess_shell") as mock_create:
            mock_proc = AsyncMock()
            mock_proc.communicate = AsyncMock(side_effect=Exception("ADB error"))
            mock_create.return_value = mock_proc

            # Should not raise, should return False
            success, metrics = await userspace_reboot(
                "localhost:5555",
                timeout_s=0.5,
            )

            assert success is False
            assert metrics.reset_time_ms > 0

    @pytest.mark.asyncio
    async def test_userspace_reboot_metrics_recorded(self):
        """userspace_reboot records metrics correctly."""
        with patch("asyncio.create_subprocess_shell") as mock_create:
            mock_proc = AsyncMock()
            mock_proc.communicate = AsyncMock(return_value=(b"", b""))
            mock_create.return_value = mock_proc

            with patch(
                "w8_rl.rollout.env_reset.adb_is_online",
                new_callable=AsyncMock,
                return_value=True,
            ):
                success, metrics = await userspace_reboot(
                    "localhost:5555",
                    timeout_s=30.0,
                    poll_interval_s=0.1,
                )

                assert isinstance(metrics.reset_time_ms, int)
                assert metrics.reset_time_ms >= 0


class TestAppReset:
    """Tests for app_reset fallback function."""

    @pytest.mark.asyncio
    async def test_app_reset_success(self):
        """app_reset returns True on success."""
        with patch(
            "w8_rl.rollout.env_reset.adb_shell",
            new_callable=AsyncMock,
            return_value="Success",
        ):
            success, metrics = await app_reset("localhost:5555")

            assert success is True
            assert metrics.app_reset_fallback is True
            assert metrics.reset_time_ms > 0

    @pytest.mark.asyncio
    async def test_app_reset_failure(self):
        """app_reset returns False on failure."""
        with patch(
            "w8_rl.rollout.env_reset.adb_shell",
            new_callable=AsyncMock,
            side_effect=RuntimeError("pm clear failed"),
        ):
            success, metrics = await app_reset("localhost:5555")

            assert success is False
            assert metrics.app_reset_fallback is True

    @pytest.mark.asyncio
    async def test_app_reset_custom_package(self):
        """app_reset uses custom package name."""
        calls = []

        async def mock_adb_shell(host, cmd, timeout_s=30.0):
            calls.append(cmd)
            return "Success"

        with patch(
            "w8_rl.rollout.env_reset.adb_shell",
            side_effect=mock_adb_shell,
        ):
            await app_reset("localhost:5555", package="com.custom.browser")

            assert any("com.custom.browser" in call for call in calls)


class TestReconnectCdp:
    """Tests for reconnect_cdp function."""

    @pytest.mark.asyncio
    async def test_reconnect_cdp_success_first_try(self):
        """reconnect_cdp succeeds on first attempt."""
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value={"Browser": "WootzApp"})

        with patch("aiohttp.ClientSession") as mock_session_class:
            mock_session = AsyncMock()
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=None)
            mock_session.get = AsyncMock()
            mock_session.get.return_value.__aenter__ = AsyncMock(
                return_value=mock_response
            )
            mock_session.get.return_value.__aexit__ = AsyncMock(return_value=None)
            mock_session_class.return_value = mock_session

            success, metrics = await reconnect_cdp("localhost", 9224, max_retries=10)

            assert success is True
            assert metrics.cdp_reconnect_attempts == 1

    @pytest.mark.asyncio
    async def test_reconnect_cdp_success_after_retries(self):
        """reconnect_cdp succeeds after several retries."""
        call_count = 0

        async def mock_get(*args, **kwargs):
            nonlocal call_count
            call_count += 1

            mock_response = AsyncMock()
            if call_count < 3:
                raise ConnectionError("Connection refused")
            mock_response.status = 200
            mock_response.json = AsyncMock(return_value={"Browser": "WootzApp"})

            cm = AsyncMock()
            cm.__aenter__ = AsyncMock(return_value=mock_response)
            cm.__aexit__ = AsyncMock(return_value=None)
            return cm

        with patch("aiohttp.ClientSession") as mock_session_class:
            mock_session = AsyncMock()
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=None)
            mock_session.get = mock_get
            mock_session_class.return_value = mock_session

            success, metrics = await reconnect_cdp(
                "localhost", 9224, max_retries=10, base_delay_s=0.01
            )

            assert success is True
            assert metrics.cdp_reconnect_attempts == 3

    @pytest.mark.asyncio
    async def test_reconnect_cdp_failure_max_retries(self):
        """reconnect_cdp fails after max retries."""
        async def mock_get(*args, **kwargs):
            raise ConnectionError("Connection refused")

        with patch("aiohttp.ClientSession") as mock_session_class:
            mock_session = AsyncMock()
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=None)
            mock_session.get = mock_get
            mock_session_class.return_value = mock_session

            success, metrics = await reconnect_cdp(
                "localhost", 9224, max_retries=3, base_delay_s=0.01
            )

            assert success is False
            assert metrics.cdp_reconnect_attempts == 3

    @pytest.mark.asyncio
    async def test_reconnect_cdp_backoff(self):
        """reconnect_cdp uses exponential backoff."""
        call_times = []

        async def mock_get(*args, **kwargs):
            call_times.append(time.monotonic())
            raise ConnectionError("Connection refused")

        with patch("aiohttp.ClientSession") as mock_session_class:
            mock_session = AsyncMock()
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=None)
            mock_session.get = mock_get
            mock_session_class.return_value = mock_session

            await reconnect_cdp(
                "localhost", 9224, max_retries=4, base_delay_s=0.1
            )

            # Calculate gaps between calls
            gaps = [
                call_times[i + 1] - call_times[i]
                for i in range(len(call_times) - 1)
            ]

            # Verify backoff: each gap should be roughly 2x the previous
            # (with some tolerance for timing variance)
            for i in range(1, len(gaps)):
                # Gap should increase (exponential backoff)
                assert gaps[i] >= gaps[i - 1] * 1.5, (
                    f"Backoff not increasing: gap[{i}]={gaps[i]:.3f}s, "
                    f"gap[{i-1}]={gaps[i-1]:.3f}s"
                )


class TestResetEnvironment:
    """Tests for reset_environment full reset flow."""

    @pytest.mark.asyncio
    async def test_reset_environment_userspace_reboot_success(self):
        """reset_environment succeeds with userspace reboot."""
        with patch(
            "w8_rl.rollout.env_reset.userspace_reboot",
            new_callable=AsyncMock,
            return_value=(True, ResetMetrics(userspace_reboot_success=True)),
        ):
            with patch(
                "w8_rl.rollout.env_reset.start_browser",
                new_callable=AsyncMock,
                return_value=True,
            ):
                with patch(
                    "w8_rl.rollout.env_reset.reconnect_cdp",
                    new_callable=AsyncMock,
                    return_value=(True, ResetMetrics(cdp_reconnect_attempts=1)),
                ):
                    success, metrics = await reset_environment(
                        adb_host="localhost:5555",
                        cdp_host="localhost",
                        cdp_port=9224,
                    )

                    assert success is True
                    assert metrics.userspace_reboot_success is True
                    assert metrics.app_reset_fallback is False

    @pytest.mark.asyncio
    async def test_reset_environment_fallback_to_app_reset(self):
        """reset_environment falls back to app_reset when userspace reboot fails."""
        with patch(
            "w8_rl.rollout.env_reset.userspace_reboot",
            new_callable=AsyncMock,
            return_value=(False, ResetMetrics()),  # Userspace reboot fails
        ):
            with patch(
                "w8_rl.rollout.env_reset.app_reset",
                new_callable=AsyncMock,
                return_value=(True, ResetMetrics(app_reset_fallback=True)),
            ):
                with patch(
                    "w8_rl.rollout.env_reset.start_browser",
                    new_callable=AsyncMock,
                    return_value=True,
                ):
                    with patch(
                        "w8_rl.rollout.env_reset.reconnect_cdp",
                        new_callable=AsyncMock,
                        return_value=(True, ResetMetrics()),
                    ):
                        success, metrics = await reset_environment(
                            adb_host="localhost:5555",
                            cdp_host="localhost",
                            cdp_port=9224,
                        )

                        assert success is True
                        assert metrics.app_reset_fallback is True

    @pytest.mark.asyncio
    async def test_reset_environment_cdp_failure(self):
        """reset_environment fails when CDP reconnect fails."""
        with patch(
            "w8_rl.rollout.env_reset.userspace_reboot",
            new_callable=AsyncMock,
            return_value=(True, ResetMetrics()),
        ):
            with patch(
                "w8_rl.rollout.env_reset.start_browser",
                new_callable=AsyncMock,
                return_value=True,
            ):
                with patch(
                    "w8_rl.rollout.env_reset.reconnect_cdp",
                    new_callable=AsyncMock,
                    return_value=(False, ResetMetrics(cdp_reconnect_attempts=10)),
                ):
                    success, metrics = await reset_environment(
                        adb_host="localhost:5555",
                        cdp_host="localhost",
                        cdp_port=9224,
                    )

                    assert success is False
                    assert metrics.cdp_reconnect_attempts == 10


class TestEnvironmentResetter:
    """Tests for EnvironmentResetter class."""

    @pytest.mark.asyncio
    async def test_resetter_tracks_stats(self):
        """EnvironmentResetter accumulates statistics."""
        with patch(
            "w8_rl.rollout.env_reset.reset_environment",
            new_callable=AsyncMock,
            return_value=(
                True,
                ResetMetrics(
                    reset_time_ms=5000,
                    cdp_reconnect_attempts=2,
                    userspace_reboot_success=True,
                ),
            ),
        ):
            resetter = EnvironmentResetter(
                adb_host="localhost:5555",
                cdp_host="localhost",
                cdp_port=9224,
            )

            # Perform two resets
            await resetter.reset()
            await resetter.reset()

            stats = resetter.get_stats()

            assert stats["total_resets"] == 2
            assert stats["successful_resets"] == 2
            assert stats["failed_resets"] == 0
            assert stats["total_reset_time_ms"] == 10000
            assert stats["avg_reset_time_ms"] == 5000
            assert stats["userspace_reboot_count"] == 2

    @pytest.mark.asyncio
    async def test_resetter_tracks_failures(self):
        """EnvironmentResetter tracks failed resets."""
        with patch(
            "w8_rl.rollout.env_reset.reset_environment",
            new_callable=AsyncMock,
            return_value=(False, ResetMetrics(reset_time_ms=3000)),
        ):
            resetter = EnvironmentResetter(
                adb_host="localhost:5555",
                cdp_host="localhost",
                cdp_port=9224,
            )

            await resetter.reset()

            stats = resetter.get_stats()

            assert stats["total_resets"] == 1
            assert stats["successful_resets"] == 0
            assert stats["failed_resets"] == 1

    @pytest.mark.asyncio
    async def test_resetter_tracks_fallbacks(self):
        """EnvironmentResetter tracks app reset fallbacks."""
        with patch(
            "w8_rl.rollout.env_reset.reset_environment",
            new_callable=AsyncMock,
            return_value=(
                True,
                ResetMetrics(
                    reset_time_ms=2000,
                    app_reset_fallback=True,
                ),
            ),
        ):
            resetter = EnvironmentResetter(
                adb_host="localhost:5555",
                cdp_host="localhost",
                cdp_port=9224,
            )

            await resetter.reset()

            stats = resetter.get_stats()

            assert stats["app_reset_fallback_count"] == 1
            assert stats["userspace_reboot_count"] == 0


# Integration tests (require real emulator)
class TestIntegration:
    """Integration tests that require real emulator."""

    @pytest.mark.integration
    @pytest.mark.requires_emulator
    @pytest.mark.skipif(
        os.environ.get("W8_RL_RUN_EMULATOR_TESTS") != "1",
        reason="requires emulator (set W8_RL_RUN_EMULATOR_TESTS=1 to enable)",
    )
    @pytest.mark.asyncio
    async def test_userspace_reboot_timing(self):
        """Userspace reboot completes within 15s."""
        adb_host = "localhost:5555"

        start = time.monotonic()
        success, metrics = await userspace_reboot(adb_host, timeout_s=30.0)
        elapsed = time.monotonic() - start

        assert success is True
        assert elapsed <= 15.0, f"Reboot took {elapsed:.1f}s, expected <= 15s"
        assert metrics.reset_time_ms <= 15000

    @pytest.mark.integration
    @pytest.mark.requires_emulator
    @pytest.mark.skipif(
        os.environ.get("W8_RL_RUN_EMULATOR_TESTS") != "1",
        reason="requires emulator (set W8_RL_RUN_EMULATOR_TESTS=1 to enable)",
    )
    @pytest.mark.asyncio
    async def test_cdp_reconnect_after_reboot(self):
        """CDP reconnects successfully after userspace reboot."""
        adb_host = "localhost:5555"
        cdp_host = "localhost"
        cdp_port = 9224

        # Reboot
        success, _ = await userspace_reboot(adb_host)
        assert success is True

        # Start browser
        browser_started = await start_browser(adb_host)
        assert browser_started is True

        # Reconnect CDP
        success, metrics = await reconnect_cdp(
            cdp_host, cdp_port, max_retries=10
        )

        assert success is True
        assert metrics.cdp_reconnect_attempts <= 10
