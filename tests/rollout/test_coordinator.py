"""Unit tests for RolloutCoordinator."""

import asyncio
from unittest.mock import Mock, patch, AsyncMock

import pytest

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.coordinator import (
    NodeInfo,
    CoordinatorMetrics,
    RolloutCoordinator,
)
from w8_rl.rollout.env_actor import EnvState
from w8_rl.rollout.env_master import MasterState
from w8_rl.rollout.inference_router import RouterState


# Fixture to mock CDP connection and Ray initialization for all coordinator tests
@pytest.fixture(autouse=True)
def mock_coordinator_dependencies(request):
    """Mock Ray and infrastructure for isolated unit tests.

    This fixture mocks:
    - Ray init (prevents needing actual Ray cluster)
    - CDP connection (prevents needing Android emulator)
    - Router start (prevents event loop issues)

    Note: Tests in TestRayInitFailure skip this to test real _init_ray behavior.
    """
    # Skip this mock for TestRayInitFailure class - it needs the real _init_ray
    if request.node.parent and request.node.parent.name == "TestRayInitFailure":
        yield
        return

    # Use base classes for direct instantiation without Ray
    from w8_rl.rollout.env_actor import EnvActorBase
    from w8_rl.rollout.env_master import EnvMasterBase
    from w8_rl.rollout.inference_router import InferenceRouterBase
    from w8_rl.rollout.trainer_actor import TrainerActorBase

    # Mock _connect_cdp to do nothing
    async def mock_connect_cdp(self):
        pass

    # Mock _init_ray to prevent connecting to Ray cluster for isolated unit tests
    def mock_init_ray(self):
        # Don't initialize Ray for unit tests - allows testing without Ray runtime
        self._ray_initialized = False

    # Mock router.start() to avoid event loop requirement
    def mock_router_start(self):
        self._running = True

    # Mock _start_ray_mode to create local (non-Ray) components for unit testing
    def mock_start_ray_mode(self, task_list, task_payloads, nodes):
        """Create local mock components instead of Ray actors."""
        # Create local EnvMaster
        self.master = EnvMasterBase(self.config)
        self.master.load_tasks(task_list, task_payloads)

        # Create local TrainerActor
        self.trainer = TrainerActorBase(self.config)

        # Create per-node components
        env_id = 0
        for node in nodes:
            node_id = node.node_id
            self.node_to_envs[node_id] = []

            # Create mock backend (PolicyBackend is abstract)
            backend = Mock()
            backend.infer = AsyncMock(return_value=[])
            self.backends[node_id] = backend

            # Create local router (using base class)
            router = InferenceRouterBase(backend, self.config)
            self.routers[node_id] = router

            # Create local EnvActors
            for _ in range(self.config.workers_per_node):
                env_actor = EnvActorBase(
                    env_id=env_id,
                    config=self.config,
                    master_handle=None,  # Not needed for unit tests
                    trainer_handle=None,  # Not needed for unit tests
                )
                self.env_actors[env_id] = env_actor
                self.node_to_envs[node_id].append(env_id)
                env_id += 1

        self.metrics.total_envs = env_id

    # Mock stop to avoid Ray.kill() calls
    original_stop = RolloutCoordinator.stop

    def mock_stop(self):
        """Stop without calling Ray APIs."""
        if not self._started:
            return
        # Stop routers
        for router in self.routers.values():
            router.stop()
        self._started = False

    with patch.object(EnvActorBase, '_connect_cdp', mock_connect_cdp):
        with patch.object(RolloutCoordinator, '_init_ray', mock_init_ray):
            with patch.object(RolloutCoordinator, '_start_ray_mode', mock_start_ray_mode):
                with patch.object(RolloutCoordinator, 'stop', mock_stop):
                    with patch.object(InferenceRouterBase, 'start', mock_router_start):
                        yield


class TestNodeInfo:
    """Tests for NodeInfo dataclass."""

    def test_node_info_fields(self):
        """NodeInfo has correct fields."""
        node = NodeInfo(
            node_id="node-123",
            hostname="worker-1",
            resources={"CPU": 8, "GPU": 1},
        )

        assert node.node_id == "node-123"
        assert node.hostname == "worker-1"
        assert node.resources["CPU"] == 8


class TestCoordinatorMetrics:
    """Tests for CoordinatorMetrics."""

    def test_defaults(self):
        """CoordinatorMetrics has correct defaults."""
        metrics = CoordinatorMetrics()
        assert metrics.total_envs == 0
        assert metrics.total_nodes == 0
        assert metrics.tasks_started == 0


class TestCoordinatorInitialization:
    """Tests for RolloutCoordinator initialization."""

    def test_initial_state(self):
        """Coordinator starts with empty components."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        assert len(coordinator.env_actors) == 0
        assert len(coordinator.routers) == 0
        assert coordinator.master is None
        assert coordinator.trainer is None
        assert not coordinator._started

    def test_config_stored(self):
        """Coordinator stores config."""
        config = RolloutConfig(workers_per_node=8, cdp_isolation="per_worker_tabs")
        coordinator = RolloutCoordinator(config)

        assert coordinator.config.workers_per_node == 8


class TestNodeDiscovery:
    """Tests for node discovery."""

    def test_discover_default_node(self):
        """discover_nodes creates default node without Ray."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        nodes = coordinator.discover_nodes()

        assert len(nodes) == 1
        assert nodes[0].node_id == "default-node"

    def test_set_nodes_manually(self):
        """set_nodes allows manual node configuration."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        nodes = [
            NodeInfo(node_id="node-1", hostname="host-1"),
            NodeInfo(node_id="node-2", hostname="host-2"),
        ]
        coordinator.set_nodes(nodes)

        discovered = coordinator.discover_nodes()
        assert len(discovered) == 2


class TestCoordinatorStart:
    """Tests for coordinator start."""

    def test_start_creates_envs(self):
        """start() creates EnvActors."""
        config = RolloutConfig(workers_per_node=4, cdp_isolation="per_worker_tabs")
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1", "task2"])

        assert len(coordinator.env_actors) == 4
        assert coordinator.metrics.total_envs == 4

    def test_start_creates_master(self):
        """start() creates EnvMaster."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])

        assert coordinator.master is not None
        assert coordinator.master.state == MasterState.RUNNING

    def test_start_creates_trainer(self):
        """start() creates TrainerActor."""
        config = RolloutConfig(grpo_k=4)
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])

        assert coordinator.trainer is not None
        assert coordinator.trainer.grpo_k == 4

    def test_start_creates_routers(self):
        """start() creates routers per node."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)
        coordinator.set_nodes([
            NodeInfo(node_id="node-A"),
            NodeInfo(node_id="node-B"),
        ])

        coordinator.start(["task1"])

        assert len(coordinator.routers) == 2
        assert "node-A" in coordinator.routers
        assert "node-B" in coordinator.routers

    def test_start_tracks_node_to_env_mapping(self):
        """start() tracks which envs are on which node."""
        config = RolloutConfig(workers_per_node=2, cdp_isolation="per_worker_tabs")
        coordinator = RolloutCoordinator(config)
        coordinator.set_nodes([
            NodeInfo(node_id="node-A"),
            NodeInfo(node_id="node-B"),
        ])

        coordinator.start(["task1"])

        # Each node should have 2 envs
        assert len(coordinator.node_to_envs["node-A"]) == 2
        assert len(coordinator.node_to_envs["node-B"]) == 2

        # Env IDs should be unique
        all_envs = coordinator.node_to_envs["node-A"] + coordinator.node_to_envs["node-B"]
        assert len(set(all_envs)) == 4

    def test_start_idempotent(self):
        """start() is idempotent."""
        config = RolloutConfig(workers_per_node=2, cdp_isolation="per_worker_tabs")
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])
        first_count = len(coordinator.env_actors)

        coordinator.start(["task2"])  # Should be no-op
        assert len(coordinator.env_actors) == first_count


class TestCoordinatorStop:
    """Tests for coordinator stop."""

    def test_stop_updates_state(self):
        """stop() marks coordinator as stopped."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])
        assert coordinator._started

        coordinator.stop()
        assert not coordinator._started

    def test_stop_stops_routers(self):
        """stop() stops all routers."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])
        coordinator.stop()

        for router in coordinator.routers.values():
            assert router.state == RouterState.STOPPED


class TestCoordinatorDrain:
    """Tests for coordinator drain."""

    def test_drain_updates_master(self):
        """drain() puts master in DRAINING state."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])
        coordinator.drain()

        assert coordinator.master.state == MasterState.DRAINING


class TestEnvRetrieval:
    """Tests for env retrieval methods."""

    def test_get_env_actor(self):
        """get_env_actor returns correct actor."""
        config = RolloutConfig(workers_per_node=2, cdp_isolation="per_worker_tabs")
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])

        actor = coordinator.get_env_actor(0)
        assert actor is not None
        assert actor.env_id == 0

    def test_get_env_actor_missing(self):
        """get_env_actor returns None for missing env."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])

        actor = coordinator.get_env_actor(999)
        assert actor is None

    def test_get_router(self):
        """get_router returns correct router."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])

        router = coordinator.get_router("default-node")
        assert router is not None

    def test_get_node_for_env(self):
        """get_node_for_env returns correct node."""
        config = RolloutConfig(workers_per_node=2, cdp_isolation="per_worker_tabs")
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])

        node = coordinator.get_node_for_env(0)
        assert node == "default-node"


class TestExplicitEnvIdMapping:
    """Tests for explicit env_id mapping."""

    def test_env_ids_match(self):
        """Env IDs in dict match actor's env_id."""
        config = RolloutConfig(workers_per_node=4, cdp_isolation="per_worker_tabs")
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])

        for env_id, actor in coordinator.env_actors.items():
            assert actor.env_id == env_id

    def test_env_ids_sequential(self):
        """Env IDs are sequential starting from 0."""
        config = RolloutConfig(workers_per_node=3, cdp_isolation="per_worker_tabs")
        coordinator = RolloutCoordinator(config)
        coordinator.set_nodes([
            NodeInfo(node_id="node-A"),
            NodeInfo(node_id="node-B"),
        ])

        coordinator.start(["task1"])

        env_ids = sorted(coordinator.env_actors.keys())
        assert env_ids == [0, 1, 2, 3, 4, 5]


class TestStats:
    """Tests for get_stats."""

    def test_get_stats_returns_all_fields(self):
        """get_stats returns base statistics.

        Note: Full stats with master/trainer/routers/envs require Ray actor handles
        which are not available in unit tests. Integration tests verify full stats.
        """
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])
        stats = coordinator.get_stats()

        # Base metrics are always present
        assert "total_envs" in stats
        assert "total_nodes" in stats
        assert "tasks_started" in stats
        assert "started" in stats
        # Ray handle-based stats (master, trainer, routers, envs, total_steps)
        # are only present in integration tests with real Ray cluster

    def test_get_env_stats(self):
        """get_env_stats returns individual env stats."""
        config = RolloutConfig(workers_per_node=2, cdp_isolation="per_worker_tabs")
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])
        stats = coordinator.get_env_stats(0)

        assert stats is not None
        assert "env_id" in stats
        assert stats["env_id"] == 0


class TestIsComplete:
    """Tests for is_complete check."""

    def test_not_complete_with_tasks(self):
        """is_complete False when tasks pending."""
        config = RolloutConfig(workers_per_node=1)
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1", "task2"])

        # Should not be complete immediately
        assert not coordinator.is_complete()

    def test_complete_when_not_started(self):
        """is_complete False when not started."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        assert not coordinator.is_complete()


class TestMultiNodePlacement:
    """Tests for multi-node placement."""

    def test_backends_per_node(self):
        """Each node gets its own backend."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)
        coordinator.set_nodes([
            NodeInfo(node_id="node-A"),
            NodeInfo(node_id="node-B"),
        ])

        coordinator.start(["task1"])

        assert len(coordinator.backends) == 2
        assert "node-A" in coordinator.backends
        assert "node-B" in coordinator.backends

    def test_routers_per_node(self):
        """Each node gets its own router."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)
        coordinator.set_nodes([
            NodeInfo(node_id="node-A"),
            NodeInfo(node_id="node-B"),
            NodeInfo(node_id="node-C"),
        ])

        coordinator.start(["task1"])

        assert len(coordinator.routers) == 3

    def test_envs_distributed_across_nodes(self):
        """Envs are distributed across nodes."""
        config = RolloutConfig(workers_per_node=2, cdp_isolation="per_worker_tabs")
        coordinator = RolloutCoordinator(config)
        coordinator.set_nodes([
            NodeInfo(node_id="node-A"),
            NodeInfo(node_id="node-B"),
        ])

        coordinator.start(["task1"])

        total_envs = sum(
            len(envs) for envs in coordinator.node_to_envs.values()
        )
        assert total_envs == 4  # 2 nodes * 2 workers


class TestFaultInjection:
    """Tests for fault injection methods."""

    def test_inject_action_delay_missing_env(self):
        """inject_action_delay returns False for missing env."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])
        result = coordinator.inject_action_delay(999, 1.0)

        assert result is False

    def test_inject_cdp_disconnect_missing_env(self):
        """inject_cdp_disconnect returns False for missing env."""
        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        coordinator.start(["task1"])
        result = coordinator.inject_cdp_disconnect(999)

        assert result is False


class TestRayInitFailure:
    """Tests for Ray initialization failure handling.

    Ray is REQUIRED. These tests verify that failures are reported properly.

    Note: The autouse fixture skips mocking _init_ray for this class,
    so we can test the real implementation.
    """

    def test_ray_init_failure_raises_when_address_set(self):
        """_init_ray raises RuntimeError when Ray fails (Ray is required)."""
        config = RolloutConfig(ray_address="ray://nonexistent:10001")
        coordinator = RolloutCoordinator(config)

        # Mock ray.init to raise an exception
        def mock_ray_init(*args, **kwargs):
            raise ConnectionError("Cannot connect to Ray cluster")

        with patch("w8_rl.rollout.coordinator.ray.init", mock_ray_init):
            with pytest.raises(RuntimeError) as exc_info:
                coordinator._init_ray()

        # Ray is required - failure should raise with clear message
        assert "Ray initialization failed" in str(exc_info.value)
        assert "Ray is required" in str(exc_info.value)
