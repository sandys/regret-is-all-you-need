"""
SkyRL Generator implementations.

Provides trajectory generation for SkyRL training, managing Docker
container lifecycle and Android emulator sidecars.

Key components:
    - SWEBenchGenerator: Base generator class
    - SWEBenchGeneratorActor: Ray actor with env_lock resource control
    - GeneratorRegistry: Task-to-generator mapping with auto-discovery
    - init_ray_with_env_lock: Helper for sequential/parallel toggle
"""

from swe_rl.skyrl.generator.swebench_generator import (
    SWEBenchGenerator,
    TrajectoryResult,
    create_ray_generator_actor,
)

from swe_rl.skyrl.generator.ray_generator import (
    GeneratorConfig,
    GeneratorRegistry,
    SWEBenchGeneratorActor,
    create_generator_pool,
    init_ray_with_env_lock,
)

__all__ = [
    # Base generator
    "SWEBenchGenerator",
    "TrajectoryResult",
    "create_ray_generator_actor",
    # Ray generator with resource control
    "GeneratorConfig",
    "GeneratorRegistry",
    "SWEBenchGeneratorActor",
    "create_generator_pool",
    "init_ray_with_env_lock",
]
