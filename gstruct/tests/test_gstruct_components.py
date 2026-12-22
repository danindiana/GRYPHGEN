"""Offline unit tests for SYMORG Scheduler, SYMORQ ResourceManager, SYMAUG DeploymentManager, config, and GPU utils."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from SYMAUG.scripts.deployment import DeploymentManager
from SYMORG.scheduling import Scheduler, TaskPriority, TaskState
from SYMORQ.resource_management import ResourceManager
from config.settings import get_default_config, load_config, save_config
from utils.gpu_utils import format_gpu_memory, get_optimal_batch_size


class TestScheduler:
    @pytest.mark.asyncio
    async def test_cycle_and_self_dependency_rejected(self):
        sched = Scheduler(get_default_config())
        await sched.initialize()

        r_self = await sched.submit_task("t_self", "Self", {"cpu": 1}, dependencies=["t_self"])
        assert r_self["success"] is False

        assert (await sched.submit_task("a", "A", {"cpu": 1}, dependencies=["b"]))["success"]
        r_cycle = await sched.submit_task("b", "B", {"cpu": 1}, dependencies=["a"])
        assert r_cycle["success"] is False
        assert "cycle" in r_cycle["error"].lower()

    @pytest.mark.asyncio
    async def test_missing_dependency_blocks_scheduling(self):
        sched = Scheduler(get_default_config())
        await sched.initialize()

        await sched.submit_task("child", "Child", {"cpu": 1}, dependencies=["missing_parent"])
        schedulable = await sched._get_schedulable_tasks()
        assert "child" not in schedulable

        await sched.submit_task("missing_parent", "Parent", {"cpu": 1})
        sched.tasks["missing_parent"].state = TaskState.COMPLETED
        schedulable = await sched._get_schedulable_tasks()
        assert "child" in schedulable

    @pytest.mark.asyncio
    async def test_prioritization_and_dot_escaping(self):
        sched = Scheduler(get_default_config())
        await sched.initialize()

        await sched.submit_task("low", 'Low "quoted"', {"cpu": 1}, priority=TaskPriority.LOW, estimated_duration=10)
        await sched.submit_task("crit", "Critical", {"cpu": 1}, priority=TaskPriority.CRITICAL, estimated_duration=100)
        order = await sched._prioritize_tasks(["low", "crit"])
        assert order == ["crit", "low"]

        dot = sched.generate_rag_visualization()
        assert 'Low \\"quoted\\"' in dot


class TestResourceManager:
    @pytest.mark.asyncio
    async def test_allocate_deallocate_and_validation(self):
        rm = ResourceManager(get_default_config())
        await rm.initialize()

        # Negative / zero rejected
        bad = await rm.allocate_resources("t_bad", {"cpu": -2.0})
        assert bad["success"] is False

        # Valid allocation
        ok = await rm.allocate_resources("t1", {"cpu": 1.0})
        assert ok["success"] is True

        # Duplicate task allocation rejected (no leak)
        dup = await rm.allocate_resources("t1", {"cpu": 1.0})
        assert dup["success"] is False

        # Deallocate restores capacity
        de = await rm.deallocate_resources("t1")
        assert de["success"] is True
        assert rm.resources["cpu"].allocated == 0.0

    @pytest.mark.asyncio
    async def test_reserve_and_release(self):
        rm = ResourceManager(get_default_config())
        await rm.initialize()

        res = await rm.reserve_resources("t_res", {"cpu": 1.0})
        assert res["success"] is True
        assert rm.resources["cpu"].reserved == 1.0

        rel = await rm.release_reservation("t_res")
        assert rel["success"] is True
        assert rm.resources["cpu"].reserved == 0.0


class TestDeploymentManager:
    @pytest.mark.asyncio
    async def test_replica_validation_and_mocked_deploy(self):
        dm = DeploymentManager(get_default_config())
        fake_container = MagicMock()
        fake_container.id = "cid-1"
        fake_docker = MagicMock()
        fake_docker.containers.run.return_value = fake_container
        dm.docker_client = fake_docker

        bad_deploy = await dm.deploy_service("svc1", "nginx:latest", replicas=0)
        assert bad_deploy["success"] is False

        ok = await dm.deploy_service("svc1", "nginx:latest", replicas=1)
        assert ok["success"] is True

        bad_scale = await dm.scale_service("svc1", replicas=-1)
        assert bad_scale["success"] is False


class TestSettingsAndGpuUtils:
    def test_load_and_save_yaml_config(self, tmp_path):
        cfg_file = tmp_path / "cfg.yml"
        data_dir = tmp_path / "data"
        logs_dir = tmp_path / "logs"
        cache_dir = tmp_path / "cache"
        save_config(
            {
                "app_name": "GRYPHGEN-Test",
                "data_dir": str(data_dir),
                "logs_dir": str(logs_dir),
                "cache_dir": str(cache_dir),
                "llm": {"provider": "anthropic", "model": "claude-sonnet-4-6"},
            },
            str(cfg_file),
        )
        assert (os.stat(cfg_file).st_mode & 0o777) == 0o600
        loaded = load_config(str(cfg_file))
        assert loaded["app_name"] == "GRYPHGEN-Test"
        assert loaded["llm"]["provider"] == "anthropic"
        assert data_dir.is_dir()

    def test_gpu_utils_guards(self):
        assert format_gpu_memory(1024 * 1024) == "1.0 MB"
        assert get_optimal_batch_size(100.0, 1000.0, safety_margin=0.8) == 8
        with pytest.raises(ValueError):
            get_optimal_batch_size(0.0, 1000.0)
