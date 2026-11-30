import sys
import tempfile
import unittest
from pathlib import Path

from core.models import EnvironmentState, PolicyDefinition
from policy_xpolicylab.src.access_service import PolicyAccessError, PolicyAccessService
from policy_xpolicylab.src.environment_manager import (
    EnvironmentError,
    EnvironmentManager,
    PolicyEnvironmentSpec,
)
from policy_xpolicylab.src.instance_manager import PolicyInstanceManager, PolicyLaunchSpec


class EnvironmentManagerTests(unittest.TestCase):
    def test_same_dependency_fingerprint_reuses_ready_environment(self):
        manager = EnvironmentManager()
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "requirements.lock"
            lock.write_text("agent==1\n", encoding="utf-8")
            spec = PolicyEnvironmentSpec(
                runtime_type="python",
                executable=sys.executable,
                working_dir=directory,
                dependency_lock_path=str(lock),
            )
            first = manager.register(spec)
            second = manager.register(spec)
            self.assertEqual(first.environment_id, second.environment_id)
            self.assertEqual(manager.prepare(first.environment_id).state, EnvironmentState.READY)

    def test_prepare_command_failure_is_recorded(self):
        manager = EnvironmentManager()
        environment = manager.register(
            PolicyEnvironmentSpec(
                runtime_type="venv",
                executable=sys.executable,
                prepare_command=(sys.executable, "-c", "raise SystemExit(7)"),
            )
        )
        failed = manager.prepare(environment.environment_id)
        self.assertEqual(failed.state, EnvironmentState.ERROR)
        self.assertEqual(failed.error["code"], "environment_prepare_failed")

    def test_missing_python_executable_is_rejected(self):
        manager = EnvironmentManager()
        with self.assertRaises(EnvironmentError):
            manager.register(PolicyEnvironmentSpec("python", "/does/not/exist/python"))


class EnvironmentBindingTests(unittest.TestCase):
    def test_policy_instance_requires_ready_environment_and_records_binding(self):
        manager = EnvironmentManager()
        instance_manager = PolicyInstanceManager(ready_probe=lambda instance: True)
        service = PolicyAccessService(
            instance_manager=instance_manager,
            environment_manager=manager,
        )
        try:
            environment = service.register_environment(
                PolicyEnvironmentSpec("python", sys.executable),
                prepare=True,
            )
            service.register_policy(
                PolicyDefinition("policy_env", "thin_smoke"),
                environment_spec=PolicyEnvironmentSpec("python", sys.executable),
            )
            # The second registration reuses the same environment and is ready.
            instance = service.start_instance(
                "policy_env",
                PolicyLaunchSpec(
                    ("python", "-c", "import time; time.sleep(30)"),
                    port=25199,
                    ready_timeout_s=1,
                ),
            )
            self.assertEqual(instance.environment_id, environment.environment_id)
        finally:
            service.close()

    def test_unprepared_environment_cannot_start_instance(self):
        service = PolicyAccessService(instance_manager=PolicyInstanceManager(ready_probe=lambda instance: True))
        environment = service.register_environment(PolicyEnvironmentSpec("python", sys.executable))
        service.register_policy(
            PolicyDefinition("policy_unready", "thin_smoke", environment_ref=environment.environment_id)
        )
        with self.assertRaises(PolicyAccessError):
            service.start_instance(
                "policy_unready",
                PolicyLaunchSpec((sys.executable, "-c", "pass"), port=25200, ready_timeout_s=0),
            )
        service.close()


if __name__ == "__main__":
    unittest.main()
