"""Run the real shell dispatch in a private fixture; signals/startups are intercepted."""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[2]
CONSOLE = PROJECT / "console/start.sh"
SAM3 = PROJECT / "console/policy_xpolicylab/model_api/start.sh"
BASH = shutil.which("bash") or ("C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else None)
if os.name == "nt" and Path("C:/Program Files/Git/bin/bash.exe").exists():
    BASH = "C:/Program Files/Git/bin/bash.exe"


class PidProbeTests(unittest.TestCase):
    def probe(self, path, error=None, value="123"):
        code = path.read_text().split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        output = io.StringIO()
        with patch.object(sys, "argv", ["-", "example-service", value]), \
                patch("os.kill", side_effect=error) as kill, contextlib.redirect_stderr(output):
            try:
                exec(compile(code, str(path), "exec"), {})
                result = 0
            except SystemExit as exc:
                result = exc.code
        return result, output.getvalue(), kill.call_count

    def test_kernel_permission_error_is_not_absence(self):
        for path in (CONSOLE, SAM3):
            with self.subTest(script=path.name):
                code, message, calls = self.probe(path, PermissionError())
                self.assertEqual(code, 1)
                self.assertIn("example-service", message)
                self.assertIn("PID 123", message)
                self.assertIn("retained", message)
                self.assertEqual(calls, 1)

    def test_absent_and_signalable_are_distinct(self):
        for path in (CONSOLE, SAM3):
            self.assertEqual(self.probe(path, ProcessLookupError())[0], 3)
            self.assertEqual(self.probe(path)[0], 0)

    def test_invalid_pid_never_reaches_kill(self):
        for path in (CONSOLE, SAM3):
            for value in ("-1", "0", "1", "12 34", "text"):
                code, _, calls = self.probe(path, value=value)
                self.assertEqual((code, calls), (1, 0))


@unittest.skipUnless(BASH and Path(BASH).exists(), "Bash is unavailable")
class ScriptDispatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="service-shell-")
        self.root = Path(self.tmp.name)
        for name in ("console/policy_xpolicylab/model_api", "console/task_scheduler", "console/web", "console/var/ops", "tools", "bin", "backend/src/robodojo/hosts"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        for source, target in ((CONSOLE, "console/start.sh"), (SAM3, "console/policy_xpolicylab/model_api/start.sh")):
            (self.root / target).write_text(source.read_text(), newline="\n")
            (self.root / target).chmod(0o755)
        for path in ("console/policy_xpolicylab/.env", "console/task_scheduler/.env", "console/policy_xpolicylab/model_api/server.py", "console/web/index.html", "tools/prepare_workspace.py", "checkpoint.pt", "backend/src/robodojo/hosts/sam3_local.py"):
            (self.root / path).write_text("", newline="\n")
        (self.root / "console/policy_xpolicylab/model_api/sam3.env").write_text(
            'SAM3_PYTHON="$FIXTURE/bin/python3"\n'
            'SAM3_CHECKPOINT_PATH="$FIXTURE/checkpoint.pt"\n'
            'ROBODOJO_SAM3_BACKEND_ROOT="$FIXTURE/backend"\n', newline="\n")
        # Every external process boundary is fake. In particular, never call the
        # actual kill builtin or setsid, even if a regression reaches those paths.
        (self.root / "hooks.sh").write_text(r"""
kill() { printf 'TERM:%s\n' "$*" >> "$FIXTURE/events"; touch "$FIXTURE/gone"; }
setsid() { echo UNEXPECTED_START >> "$FIXTURE/events"; return 97; }
nohup() { echo UNEXPECTED_START >> "$FIXTURE/events"; return 97; }
tr() {
  if [[ "${MATCH_IDENTITY:-yes}" == yes ]]; then
    printf '%s\n' '-m web.server -m task_scheduler.server -m policy_xpolicylab.src.server -m policy_xpolicylab.model_api.server'
  else printf '%s\n' 'unrelated process'; fi
}
sleep() { :; }
bash() {
  if [[ "${1:-}" == -c && "${2:-}" == *dev/tcp* ]]; then
    [[ "${REACHABLE_SERVICE:-}" == all || "${REACHABLE_SERVICE:-}" == policy-access ]]; return
  fi
  command bash "$@"
}
""", newline="\n")
        (self.root / "bin/python3").write_text(r"""#!/usr/bin/env bash
if [[ "${1:-}" == - ]]; then
  service="$2"; pid="$3"
  cat >/dev/null
  printf 'PROBE:%s\n' "$service" >> "$FIXTURE/events"
  if [[ "${DENIED_SERVICE:-}" == "$service" ]]; then
    echo "$service: no permission to control PID $pid; PID file retained" >&2; exit 1
  fi
  [[ "${ABSENT:-0}" == 1 || "${ABSENT_SERVICE:-}" == "$service" || -f "$FIXTURE/gone" ]] && exit 3
  exit 0
fi
if [[ "${1:-}" == */prepare_workspace.py ]]; then
  echo "PREPARE:$*" >> "$FIXTURE/events"
  [[ "${FAIL_PREPARE:-0}" == 1 ]] && exit 21
  exit 0
fi
if [[ "${1:-}" == -c && "${2:-}" == *import\ json* ]]; then cat >/dev/null; exit 0; fi
if [[ "${1:-}" == -B || "${1:-}" == -c ]]; then
  echo IMPORT >> "$FIXTURE/events"
  if [[ "$*" == *WsModelClient* ]]; then
    echo POLICY_CLIENT_IMPORT >> "$FIXTURE/events"
    [[ "${FAIL_POLICY_IMPORT:-0}" == 1 ]] && exit 23
  fi
  [[ "${FAIL_IMPORT:-0}" == 1 ]] && exit 22
  exit 0
fi
echo UNEXPECTED_PYTHON >> "$FIXTURE/events"
exit 96
""", newline="\n")
        (self.root / "bin/python3").chmod(0o755)
        (self.root / "bin/curl").write_text(r"""#!/usr/bin/env bash
case "$*" in
  *25552/health*) service=SAM3 ;;
  *25560/health*) service=scheduler ;;
  *api/health*) service=web ;;
  *) exit 95 ;;
esac
[[ "${REACHABLE_SERVICE:-}" == all || "${REACHABLE_SERVICE:-}" == "$service" ]]
""", newline="\n")
        (self.root / "bin/curl").chmod(0o755)

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self, command, *, sam3=False, **options):
        for name in ("events", "gone"):
            (self.root / name).unlink(missing_ok=True)
        env = os.environ.copy()
        # Git Bash translates the Windows working directory; shell creates its
        # own fixture PID so /proc/PID/cmdline is readable on both MSYS and Linux.
        env.update(options)
        script = "console/policy_xpolicylab/model_api/start.sh" if sam3 else "console/start.sh"
        launcher = r"""
export FIXTURE="$PWD" BASH_ENV="$PWD/hooks.sh" PATH="$PWD/bin:$PATH"
for name in web scheduler policy sam3; do
  service="$name"
  [[ "$name" == policy ]] && service=policy-access
  [[ "$name" == sam3 ]] && service=SAM3
  path="console/var/ops/$name.pid"
  printf '%s\n' "$$" > "$path"
  if [[ "${UNMANAGED_SERVICE:-}" == all || "${UNMANAGED_SERVICE:-}" == "$service" ]]; then
    case "${PID_MODE:-missing}" in
      missing) rm -f "$path" ;;
      empty) : > "$path" ;;
      stale) : ;;
    esac
  fi
done
printf '%s\n' "$$" > expected_pid
exec bash "$1" "$2"
"""
        result = subprocess.run([BASH, "-c", launcher, "fixture", script, command], cwd=self.root, env=env, text=True, capture_output=True, timeout=15)
        events_path = self.root / "events"
        events = events_path.read_text().splitlines() if events_path.exists() else []
        self.assertNotIn("UNEXPECTED_START", events, result.stderr)
        return result, events

    def assert_pids_retained(self):
        expected = (self.root / "expected_pid").read_text()
        for name in ("web", "scheduler", "policy", "sam3"):
            self.assertEqual((self.root / f"console/var/ops/{name}.pid").read_text(), expected)

    def test_prepare_failure_precedes_every_signal(self):
        result, events = self.run_script("restart", FAIL_PREPARE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--policy-only --check-only", events[0])
        self.assertFalse(any(x.startswith(("TERM:", "PROBE:")) for x in events))
        self.assert_pids_retained()

    def test_sam3_startup_inputs_are_checked_before_every_signal(self):
        config = self.root / "console/policy_xpolicylab/model_api/sam3.env"
        original_config = config.read_text()
        for missing in ("python", "checkpoint.pt", "backend/src/robodojo/hosts/sam3_local.py"):
            with self.subTest(missing=missing):
                if missing == "python":
                    config.write_text(original_config + 'SAM3_PYTHON="$FIXTURE/no-python"\n', newline="\n")
                else:
                    (self.root / missing).unlink()
                result, events = self.run_script("restart")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("SAM3", result.stderr)
                self.assertFalse(any(x.startswith("TERM:") for x in events))
                self.assert_pids_retained()
                config.write_text(original_config, newline="\n")
                if missing != "python":
                    (self.root / missing).write_text("")

    def test_import_failure_precedes_every_signal(self):
        result, events = self.run_script("restart", FAIL_IMPORT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any(x.startswith("TERM:") for x in events))
        self.assert_pids_retained()

    def test_policy_client_import_uses_configured_interpreter_before_every_signal(self):
        interpreter = self.root / "bin/policy-python"
        interpreter.write_text(
            '#!/usr/bin/env bash\necho CONFIGURED_POLICY_PYTHON >> "$FIXTURE/events"\n'
            'exec "$FIXTURE/bin/python3" "$@"\n', newline="\n")
        interpreter.chmod(0o755)
        (self.root / "console/policy_xpolicylab/.env").write_text(
            'ROBODOJO_POLICY_PYTHON="$FIXTURE/bin/policy-python"\n', newline="\n")
        result, events = self.run_script("check-restart")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CONFIGURED_POLICY_PYTHON", events)
        self.assertIn("POLICY_CLIENT_IMPORT", events)
        for command in ("check-restart", "restart"):
            with self.subTest(command=command):
                result, events = self.run_script(command, FAIL_POLICY_IMPORT="1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("policy-access: dependency check failed", result.stderr)
                self.assertIn("CONFIGURED_POLICY_PYTHON", events)
                self.assertIn("POLICY_CLIENT_IMPORT", events)
                self.assertFalse(any(x.startswith(("TERM:", "PROBE:")) for x in events))
                self.assert_pids_retained()

    def test_permission_failure_on_any_service_stops_nothing(self):
        for service in ("web", "scheduler", "policy-access", "SAM3"):
            with self.subTest(service=service):
                result, events = self.run_script("restart", DENIED_SERVICE=service)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(service + ": no permission", result.stderr)
                self.assertFalse(any(x.startswith("TERM:") for x in events))
                self.assert_pids_retained()

    def test_check_restart_is_read_only_and_checks_every_service(self):
        result, events = self.run_script("check-restart")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([x for x in events if x.startswith("PROBE:")], ["PROBE:web", "PROBE:scheduler", "PROBE:policy-access", "PROBE:SAM3"])
        self.assertFalse(any(x.startswith("TERM:") for x in events))
        self.assert_pids_retained()

    def test_start_stop_status_preserve_uncontrollable_pid(self):
        for command in ("start", "stop", "check-restart"):
            with self.subTest(command=command):
                result, events = self.run_script(command, DENIED_SERVICE="scheduler")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("scheduler: no permission", result.stderr)
                self.assertFalse(any(x.startswith("TERM:") for x in events))
                self.assert_pids_retained()

    def test_sam3_all_commands_preserve_uncontrollable_pid(self):
        for command in ("start", "stop", "restart", "check-stop"):
            with self.subTest(command=command):
                result, events = self.run_script(command, sam3=True, DENIED_SERVICE="SAM3")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(x.startswith("TERM:") for x in events))
                self.assert_pids_retained()

    def test_status_remains_read_only_without_signal_permission(self):
        for sam3 in (False, True):
            result, events = self.run_script("status", sam3=sam3, DENIED_SERVICE="SAM3")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(any(x.startswith(("TERM:", "PROBE:")) for x in events))
            self.assert_pids_retained()

    def test_alive_unrelated_pid_is_retained(self):
        result, events = self.run_script("stop", MATCH_IDENTITY="no")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not match", result.stderr)
        self.assertFalse(any(x.startswith("TERM:") for x in events))
        self.assert_pids_retained()

    def test_signalable_managed_stop_still_works(self):
        for sam3 in (False, True):
            result, events = self.run_script("stop", sam3=sam3)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(any(x.startswith("TERM:") for x in events))
            self.assertFalse((self.root / "console/var/ops/sam3.pid").exists())

    def test_sam3_start_keeps_existing_signalable_service(self):
        result, events = self.run_script("start", sam3=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already running", result.stdout)
        self.assertFalse(any(x.startswith("TERM:") for x in events))
        self.assert_pids_retained()

    def assert_unmanaged_snapshot_retained(self, service, mode):
        expected = (self.root / "expected_pid").read_text()
        for logical, name in (("web", "web"), ("scheduler", "scheduler"), ("policy-access", "policy"), ("SAM3", "sam3")):
            path = self.root / f"console/var/ops/{name}.pid"
            if logical == service and mode == "missing":
                self.assertFalse(path.exists())
            else:
                self.assertEqual(path.read_text(), "" if logical == service and mode == "empty" else expected)

    def test_console_rejects_unmanaged_reachable_service_before_any_stop(self):
        for command in ("restart", "check-restart"):
            for service in ("web", "scheduler", "policy-access", "SAM3"):
                with self.subTest(command=command, service=service):
                    result, events = self.run_script(command, UNMANAGED_SERVICE=service, REACHABLE_SERVICE=service)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(service + ": service endpoint is reachable", result.stderr)
                    self.assertIn("restart refused", result.stderr)
                    self.assertFalse(any(x.startswith("TERM:") for x in events))
                    self.assert_unmanaged_snapshot_retained(service, "missing")

    def test_empty_and_confirmed_stale_pid_do_not_hide_unmanaged_service(self):
        for service in ("web", "SAM3"):
            for mode in ("empty", "stale"):
                with self.subTest(service=service, mode=mode):
                    result, events = self.run_script("check-restart", UNMANAGED_SERVICE=service, PID_MODE=mode,
                                                     ABSENT_SERVICE=service if mode == "stale" else "", REACHABLE_SERVICE=service)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("no live managed PID", result.stderr)
                    self.assertFalse(any(x.startswith("TERM:") for x in events))
                    self.assert_unmanaged_snapshot_retained(service, mode)

    def test_sam3_restart_and_preflight_reject_unmanaged_endpoint(self):
        for command in ("restart", "check-restart"):
            for mode in ("missing", "empty", "stale"):
                with self.subTest(command=command, mode=mode):
                    result, events = self.run_script(command, sam3=True, UNMANAGED_SERVICE="SAM3", PID_MODE=mode,
                                                     ABSENT_SERVICE="SAM3" if mode == "stale" else "", REACHABLE_SERVICE="SAM3")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("SAM3: service endpoint is reachable", result.stderr)
                    self.assertFalse(any(x.startswith("TERM:") for x in events))
                    self.assert_unmanaged_snapshot_retained("SAM3", mode)

    def test_start_is_still_idempotent_for_unmanaged_reachable_services(self):
        for sam3 in (False, True):
            result, events = self.run_script("start", sam3=sam3, UNMANAGED_SERVICE="all", REACHABLE_SERVICE="all")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("already reachable", result.stdout)
            self.assertFalse(any(x.startswith("TERM:") for x in events))

    def test_no_endpoint_and_no_pid_allows_restart_preflight(self):
        for sam3 in (False, True):
            result, events = self.run_script("check-restart", sam3=sam3, UNMANAGED_SERVICE="all")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(any(x.startswith("TERM:") for x in events))

    def test_confirmed_absent_pid_can_be_cleaned(self):
        result, events = self.run_script("stop", ABSENT="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(x.startswith("TERM:") for x in events))
        for name in ("web", "scheduler", "policy", "sam3"):
            self.assertFalse((self.root / f"console/var/ops/{name}.pid").exists())


if __name__ == "__main__":
    unittest.main()
