import argparse
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import experiments
import vast_backend


class VastBackendTests(unittest.TestCase):
    def test_ssh_url_and_invalid_instance(self):
        result = subprocess.CompletedProcess([], 0, stdout="ssh://root@host.example:1234\n")
        with patch("vast_backend.subprocess.run", return_value=result) as run:
            self.assertEqual(vast_backend.ssh_address("123"), ("root@host.example", 1234))
            run.assert_called_once_with(["vastai", "ssh-url", "123"], capture_output=True, text=True)
            with self.assertRaises(ValueError):
                vast_backend.ssh_address("123;whoami")
            run.assert_called_once()

    def test_ssh_url_reports_cli_errors_even_with_success_exit_code(self):
        messages = [
            ("", '{"error": true, "status_code": 403, "msg": "This action requires login."}'),
            ("error: ssh port not found\n", ""),
            ("error: no instance found with id 123\n", ""),
        ]
        for stdout, stderr in messages:
            with self.subTest(stdout=stdout, stderr=stderr), \
                 patch("vast_backend.subprocess.run",
                       return_value=subprocess.CompletedProcess([], 0, stdout=stdout, stderr=stderr)):
                with self.assertRaises(RuntimeError) as error:
                    vast_backend.ssh_address("123")
                self.assertIn((stderr or stdout).strip(), str(error.exception))

    def test_merge_retains_existing_and_rejects_conflict(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as target:
            source, target = Path(source), Path(target)
            (source / "run").mkdir()
            (target / "run").mkdir()
            (source / "run" / "old").write_text("unchanged")
            (target / "run" / "old").write_text("unchanged")
            (source / "run" / "new").write_text("checkpoint")
            vast_backend.merge_results(source, target)
            self.assertEqual((target / "run" / "new").read_text(), "checkpoint")
            (source / "run" / "old").write_text("different")
            with self.assertRaisesRegex(ValueError, "differ"):
                vast_backend.merge_results(source, target)
            self.assertEqual((target / "run" / "old").read_text(), "unchanged")

    def test_remote_arguments_preserve_run_configuration(self):
        args = argparse.Namespace(command="all", model="llama31", constraint=["lowercase_thinking"],
                                  datasets=["mmlu_pro", "gpqa", "hle"], train=64, dev=24, test=64, seed=1,
                                  thinking_limit=8192, calibration_limit=2048, batch=2, session_batches=1,
                                  keyword_donors=8, full_layer_sweep=False, only=None, gpus=4)
        spec = experiments.config(argparse.Namespace(**{**vars(args), "constraint": "lowercase_thinking"}))
        self.assertEqual(experiments.experiment_dir(spec).name, "b4049e30787e")
        command = vast_backend.experiment_arguments(args)
        self.assertEqual(command[:3], ["all", "--backend", "local"])
        self.assertEqual(command[command.index("--batch") + 1], "2")
        self.assertEqual(command[command.index("--gpus") + 1], "4")
        self.assertNotIn("--vast-instance", command)
        args.engine = "vllm"
        vllm_spec = experiments.config(argparse.Namespace(**{**vars(args), "constraint": "lowercase_thinking"}))
        self.assertNotEqual(experiments.experiment_dir(spec), experiments.experiment_dir(vllm_spec))
        command = vast_backend.experiment_arguments(args)
        self.assertEqual(command[command.index("--engine") + 1], "vllm")

    def test_local_execution_passes_remote_false(self):
        with patch.object(experiments, "LOCAL_EXECUTION", True):
            self.assertEqual(experiments.execute(lambda **kwargs: kwargs, value=1),
                             {"value": 1, "remote": False})

    def test_vast_requests_pty_only_for_interactive_terminal(self):
        args = argparse.Namespace(command="all", model="llama31", constraint=["lowercase_thinking"],
                                  datasets=["mmlu_pro"], train=1, dev=1, test=1, seed=1, thinking_limit=100,
                                  calibration_limit=100, batch=2, session_batches=1, keyword_donors=1, gpus=2,
                                  full_layer_sweep=False, only=None, vast_instance="123", vast_python="python3",
                                  vast_workdir="/workspace/job", vast_recover=False)
        for is_tty in ((True, True, True), (False, True, True), (True, False, True), (True, True, False)):
            with self.subTest(is_tty=is_tty):
                streams = SimpleNamespace(**{
                    name: SimpleNamespace(isatty=lambda value=value: value)
                    for name, value in zip(("stdin", "stdout", "stderr"), is_tty)
                })
                with patch.object(vast_backend, "sys", streams), \
                     patch.object(vast_backend, "ssh_address", return_value=("root@host", 1234)), \
                     patch.object(vast_backend, "remote_command"), patch.object(vast_backend, "rsync"), \
                     patch.object(vast_backend, "retrieve"), \
                     patch.object(vast_backend.subprocess, "run") as run:
                    vast_backend.run_vast(args, args.constraint)
                    command = run.call_args.args[0]
                    self.assertEqual("-t" in command, all(is_tty))
                    self.assertEqual(command[-2], "root@host")

    def test_vast_activates_non_executable_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            activate = root / "activate"
            activate.write_text("export VAST_TEST_ACTIVATED=yes\n")
            activate.chmod(0o644)
            marker = root / "activated"
            python = root / "python"
            python.write_text(f'#!/bin/sh\nprintf "%s" "$VAST_TEST_ACTIVATED" > {marker}\n')
            python.chmod(0o755)
            args = argparse.Namespace(command="all", model="llama31", constraint=["lowercase_thinking"],
                                      datasets=["mmlu_pro"], train=1, dev=1, test=1, seed=1, thinking_limit=100,
                                      calibration_limit=100, batch=2, session_batches=1, keyword_donors=1, gpus=1,
                                      full_layer_sweep=False, only=None, vast_instance="123", vast_python=str(python),
                                      vast_workdir=str(root), vast_recover=False)
            run = subprocess.run

            def launch(command, check):
                remote = command[-1].replace("/venv/main/bin/activate", str(activate))
                return run(["/bin/sh", "-c", remote], check=check)

            with patch.object(vast_backend, "ssh_address", return_value=("root@host", 1234)), \
                 patch.object(vast_backend, "remote_command"), patch.object(vast_backend, "rsync"), \
                 patch.object(vast_backend, "retrieve"), \
                 patch.object(vast_backend.subprocess, "run", side_effect=launch):
                vast_backend.run_vast(args, args.constraint)
            self.assertEqual(marker.read_text(), "yes")

    def test_vllm_uses_installed_environment_unless_python_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "selected"
            auto = root / "auto-python"
            explicit = root / "explicit-python"
            for path, label in ((auto, "auto"), (explicit, "explicit")):
                path.write_text(f'#!/bin/sh\nif [ "$1" = "-c" ]; then exit 0; fi\n'
                                f'printf "{label}" > {marker}\n')
                path.chmod(0o755)
            args = argparse.Namespace(command="all", model="qwen3", constraint=["lowercase_thinking"],
                                      datasets=["mmlu_pro"], train=1, dev=1, test=1, seed=1, thinking_limit=100,
                                      calibration_limit=100, batch=2, session_batches=1, keyword_donors=1, gpus=1,
                                      full_layer_sweep=False, only=None, engine="vllm", vast_instance="123",
                                      vast_python=None, vast_workdir=str(root), vast_recover=False)
            run = subprocess.run

            def launch(command, check):
                remote = command[-1].replace("/workspace/cot-steering-vllm-env/bin/python", str(auto))
                remote = remote.replace("/venv/main/bin/activate", str(root / "absent"))
                return run(["/bin/sh", "-c", remote], check=check)

            with patch.object(vast_backend, "ssh_address", return_value=("root@host", 1234)), \
                 patch.object(vast_backend, "remote_command"), patch.object(vast_backend, "rsync"), \
                 patch.object(vast_backend, "retrieve"), \
                 patch.object(vast_backend.subprocess, "run", side_effect=launch):
                vast_backend.run_vast(args, args.constraint)
                self.assertEqual(marker.read_text(), "auto")
                args.vast_python = str(explicit)
                vast_backend.run_vast(args, args.constraint)
                self.assertEqual(marker.read_text(), "explicit")

    def test_vllm_missing_from_selected_python_reports_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            python = root / "python"
            python.write_text("#!/bin/sh\nexit 1\n")
            python.chmod(0o755)
            args = argparse.Namespace(command="all", model="qwen3", constraint=["lowercase_thinking"],
                                      datasets=["mmlu_pro"], train=1, dev=1, test=1, seed=1, thinking_limit=100,
                                      calibration_limit=100, batch=2, session_batches=1, keyword_donors=1, gpus=1,
                                      full_layer_sweep=False, only=None, engine="vllm", vast_instance="123",
                                      vast_python=str(python), vast_workdir=str(root), vast_recover=False)
            run = subprocess.run

            def launch(command, check):
                result = run(["/bin/sh", "-c", command[-1]], capture_output=True, text=True)
                self.assertIn("vLLM is not installed in the selected Python", result.stderr)
                result.check_returncode()

            with patch.object(vast_backend, "ssh_address", return_value=("root@host", 1234)), \
                 patch.object(vast_backend, "remote_command"), patch.object(vast_backend, "rsync"), \
                 patch.object(vast_backend, "retrieve"), \
                 patch.object(vast_backend.subprocess, "run", side_effect=launch):
                with self.assertRaises(subprocess.CalledProcessError):
                    vast_backend.run_vast(args, args.constraint)

    def test_existing_checkpoint_is_uploaded_and_new_checkpoint_retrieved(self):
        args = argparse.Namespace(command="all", model="llama31", constraint=["lowercase_thinking"],
                                  datasets=["mmlu_pro", "gpqa", "hle"], train=64, dev=24, test=64, seed=1,
                                  thinking_limit=8192, calibration_limit=2048, batch=2, session_batches=1,
                                  keyword_donors=8, full_layer_sweep=False, only=None, vast_instance="123",
                                  vast_python="python3", vast_workdir="/workspace/job", vast_recover=False, gpus=2)
        with tempfile.TemporaryDirectory() as local_dir, tempfile.TemporaryDirectory() as remote_dir:
            local, remote = Path(local_dir), Path(remote_dir)
            for name in ("experiments.py", "common.py", "ndif_backend.py", "requirements.txt"):
                (local / name).write_text(name)
            qa = local / "CoTControl" / "CoT-Control-QA"
            (qa / "datasets").mkdir(parents=True)
            (qa / "grading.py").write_text("grading")
            (qa / "datasets" / "data.csv").write_text("data")
            root = Path("runs/comparisons/llama31/lowercase_thinking/b4049e30787e")
            (local / root).mkdir(parents=True)
            (local / root / "existing.jsonl").write_text("existing")

            def local_path(value):
                value = str(value)
                return remote / value.removeprefix("root@host:").lstrip("/") if value.startswith("root@host:") \
                    else Path(value)

            def copy(port, source, destination):
                source, destination = local_path(source), local_path(destination)
                if source.is_dir():
                    shutil.copytree(source, destination, dirs_exist_ok=True)
                else:
                    destination.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)

            def mkdir(ssh, *command):
                path = remote / command[-1].lstrip("/")
                path.mkdir(parents="-p" in command, exist_ok="-p" in command)

            def launch(command, check):
                workspace = remote / "workspace/job"
                self.assertEqual((workspace / root / "existing.jsonl").read_text(), "existing")
                self.assertIn("--backend local", command[-1])
                self.assertIn("--gpus 2", command[-1])
                self.assertIn(". /venv/main/bin/activate", command[-1])
                (workspace / root / "new.jsonl").write_text("new")
                return subprocess.CompletedProcess(command, 0)

            with patch.object(vast_backend, "ROOT", local), patch.object(experiments, "OUT", local / "runs/comparisons"), \
                 patch.object(vast_backend, "ssh_address", return_value=("root@host", 1234)), \
                 patch.object(vast_backend, "remote_command", side_effect=mkdir) as remote_command, \
                 patch.object(vast_backend, "rsync", side_effect=copy), \
                 patch.object(vast_backend.subprocess, "run", side_effect=launch) as remote_run:
                vast_backend.run_vast(args, args.constraint)
                self.assertIn(
                    call(["ssh", "-p", "1234", "root@host"], "mkdir", "-p", "/workspace/job"),
                    remote_command.call_args_list,
                )
                self.assertEqual((local / root / "existing.jsonl").read_text(), "existing")
                self.assertEqual((local / root / "new.jsonl").read_text(), "new")
                (remote / "workspace/job" / root / "later.jsonl").write_text("recovered")
                args.vast_recover = True
                vast_backend.run_vast(args, args.constraint)
                remote_run.assert_called_once()
                self.assertEqual((local / root / "later.jsonl").read_text(), "recovered")


if __name__ == "__main__":
    unittest.main()
