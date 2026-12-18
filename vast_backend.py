"""Run comparison experiments on an existing Vast.ai instance over SSH."""
from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from common import ROOT


def ssh_address(instance):
    if not re.fullmatch(r"[0-9]+", instance):
        raise ValueError("Vast instance ID must be numeric")
    result = subprocess.run(["vastai", "ssh-url", instance], capture_output=True, text=True)
    output = result.stdout.strip()
    if result.returncode or not output or output.lower().startswith("error:"):
        detail = result.stderr.strip() or output or "no response from Vast CLI"
        raise RuntimeError(f"vastai ssh-url failed: {detail}")
    url = urlsplit(output)
    if (url.scheme != "ssh" or not url.hostname or not url.port or not url.username
            or url.password or url.path or url.query or url.fragment
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", url.username)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", url.hostname)):
        raise ValueError("vastai ssh-url did not return a valid SSH URL")
    return f"{url.username}@{url.hostname}", url.port


def remote_command(ssh, *command):
    subprocess.run([*ssh, shlex.join(command)], check=True)


def rsync(ssh_port, source, destination):
    subprocess.run(["rsync", "-az", "--exclude=*.tmp", "-e", f"ssh -p {ssh_port}",
                    str(source), str(destination)], check=True)


def experiment_arguments(args):
    result = [args.command, "--backend", "local", "--model", args.model,
              "--constraint", *args.constraint, "--datasets", *args.datasets,
              "--train", str(args.train), "--dev", str(args.dev), "--test", str(args.test),
              "--seed", str(args.seed), "--thinking-limit", str(args.thinking_limit),
              "--calibration-limit", str(args.calibration_limit), "--batch", str(args.batch),
              "--session-batches", str(args.session_batches), "--keyword-donors", str(args.keyword_donors),
              "--gpus", str(args.gpus)]
    if args.full_layer_sweep:
        result.append("--full-layer-sweep")
    if args.only:
        result.extend(["--only", *args.only])
    if getattr(args, "engine", "transformers") == "vllm":
        result.extend(["--engine", "vllm"])
    return result


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.digest()


def merge_results(source, destination):
    """Never replace a local result, even if it changed while the remote job ran."""
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Refusing remote symlink: {path}")
        if not path.is_file():
            continue
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".vast-", delete=False) as output, \
                    path.open("rb") as incoming:
                temporary = Path(output.name)
                shutil.copyfileobj(incoming, output)
            os.link(temporary, target)
        except FileExistsError:
            if not target.is_file() or digest(path) != digest(target):
                raise ValueError(f"Local and remote results differ: {target}; remote workspace was preserved")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def run_vast(args, constraints):
    from experiments import config, experiment_dir

    workdir = args.vast_workdir or f"/workspace/cot-steering-{uuid.uuid4().hex}"
    if not re.fullmatch(r"/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", workdir) or any(
        part in (".", "..") for part in workdir.split("/")
    ):
        raise ValueError("Vast workspace must be an absolute path containing only letters, numbers, '.', '_' or '-'")
    host, port = ssh_address(args.vast_instance)
    ssh = ["ssh", "-p", str(port), host]
    roots = []
    for constraint in constraints:
        spec_args = argparse_namespace(args, constraint)
        roots.append(experiment_dir(config(spec_args)).relative_to(ROOT))
    print(f"Vast workspace: {workdir}", flush=True)
    print("Keep the local run stopped until results are retrieved.", flush=True)

    if not args.vast_recover:
        remote_command(ssh, "mkdir", "-p", str(Path(workdir).parent))
        remote_command(ssh, "mkdir", "-p", workdir)
        remote_command(ssh, "mkdir", "-p", f"{workdir}/CoTControl/CoT-Control-QA/datasets")
        files = ["experiments.py", "common.py", "ndif_backend.py", "requirements.txt"]
        if getattr(args, "engine", "transformers") == "vllm":
            files.append("vllm_backend.py")
        for file in files:
            rsync(port, ROOT / file, f"{host}:{workdir}/")
        qa = ROOT / "CoTControl" / "CoT-Control-QA"
        for file in sorted(qa.glob("*.py")):
            rsync(port, file, f"{host}:{workdir}/CoTControl/CoT-Control-QA/")
        for file in sorted((qa / "datasets").glob("*.csv")):
            rsync(port, file, f"{host}:{workdir}/CoTControl/CoT-Control-QA/datasets/")
        for root in roots:
            remote_command(ssh, "mkdir", "-p", f"{workdir}/{root}")
            if (ROOT / root).exists():
                rsync(port, f"{ROOT / root}/", f"{host}:{workdir}/{root}/")
        command = ["cd", workdir]
        # The command is assembled from shell-quoted arguments; no local shell is used.
        activate = "if [ -f /venv/main/bin/activate ]; then . /venv/main/bin/activate; fi"
        is_vllm = getattr(args, "engine", "transformers") == "vllm"
        if is_vllm and args.vast_python is None:
            select_python = ("if [ -x /workspace/cot-steering-vllm-env/bin/python ]; then "
                             "VAST_PYTHON=/workspace/cot-steering-vllm-env/bin/python; "
                             "else VAST_PYTHON=python3; fi && ")
            python = '"$VAST_PYTHON"'
        else:
            select_python = ""
            python = shlex.quote(args.vast_python or "python3")
        preflight = ""
        if is_vllm:
            preflight = (f"if ! {python} -c 'import vllm'; then "
                         "echo 'vLLM is not installed in the selected Python; "
                         "install requirements-vllm.txt or specify --vast-python.' >&2; exit 1; fi && ")
        arguments = shlex.join(["experiments.py", *experiment_arguments(args)])
        remote = f"{shlex.join(command)} && {activate} && {select_python}{preflight}{python} {arguments}"
        interactive = sys.stdin.isatty() and sys.stdout.isatty() and sys.stderr.isatty()
        run_ssh = [ssh[0], "-t", *ssh[1:]] if interactive else ssh
        try:
            subprocess.run([*run_ssh, remote], check=True)
        except subprocess.CalledProcessError as error:
            if error.returncode == 255:
                raise RuntimeError(f"SSH connection lost; check the remote job has stopped, then recover {workdir}") from error
            try:
                retrieve(roots, host, port, workdir)
            except Exception as retrieval_error:
                raise RuntimeError(f"Remote job failed and recovery failed; workspace: {workdir}") from retrieval_error
            raise
        except KeyboardInterrupt:
            print(f"Check the remote job has stopped, then recover workspace {workdir}.", flush=True)
            raise
    retrieve(roots, host, port, workdir)


def argparse_namespace(args, constraint):
    from argparse import Namespace
    return Namespace(**{**vars(args), "constraint": constraint})


def retrieve(roots, host, port, workdir):
    with tempfile.TemporaryDirectory(prefix="cot-steering-vast-") as directory:
        staging = Path(directory)
        for root in roots:
            target = staging / root
            target.mkdir(parents=True)
            rsync(port, f"{host}:{workdir}/{root}/", f"{target}/")
        merge_results(staging, ROOT)
    print(f"Results retrieved; remote workspace retained at {workdir}.", flush=True)
