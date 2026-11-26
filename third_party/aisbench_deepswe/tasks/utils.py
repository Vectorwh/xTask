"""Shared helpers for the DeepSWE (Datacurve v1.1) tasks."""

import json
import subprocess
from pathlib import Path

from ais_bench.benchmark.utils.logging.exceptions import AISBenchRuntimeError
from ais_bench.benchmark.utils.logging.error_codes import SWEB_CODES

DEEPSWE_SESSION_LABEL = "xtask.deepswe.session"
DEFAULT_AGENT_TIMEOUT_S = 10800
DEFAULT_VERIFIER_TIMEOUT_S = 1800
DEEPSWE_WORKDIR = "/app"
ARTIFACTS_DIR = "/logs/artifacts"
VERIFIER_DIR = "/logs/verifier"
TESTS_DIR = "/tests"


def make_deepswe_session_id() -> str:
    import uuid

    return uuid.uuid4().hex[:16]


def get_deepswe_docker_image_name(instance):
    return instance["docker_image"]


def _docker(args, timeout=None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout
    )


def docker_run_container(
    image: str,
    name: str,
    *,
    session_id: str,
    cpus=2,
    memory_mb=8192,
    network_none=False,
    command=("sleep", "infinity"),
    timeout=300,
) -> str:
    """Start a named container from a DeepSWE task image; returns its id."""
    args = [
        "run",
        "-d",
        "--name",
        name,
        "--label",
        f"{DEEPSWE_SESSION_LABEL}={session_id}",
        f"--cpus={cpus}",
        f"--memory={memory_mb}m",
    ]
    if network_none:
        args.append("--network")
        args.append("none")
    args.extend([image, *command])
    result = _docker(args, timeout=timeout)
    if result.returncode != 0:
        raise AISBenchRuntimeError(
            SWEB_CODES.DOCKER_IMAGE_UNAVAILABLE,
            f"Failed to start DeepSWE container from {image}: "
            f"{result.stderr.strip() or result.stdout.strip()}",
        )
    return result.stdout.strip()


def docker_exec(container, command, *, timeout, user="root") -> subprocess.CompletedProcess:
    """Run a shell command inside the container with a hard timeout."""
    try:
        return _docker(
            [
                "exec",
                "--user",
                user,
                "-w",
                DEEPSWE_WORKDIR,
                container,
                "bash",
                "-c",
                command,
            ],
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise AISBenchRuntimeError(
            SWEB_CODES.HARNESS_RUNTIME_FAILED,
            f"DeepSWE command timed out after {timeout}s in {container}: {command[:120]}",
        ) from e


def docker_cp(src, dst, *, timeout=300):
    result = _docker(["cp", src, dst], timeout=timeout)
    if result.returncode != 0:
        raise AISBenchRuntimeError(
            SWEB_CODES.HARNESS_RUNTIME_FAILED,
            f"docker cp {src} -> {dst} failed: {result.stderr.strip()}",
        )


def docker_read_file(container, path, *, timeout=60):
    result = _docker(["exec", container, "cat", path], timeout=timeout)
    return result.stdout if result.returncode == 0 else None


def collect_model_patch(
    container,
    base_commit,
    *,
    timeout=300,
):
    """Capture the agent's full change set relative to the base commit.

    ``git add -A`` stages untracked new files (e.g. a new bandit/core/nosec.py
    module the agent creates) so ``git diff --cached --binary <base_commit>``
    captures the complete change set: committed + uncommitted + untracked.
    Plain ``git diff <base_commit>`` silently drops untracked files, which
    loses new modules the agent depends on and breaks test collection.
    An empty diff still writes an empty model.patch so grading sees a defined
    state instead of a missing artifact.
    """
    safe_dir = "git config --global --add safe.directory /app"
    command = (
        f"mkdir -p {ARTIFACTS_DIR} && {safe_dir} >/dev/null 2>&1; "
        f"cd /app && git add -A && "
        f"git diff --cached --binary {base_commit} > {ARTIFACTS_DIR}/model.patch; "
        f"git reset -q HEAD >/dev/null 2>&1 || true; "
        "echo done"
    )
    docker_exec(container, command, timeout=timeout)


def read_model_patch(container, *, timeout=60):
    content = docker_read_file(container, f"{ARTIFACTS_DIR}/model.patch", timeout=timeout)
    return content or ""


def parse_verifier_reward(reward_json=None, reward_txt=None) -> dict:
    """Interpret grader outputs into a per-task result dict.

    reward.json (preferred): {"reward": 0|1, "f2p": float, "p2p": float, ...}.
    reward.txt == -1 is the grader's crash sentinel.
    """
    if reward_json:
        try:
            data = json.loads(reward_json)
            return {
                "resolved": bool(int(data.get("reward", 0))),
                "reward": data.get("reward", 0),
                "f2p": data.get("f2p"),
                "p2p": data.get("p2p"),
                "f2p_total": data.get("f2p_total"),
                "f2p_passed": data.get("f2p_passed"),
                "p2p_total": data.get("p2p_total"),
                "p2p_passed": data.get("p2p_passed"),
                "crashed": False,
            }
        except (ValueError, TypeError):
            return {"resolved": False, "reward": 0, "crashed": True}
    if reward_txt is not None:
        try:
            value = float(reward_txt.strip())
            return {"resolved": value > 0, "reward": value, "crashed": value < 0}
        except ValueError:
            pass
    return {"resolved": False, "reward": 0, "crashed": True}


def add_deepswe_session_label_to_run_args(config, session_id):
    """Mirror the SWE-bench session label so cleanup can find agent containers."""
    environment = config.setdefault("environment", {})
    run_args = list(environment.get("run_args", ["--rm"]))
    label_flag = f"{DEEPSWE_SESSION_LABEL}={session_id}"
    if label_flag not in run_args:
        run_args.extend(["--label", label_flag])
    environment["run_args"] = run_args


def list_deepswe_container_ids(session_id=None) -> list:
    args = [
        "ps",
        "-a",
        "--filter",
        f"label={DEEPSWE_SESSION_LABEL}",
        "--format",
        "{{.ID}} {{.LabelsWithQuotes}}",
    ]
    try:
        result = _docker(args, timeout=30)
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return []
    ids = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        container_id, _, labels = line.partition(" ")
        if session_id is None or session_id in labels:
            ids.append(container_id)
    return ids


def cleanup_deepswe_containers(
    *,
    container_ids=None,
    session_id=None,
) -> None:
    targets = set(container_ids or [])
    targets.update(list_deepswe_container_ids(session_id))
    if not targets:
        return
    try:
        _docker(["rm", "-f", *sorted(targets)], timeout=60)
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        pass
