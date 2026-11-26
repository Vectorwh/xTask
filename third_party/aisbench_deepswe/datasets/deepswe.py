import re
import random
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = None  # type: ignore[assignment]

from ais_bench.benchmark.registry import LOAD_DATASET
from ais_bench.benchmark.utils.logging.exceptions import (
    AISBenchDataContentError,
    FileOperationError,
    ParameterValueError,
)
from ais_bench.benchmark.utils.logging.error_codes import SWEB_CODES
from ais_bench.benchmark.datasets.base import BaseDataset
from ais_bench.benchmark.datasets.utils.datasets import get_data_path


@LOAD_DATASET.register_module()
class DeepSWEDataset(BaseDataset):
    """Datacurve DeepSWE v1.1 tasks (Harbor task format, 113 tasks).

    Loads task metadata from a synced snapshot of datacurve-ai/deep-swe's
    ``tasks/`` directory (one directory per task with task.toml,
    instruction.md, tests/). Verifier files are referenced by path and are
    consumed by the eval task, not by the agent.
    """

    def filter_instances(
        self, instances: list[dict], *, filter_spec: str, shuffle: bool = False
    ) -> list[dict]:
        if shuffle:
            instances = sorted(instances.copy(), key=lambda x: x["task_id"])
            random.seed(42)
            random.shuffle(instances)
        before_filter = len(instances)
        if filter_spec:
            instances = [
                instance
                for instance in instances
                if re.match(filter_spec, instance["task_id"])
            ]
        if (after_filter := len(instances)) != before_filter:
            self.logger.info(
                f"Instance filter: {before_filter} -> {after_filter} instances"
            )
        return instances

    @staticmethod
    def _load_task(tasks_root: Path, task_dir: Path) -> dict:
        toml_path = task_dir / "task.toml"
        if tomllib is None:
            raise AISBenchDataContentError(
                SWEB_CODES.HF_DATASET_LOAD_FAILED,
                "DeepSWE requires Python 3.11+ (tomllib) to parse task.toml files.",
            )
        with open(toml_path, "rb") as f:
            cfg = tomllib.load(f)
        # Real DeepSWE tasks carry an ext_id; the repo also ships hello-world
        # examples that must never enter an evaluation run.
        if not cfg.get("metadata", {}).get("ext_id"):
            return {}
        env = cfg.get("environment", {})
        agent = cfg.get("agent", {})
        verifier = cfg.get("verifier", {})
        instruction_path = task_dir / "instruction.md"
        return {
            "task_id": cfg["metadata"]["task_id"],
            "instance_id": cfg["metadata"]["task_id"],
            "instruction": instruction_path.read_text(encoding="utf-8"),
            "docker_image": env.get("docker_image", ""),
            "base_commit": cfg["metadata"].get("base_commit_hash", ""),
            "language": cfg["metadata"].get("language", ""),
            "agent_timeout_sec": agent.get("timeout_sec", 10800.0),
            "verifier_timeout_sec": verifier.get("timeout_sec", 1800.0),
            "cpus": env.get("cpus", 2),
            "memory_mb": env.get("memory_mb", 8192),
            "task_dir": str(task_dir),
        }

    def load(
        self,
        path: str,
        split: str = "test",
        filter_spec: str = "",
        shuffle: bool = False,
        **kwargs,
    ):
        """Load DeepSWE task rows.

        Args:
            path (str): The synced ``tasks/`` snapshot directory.
            split (str): Ignored; DeepSWE has a single task set.
            filter_spec (str): Regex over task_id.
            shuffle (bool): Deterministic shuffle (seed 42).
        """
        from datasets import Dataset

        if not (path or "").strip():
            raise ParameterValueError(
                SWEB_CODES.INVALID_DATASET_NAME,
                "DeepSWE requires `path` pointing to the synced tasks/ snapshot "
                "(DEPENDENCE_PACKAGE_PATH/datasets/deepswe_v11/tasks). "
                "Run python3 -m tools.fetch_deepswe_v11 first.",
            )
        try:
            root = Path(get_data_path(path, local_mode=True))
        except Exception as e:
            raise FileOperationError(
                SWEB_CODES.LOCAL_PATH_RESOLVE_FAILED,
                f"Failed to resolve local DeepSWE tasks path {path!r}: {e}",
            )
        if not root.is_dir():
            raise FileOperationError(
                SWEB_CODES.LOCAL_PARQUET_NOT_FOUND,
                f"DeepSWE tasks directory not found: {root}",
            )
        instances = []
        for task_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            if not (task_dir / "task.toml").is_file():
                continue
            row = self._load_task(root, task_dir)
            if row:
                instances.append(row)
        if not instances:
            raise AISBenchDataContentError(
                SWEB_CODES.HF_DATASET_LOAD_FAILED,
                f"No DeepSWE tasks found under {root} (expected task.toml per task).",
            )
        self.logger.info(
            f"Loaded {len(instances)} DeepSWE tasks from {root}"
        )
        instances = self.filter_instances(instances, filter_spec=filter_spec, shuffle=shuffle)
        return Dataset.from_list(instances)
