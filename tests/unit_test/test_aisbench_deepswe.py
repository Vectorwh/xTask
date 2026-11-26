import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from xtask.benchmarks.aisbench import generate_aisbench_swe_script as swe_generator
from xtask.benchmarks.aisbench import swebench_x86_setup as swe_setup
from xtask.benchmarks.aisbench.swebench import (
    ALLOWED_SWEBENCH_DATASETS,
    is_aisbench_swebench_task,
    swebench_config_key,
    validate_aisbench_swebench_task,
)


def _deepswe_task(**overrides):
    task = {
        "case_name": "deepswe_case",
        "external_service": True,
        "served_model_name": "Qwen3-8B",
        "metrics": "acc",
        "dataset_name": "swebench",
        "host_addr": "11.87.191.75",
        "port": 8800,
        "benchmark": {
            "benchmark_type": "aisbench",
            "acc": {
                "case_type": "accuracy",
                "mode": "all",
                "dataset": "deepswe_v11",
                "split": "test",
                "step_limit": 100,
                "batch_size": 1,
                "filter_spec": "bandit-",
                "reuse": False,
                "timeout": 86400,
                "generation_kwargs": {"temperature": 0.0},
                "baseline": None,
                "threshold": 0.10,
                "runner": {
                    "host": "11.87.48.253",
                    "docker_copy_fallback": True,
                    "runtime_container": {
                        "image": "xllm:a2-x86-cann9-main-0920",
                        "python": "/usr/local/python3.11.15/bin/python3",
                        "ais_bench_bin": "/usr/local/python3.11.15/bin/ais_bench",
                    },
                },
            },
        },
    }
    task.update(overrides)
    return task


class DeepSweV11ValidationTests(unittest.TestCase):
    def test_deepswe_v11_in_allow_list(self):
        self.assertIn("deepswe_v11", ALLOWED_SWEBENCH_DATASETS)

    def test_deepswe_v11_passes_validation(self):
        task = _deepswe_task()
        self.assertTrue(is_aisbench_swebench_task(task))
        self.assertEqual(swebench_config_key(task), "acc")
        validate_aisbench_swebench_task(task)

    def test_generated_config_uses_deepswe_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            swe_generator.generate_aisbench_swe_script(_deepswe_task(), tmp)
            config = (Path(tmp) / "aisbench_swe_config.py").read_text(encoding="utf-8")
        self.assertIn("from ais_bench.benchmark.datasets import DeepSWEDataset", config)
        self.assertIn("DeepSWEInferTask, DeepSWEEvalTask", config)
        self.assertIn("type=DeepSWEInferTask", config)
        self.assertIn("type=DeepSWEEvalTask", config)
        # Must not leak the SWE-bench dataset into the DeepSWE config.
        self.assertNotIn("SWEBenchDataset", config)
        self.assertNotIn("SWEBenchInferTask", config)
        self.assertIn("name='deepswe_v11'", config)
        self.assertIn("filter_spec='bandit-'", config)

    def test_swebench_datasets_still_use_swebench_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            swe_generator.generate_aisbench_swe_script(
                _deepswe_task(
                    benchmark={
                        "benchmark_type": "aisbench",
                        "acc": {
                            "case_type": "accuracy",
                            "mode": "all",
                            "dataset": "verified_mini",
                            "filter_spec": "django__django-11790",
                            "runner": {"host": "127.0.0.1"},
                        },
                    }
                ),
                tmp,
            )
            config = (Path(tmp) / "aisbench_swe_config.py").read_text(encoding="utf-8")
        self.assertIn("from ais_bench.benchmark.datasets import SWEBenchDataset", config)
        self.assertIn("type=SWEBenchInferTask", config)
        self.assertNotIn("DeepSWE", config)


class DeepSweV11SetupTests(unittest.TestCase):
    def test_default_tasks_path_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = root / "datasets" / "deepswe_v11" / "tasks"
            (tasks / "bandit-structured-nosec-directives" / "task.toml").parent.mkdir(
                parents=True
            )
            (tasks / "bandit-structured-nosec-directives" / "task.toml").write_text(
                "x", encoding="utf-8"
            )
            with mock.patch.object(
                swe_setup, "get_dependence_package_path", return_value=str(root)
            ):
                self.assertEqual(
                    swe_setup.default_deepswe_tasks_path(),
                    tasks,
                )

    def test_missing_tasks_snapshot_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                swe_setup, "get_dependence_package_path", return_value=str(Path(tmp))
            ):
                self.assertIsNone(swe_setup.default_deepswe_tasks_path())

    def test_prepare_syncs_tasks_to_runner_subdirectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = root / "datasets" / "deepswe_v11" / "tasks"
            (tasks / "t1").mkdir(parents=True)
            (tasks / "t1" / "task.toml").write_text("x", encoding="utf-8")
            fake = mock.Mock()
            fake.sync_path.return_value = True
            with mock.patch.object(
                swe_setup, "get_dependence_package_path", return_value=str(root)
            ), mock.patch.object(swe_setup, "is_local_host", return_value=False):
                result = swe_setup.prepare_deepswe_tasks(
                    _deepswe_task(), fake, "10.20.30.50", "/runtime"
                )
            self.assertEqual(result, "/runtime/deepswe_v11_tasks")
            fake.sync_path.assert_called_once_with(
                str(tasks),
                "/runtime/deepswe_v11_tasks",
                excludes=("__pycache__", "*.pyc"),
                timeout=swe_setup.DEFAULT_SETUP_TIMEOUT_S,
            )

    def test_local_host_uses_snapshot_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = root / "datasets" / "deepswe_v11" / "tasks"
            (tasks / "t1").mkdir(parents=True)
            (tasks / "t1" / "task.toml").write_text("x", encoding="utf-8")
            fake = mock.Mock()
            with mock.patch.object(
                swe_setup, "get_dependence_package_path", return_value=str(root)
            ), mock.patch.object(swe_setup, "is_local_host", return_value=True):
                result = swe_setup.prepare_deepswe_tasks(
                    _deepswe_task(), fake, "127.0.0.1", "/runtime"
                )
            self.assertEqual(result, str(tasks))
            fake.sync_path.assert_not_called()


class DeepSweExampleYamlTests(unittest.TestCase):
    EXAMPLE = (
        Path(__file__).resolve().parent.parent
        / "e2e"
        / "xllm"
        / "examples"
        / "yaml_authoring"
        / "41_single_aisbench_deepswe_v11_dsv4.yaml"
    )

    def test_example_is_a_valid_deepswe_task(self):
        import yaml

        task = yaml.safe_load(self.EXAMPLE.read_text(encoding="utf-8"))
        self.assertTrue(is_aisbench_swebench_task(task))
        self.assertEqual(task["metrics"], "acc")
        acc = task["benchmark"]["acc"]
        self.assertEqual(acc["dataset"], "deepswe_v11")
        self.assertIn(acc["mode"], {"infer", "eval", "all"})
        self.assertTrue(acc["runner"]["host"])
        self.assertIn("runtime_container", acc["runner"])
        self.assertTrue(acc["filter_spec"])
        validate_aisbench_swebench_task(task)


class DeepSweOverlayTests(unittest.TestCase):
    """The DeepSWE adapter ships as a third_party overlay, not in-place
    edits to the external AISBench tree. The overlay must carry every module
    the pipeline imports, and applying it must be idempotent."""

    OVERLAY = Path(__file__).resolve().parents[2] / "third_party" / "aisbench_deepswe"
    INSTALL_SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "install_aisbench_deepswe.sh"

    def test_overlay_carries_all_modules(self):
        for rel in (
            "datasets/deepswe.py",
            "tasks/__init__.py",
            "tasks/deepswe_infer.py",
            "tasks/deepswe_eval.py",
            "tasks/utils.py",
            "tools/deepswe_agent_config.yaml",
        ):
            path = self.OVERLAY / rel
            self.assertTrue(path.is_file(), f"missing {path}")

    def test_overlay_install_is_idempotent(self):
        import shutil
        import subprocess

        if not self.INSTALL_SCRIPT.is_file():
            self.fail(f"missing {self.INSTALL_SCRIPT}")
        root = Path(tempfile.mkdtemp(prefix="deepswe_overlay_"))
        try:
            bench = root / "ais_bench" / "benchmark"
            (bench / "datasets").mkdir(parents=True)
            (bench / "tasks").mkdir(parents=True)
            # Mirror AISBench's real init shapes: the modules list, and the
            # lazy task dict followed by PEP 562 __getattr__/__dir__ — a naive
            # file-tail append lands inside __dir__ and is a SyntaxError.
            (bench / "datasets" / "__init__.py").write_text(
                "_DATASET_MODULES = [\n"
                '    "ais_bench.benchmark.datasets.swebench",\n'
                "]\n"
                "for _mod_name in _DATASET_MODULES:\n"
                "    try:\n"
                '        exec(f"from {_mod_name} import *", globals())\n'
                "    except ImportError:\n"
                "        pass\n",
                encoding="utf-8",
            )
            (bench / "tasks" / "__init__.py").write_text(
                "import importlib as _importlib\n"
                "from typing import Any\n"
                "\n"
                "_TASK_CLASS_MODULES: dict[str, str] = {\n"
                '    "SWEBenchInferTask": "ais_bench.benchmark.tasks.swebench.swebench_infer",\n'
                "}\n"
                "\n"
                "def __getattr__(name: str) -> Any:\n"
                "    return getattr(_importlib.import_module(_TASK_CLASS_MODULES[name]), name)\n"
                "\n"
                "def __dir__() -> list[str]:\n"
                "    return sorted(globals().keys())\n",
                encoding="utf-8",
            )
            (bench / "datasets" / "swebench.py").write_text(
                'DATASET_MAPPING = {\n    "full": "princeton-nlp/SWE-Bench",\n}\n',
                encoding="utf-8",
            )
            for _ in range(2):
                result = subprocess.run(
                    ["bash", str(self.INSTALL_SCRIPT), str(root)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            # The modified inits must stay importable.
            import ast

            for rel in (
                "datasets/__init__.py",
                "tasks/__init__.py",
                "datasets/swebench.py",
            ):
                ast.parse((bench / rel).read_text(encoding="utf-8"))
            datasets_init = (bench / "datasets" / "__init__.py").read_text()
            tasks_init = (bench / "tasks" / "__init__.py").read_text()
            swebench = (bench / "datasets" / "swebench.py").read_text()
            self.assertEqual(datasets_init.count("datasets.deepswe"), 1)
            self.assertEqual(tasks_init.count("DeepSWEInferTask"), 1)
            self.assertEqual(tasks_init.count("DeepSWEEvalTask"), 1)
            self.assertEqual(swebench.count("deepswe_verified"), 1)
            self.assertTrue((bench / "tasks" / "deepswe" / "deepswe_infer.py").is_file())
            self.assertTrue((bench / "tools" / "deepswe_agent_config.yaml").is_file())
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_external_aisbench_tree_is_pristine(self):
        """The shared dependence tree must never carry in-place DeepSWE edits.

        Registration rows live only in the overlay; a deepswe reference here
        means someone edited the shared tree again (the failure mode this
        refactor removed).
        """
        external = Path("/export/home/models/xllm_test_060/benchmark/ais_bench")
        if not external.is_dir():
            self.skipTest("external dependence tree not present")
        for rel in (
            "benchmark/datasets/__init__.py",
            "benchmark/tasks/__init__.py",
            "benchmark/datasets/swebench.py",
        ):
            text = (external / rel).read_text(encoding="utf-8")
            self.assertNotIn(
                "deepswe",
                text,
                f"external AISBench tree {external / rel} carries DeepSWE edits; "
                "use tools/install_aisbench_deepswe.sh overlay instead",
            )
        self.assertFalse(
            (external / "benchmark" / "tasks" / "deepswe").exists(),
            "external AISBench tree contains a deepswe task package",
        )

    def test_in_repo_aisbench_tree_is_pristine(self):
        """Same guard for the nested in-repo AISBench checkout."""
        nested = Path(__file__).resolve().parents[2] / "benchmark" / "ais_bench"
        if not nested.is_dir():
            self.skipTest("in-repo AISBench checkout not present")
        for rel in (
            "benchmark/datasets/__init__.py",
            "benchmark/tasks/__init__.py",
            "benchmark/datasets/swebench.py",
        ):
            text = (nested / rel).read_text(encoding="utf-8")
            self.assertNotIn("deepswe", text, f"{nested / rel} carries DeepSWE edits")
        self.assertFalse(
            (nested / "benchmark" / "tasks" / "deepswe").exists(),
            "in-repo AISBench tree contains a deepswe task package",
        )


class DeepSweSetupScriptTests(unittest.TestCase):
    """The x86 setup script must reinstall AISBench when DeepSWE is missing.

    Runner pythons often carry a stale site-packages ais_bench from older
    runs; the import check must therefore cover the DeepSWE classes too, or
    deepswe_v11 cases fail with ImportError inside the driver container.
    """

    def test_setup_import_check_includes_deepswe_tasks(self):
        script = swe_setup.setup_script_path()
        text = script.read_text(encoding="utf-8")
        self.assertIn(
            "from ais_bench.benchmark.tasks import SWEBenchInferTask, SWEBenchEvalTask, DeepSWEInferTask, DeepSWEEvalTask",
            text,
        )


class DeepSweRewardParsingTests(unittest.TestCase):
    """The verifier reward parser must accept every grader output shape."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        import re
        import sys

        utils_path = (
            Path(__file__).resolve().parents[2]
            / "third_party"
            / "aisbench_deepswe"
            / "tasks"
            / "utils.py"
        )
        source = utils_path.read_text(encoding="utf-8")
        match = re.search(
            r"^def parse_verifier_reward.*?(?=^def |\Z)", source, re.M | re.S
        )
        if match is None:
            raise AssertionError(
                f"parse_verifier_reward not found in {utils_path}"
            )
        namespace = {"json": json}
        exec(match.group(0), namespace)
        cls._parse = staticmethod(namespace["parse_verifier_reward"])

    def test_resolved_reward_json(self):
        result = self._parse(
            reward_json='{"reward": 1, "f2p": 1.0, "p2p": 1.0, "f2p_total": 5, "f2p_passed": 5}'
        )
        self.assertTrue(result["resolved"])
        self.assertFalse(result["crashed"])
        self.assertEqual(result["f2p_total"], 5)

    def test_unresolved_reward_json(self):
        result = self._parse(reward_json='{"reward": 0}')
        self.assertFalse(result["resolved"])
        self.assertFalse(result["crashed"])

    def test_crash_sentinel_txt(self):
        result = self._parse(reward_txt="-1")
        self.assertFalse(result["resolved"])
        self.assertTrue(result["crashed"])

    def test_no_output_is_crash(self):
        result = self._parse()
        self.assertFalse(result["resolved"])
        self.assertTrue(result["crashed"])


if __name__ == "__main__":
    unittest.main()
