"""DeepSWE (Datacurve v1.1) inference task: mini-swe-agent inside task images.

The agent works directly in the prebuilt task container (cwd=/app, task
instruction as prompt). After submission the instance's collect hook is
replayed — ``git diff <base_commit> HEAD`` — and stored as model_patch,
keeping the prediction file compatible with the SWE-bench postprocess.
"""

import concurrent.futures
import json
import os
import os.path as osp
import sys
from pathlib import Path

from mmengine.config import ConfigDict
from mmengine.utils import mkdir_or_exist

from ais_bench.benchmark.registry import TASKS
from ais_bench.benchmark.tasks.base import BaseTask, TaskStateManager
from ais_bench.benchmark.utils.config import build_dataset_from_cfg
from ais_bench.benchmark.utils.core.abbr import (
    get_infer_output_path,
    model_abbr_from_cfg,
    task_abbr_from_cfg,
)
from ais_bench.benchmark.utils.logging.exceptions import (
    AISBenchImportError,
    AISBenchValueError,
)
from ais_bench.benchmark.utils.logging.error_codes import SWEB_CODES
from ais_bench.benchmark.tasks.swebench.utils import (
    DEFAULT_LITELLM_TIMEOUT,
    ensure_swebench_docker_images,
)
from ais_bench.benchmark.tasks.deepswe.utils import (
    DEFAULT_AGENT_TIMEOUT_S,
    add_deepswe_session_label_to_run_args,
    cleanup_deepswe_containers,
    collect_model_patch,
    get_deepswe_docker_image_name,
    make_deepswe_session_id,
    read_model_patch,
    DEEPSWE_WORKDIR,
)


def _get_minisweagent_config(model_cfg: ConfigDict) -> dict:
    model_name = model_cfg.get("model") or model_cfg.get("model_name") or ""
    if model_cfg.get("url") and model_name:
        model_name = f"hosted_vllm/{model_name}"
    model_type = getattr(model_cfg.get("type"), "__name__", None) or (
        model_cfg.get("type", "") if isinstance(model_cfg.get("type"), str) else ""
    )
    if isinstance(model_type, str):
        model_type = model_type.split(".")[-1]
    model_kwargs = dict(model_cfg.get("generation_kwargs", {}))
    model_kwargs.setdefault("timeout", DEFAULT_LITELLM_TIMEOUT)
    if model_cfg.get("api_key"):
        model_kwargs["api_key"] = model_cfg["api_key"]
    if model_cfg.get("url"):
        model_kwargs["api_base"] = model_cfg["url"]
    model_class = "litellm"
    if "openrouter" in (model_type or "").lower():
        model_class = "openrouter"
    return {
        "model": {
            "model_name": model_name,
            "model_class": model_class,
            "model_kwargs": model_kwargs,
            "cost_tracking": "ignore_errors",
        }
    }


class _DeepSweProgressManager:
    def __init__(self, task_state_manager: TaskStateManager, total: int):
        self._tsm = task_state_manager
        self._total = total
        self._finish_count = 0

    def on_instance_start(self, instance_id: str) -> None:
        self._tsm.update_task_state(
            {
                "status": "inferencing",
                "finish_count": self._finish_count,
                "total_count": self._total,
                "progress_description": "DeepSWE infer",
                "other_kwargs": {"current": instance_id},
            }
        )

    def update_instance_status(self, instance_id: str, message: str) -> None:
        self._tsm.update_task_state(
            {
                "status": "inferencing",
                "finish_count": self._finish_count,
                "total_count": self._total,
                "progress_description": "DeepSWE infer",
                "other_kwargs": {"current": instance_id, "message": message},
            }
        )

    def on_instance_end(self, instance_id, exit_status=None):
        self._finish_count += 1
        self._tsm.update_task_state(
            {
                "status": "inferencing",
                "finish_count": self._finish_count,
                "total_count": self._total,
                "progress_description": "DeepSWE infer",
            }
        )

    def on_uncaught_exception(self, instance_id: str, exception: Exception) -> None:
        self.on_instance_end(instance_id, f"Uncaught {type(exception).__name__}")


def _run_agent(agent, env, task: str) -> dict:
    import queue
    import threading

    result_queue: queue.Queue = queue.Queue()

    def run_agent() -> None:
        try:
            result_queue.put(("result", agent.run(task)))
        except Exception as e:
            result_queue.put(("exception", e))

    def wait_until_stopped() -> None:
        wait = getattr(env, "wait_until_stopped", None)
        if wait is None:
            return
        wait()
        result_queue.put(
            ("exception", RuntimeError("Environment stopped before agent finished"))
        )

    threading.Thread(target=run_agent, daemon=True).start()
    threading.Thread(target=wait_until_stopped, daemon=True).start()
    kind, value = result_queue.get()
    if kind == "result":
        return value
    raise value


@TASKS.register_module()
class DeepSWEInferTask(BaseTask):
    """Run mini-swe-agent on DeepSWE tasks; write model_patch predictions."""

    name_prefix = "DeepSWEInfer"
    log_subdir = "logs/infer"
    output_subdir = "predictions"

    def __init__(self, cfg: ConfigDict):
        super().__init__(cfg)

    def get_command(self, cfg_path: str, template: str) -> str:
        sys.path.append(os.getcwd())
        return template.format(task_cmd=f"{sys.executable} {osp.abspath(__file__)} {cfg_path}")

    def run(self, task_state_manager: TaskStateManager):
        self.task_state_manager = task_state_manager
        self.logger.info("DeepSWEInferTask %s", task_abbr_from_cfg(self.cfg))

        try:
            from minisweagent.agents.default import DefaultAgent
            from minisweagent.config import get_config_from_spec
            from minisweagent.environments import get_environment
            from minisweagent.models import get_model
            from minisweagent.utils.serialize import recursive_merge
        except ImportError as e:
            raise AISBenchImportError(
                SWEB_CODES.MINISWEAGENT_IMPORT_ERROR,
                "DeepSWEInferTask requires mini-swe-agent (AISBench fork). "
                "Install from: https://github.com/AISBench/mini-swe-agent",
            ) from e

        dataset_cfg = self.dataset_cfgs[0]
        dataset = build_dataset_from_cfg(
            dataset_cfg, task_state_manager=task_state_manager
        )
        test_data = dataset.test
        instances = list(test_data)

        model_abbr = model_abbr_from_cfg(self.model_cfg)
        out_path = get_infer_output_path(
            self.model_cfg,
            dataset_cfg,
            osp.join(self.work_dir, self.output_subdir),
            file_extension="json",
        )
        mkdir_or_exist(osp.dirname(out_path))
        out_dir = Path(osp.splitext(out_path)[0])
        out_dir.mkdir(parents=True, exist_ok=True)

        existing_preds: dict = {}
        if osp.isfile(out_path):
            try:
                with open(out_path, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    existing_preds = data
            except (json.JSONDecodeError, OSError):
                pass
        existing_ids = set(existing_preds.keys())
        instances = [i for i in instances if i["task_id"] not in existing_ids]
        if existing_ids:
            self.logger.info("Reuse: skipping %d already-done tasks", len(existing_ids))
        if not instances:
            self.logger.info("All tasks already done, nothing to run.")
            return

        ensure_swebench_docker_images(
            instances,
            self.logger,
            get_deepswe_docker_image_name,
            task_label="deepswe-infer",
        )

        base_config = self._load_agent_config(get_config_from_spec)
        our_config = _get_minisweagent_config(self.model_cfg)
        model_name = (our_config.get("model") or {}).get("model_name") or ""
        if not model_name.strip():
            raise AISBenchValueError(
                SWEB_CODES.MODEL_NOT_SET,
                "No model set for DeepSWE infer. Set models[0]['model'] / ['url'] / ['api_key'].",
            )
        our_config.setdefault("environment", {})["environment_class"] = "docker"
        base_config = recursive_merge(base_config, our_config)
        if dataset_cfg.get("step_limit") is not None:
            base_config.setdefault("agent", {})["step_limit"] = dataset_cfg["step_limit"]

        session_id = make_deepswe_session_id()
        add_deepswe_session_label_to_run_args(base_config, session_id)

        progress_manager = _DeepSweProgressManager(task_state_manager, len(instances))
        task_state_manager.update_task_state(
            {
                "status": "inferencing",
                "total_count": len(instances),
                "finish_count": 0,
                "progress_description": "DeepSWE infer",
            }
        )

        workers = self.model_cfg.get("batch_size", 1)
        import threading

        output_lock = threading.Lock()

        def process_task(instance: dict) -> None:
            task_id = instance["task_id"]
            progress_manager.on_instance_start(task_id)
            env = None
            exit_status = None
            patch = ""
            try:
                env_config = dict(base_config.get("environment") or {})
                env_config["image"] = instance["docker_image"]
                env_config["cwd"] = DEEPSWE_WORKDIR
                agent_timeout = float(
                    instance.get("agent_timeout_sec") or DEFAULT_AGENT_TIMEOUT_S
                )
                env_config.setdefault("container_timeout", f"{int(agent_timeout)}s")
                env_config.setdefault(
                    "run_args",
                    ["--rm", "--network", "none"],
                )
                env = get_environment(env_config)
                agent = DefaultAgent(
                    get_model(config=base_config.get("model", {})),
                    env,
                    **(base_config.get("agent") or {}),
                )
                progress_manager.update_instance_status(
                    task_id, "Agent running"
                )
                try:
                    info = _run_agent(agent, env, instance["instruction"])
                    exit_status = info.get("exit_status")
                except Exception as agent_exc:
                    # LimitsExceeded / step limit / container death: the agent's
                    # work so far is still gradable, so capture exit status and
                    # fall through to patch collection.
                    exit_status = type(agent_exc).__name__
            finally:
                # Collect the change set however the agent ended (submitted or
                # aborted): git diff base..HEAD covers both committed and
                # uncommitted work.
                try:
                    if env is not None:
                        patch = read_model_patch(env.container_id)
                        if not patch:
                            collect_model_patch(
                                env.container_id,
                                instance.get("base_commit") or "HEAD",
                            )
                            patch = read_model_patch(env.container_id)
                        env.cleanup()
                except Exception:
                    self.logger.warning(
                        "Failed to collect model.patch for %s", task_id, exc_info=True
                    )
                if env is not None:
                    with output_lock:
                        merged = dict(existing_preds)
                        merged[task_id] = {
                            "task_id": task_id,
                            "instance_id": task_id,
                            "model_name_or_path": model_name,
                            "exit_status": exit_status,
                            "model_patch": patch,
                        }
                        with open(out_path, "w", encoding="utf-8") as f:
                            json.dump(merged, f, indent=2, ensure_ascii=False)
                            f.write("\n")
            if exit_status is not None:
                progress_manager.on_instance_end(task_id, exit_status)

        def run_executor():
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
            try:
                futures = {
                    executor.submit(process_task, inst): inst["task_id"]
                    for inst in instances
                }
                try:
                    for future in concurrent.futures.as_completed(futures):
                        try:
                            future.result()
                        except concurrent.futures.CancelledError:
                            pass
                except KeyboardInterrupt:
                    for future in futures:
                        if not future.running() and not future.done():
                            future.cancel()
                    raise
            finally:
                executor.shutdown(wait=True)
                cleanup_deepswe_containers(session_id=session_id)

        try:
            run_executor()
        except KeyboardInterrupt:
            cleanup_deepswe_containers(session_id=session_id)
            self.logger.info(
                "Interrupted: cleaned up DeepSWE containers for session %s",
                session_id,
            )
            raise

    @staticmethod
    def _load_agent_config(get_config_from_spec) -> dict:
        """Resolve deepswe.yaml from the fork's builtin dir or the AISBench tree.

        The template ships inside the AISBench source (tools/deepswe_agent_config.yaml);
        setup copies it into the fork's config/benchmarks when syncing. Either
        location works, whichever is found first.
        """
        import os as _os

        try:
            return dict(get_config_from_spec("deepswe.yaml"))
        except FileNotFoundError:
            pass
        import yaml as _yaml

        from ais_bench.benchmark.tasks.deepswe import __file__ as _module_path

        candidates = [
            Path(_module_path).resolve().parents[2]
            / "tools"
            / "deepswe_agent_config.yaml",
            Path(_os.environ.get("DEEPSWE_AGENT_CONFIG", "")),
        ]
        for candidate in candidates:
            if candidate.is_file():
                return _yaml.safe_load(candidate.read_text(encoding="utf-8"))
        raise FileNotFoundError(
            "deepswe agent config not found: expected the mini-swe-agent fork's "
            "config/benchmarks/deepswe.yaml or AISBench tools/deepswe_agent_config.yaml"
        )


def main():
    import argparse
    import os
    import threading
    import time

    from mmengine.config import Config
    from ais_bench.benchmark.utils.logging import AISLogger

    parser = argparse.ArgumentParser(description="DeepSWE Infer")
    parser.add_argument("config", help="Config file path")
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    task_state_manager = TaskStateManager(
        tmp_path=os.path.join(cfg["work_dir"], "status_tmp"),
        task_name=task_abbr_from_cfg(cfg),
        is_debug=cfg["cli_args"]["debug"],
    )
    manager_t = threading.Thread(target=task_state_manager.launch, args=())
    manager_t.start()
    task_state_manager.update_task_state(
        {
            "status": "start",
            "task_log_path": os.path.join(
                "logs/infer/", f"{task_abbr_from_cfg(cfg)}.out"
            ),
        }
    )
    start_time = time.perf_counter()
    try:
        task = DeepSWEInferTask(cfg)
        task.run(task_state_manager)
    except KeyboardInterrupt:
        task_state_manager.update_task_state({"status": "cancelled"})
        AISLogger().info("DeepSWE inference interrupted by user")
        os._exit(130)
    except Exception:
        task_state_manager.update_task_state({"status": "error"})
        raise
    end_time = time.perf_counter()
    AISLogger().info("DeepSWE infer time: %.2fs", end_time - start_time)
    task_state_manager.update_task_state({"status": "finish"})
    manager_t.join()
    return 0


if __name__ == "__main__":
    sys.exit(main())
