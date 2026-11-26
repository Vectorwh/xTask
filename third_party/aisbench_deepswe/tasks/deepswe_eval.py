"""DeepSWE (Datacurve v1.1) evaluation task.

Replays the Harbor verifier semantics of DeepSWE v1.1 in a separate
container per task: a pristine container is started from the same task
image (no network), the task's tests/ directory plus the agent's
model.patch are copied in, ``tests/test.sh`` runs the suites and the
shared grader writes ``/logs/verifier/reward.json``. ``reward == 1``
counts as resolved.
"""

import json
import os
import os.path as osp
import signal
import sys
import time
from pathlib import Path

from mmengine.config import ConfigDict
from mmengine.utils import mkdir_or_exist

from ais_bench.benchmark.registry import TASKS
from ais_bench.benchmark.tasks.base import BaseTask, TaskStateManager
from ais_bench.benchmark.utils.config import build_dataset_from_cfg
from ais_bench.benchmark.utils.core.abbr import (
    dataset_abbr_from_cfg,
    get_infer_output_path,
    model_abbr_from_cfg,
    task_abbr_from_cfg,
)
from ais_bench.benchmark.utils.logging.exceptions import (
    FileOperationError,
)
from ais_bench.benchmark.utils.logging.error_codes import SWEB_CODES
from ais_bench.benchmark.tasks.swebench.utils import ensure_swebench_docker_images
from ais_bench.benchmark.tasks.deepswe.utils import (
    DEFAULT_VERIFIER_TIMEOUT_S,
    ARTIFACTS_DIR,
    TESTS_DIR,
    VERIFIER_DIR,
    cleanup_deepswe_containers,
    docker_cp,
    docker_exec,
    docker_read_file,
    docker_run_container,
    get_deepswe_docker_image_name,
    make_deepswe_session_id,
    parse_verifier_reward,
)

KEY_INSTANCE_ID = "instance_id"


class _DeepSweEvalProgressManager:
    def __init__(self, task_state_manager: TaskStateManager, total: int):
        self._tsm = task_state_manager
        self._total = total
        self._finish_count = 0
        self._resolved = 0

    def update(self, message: str, *, resolved_delta: int = 0) -> None:
        self._finish_count += 1
        self._resolved += resolved_delta
        self._tsm.update_task_state(
            {
                "status": "eval",
                "finish_count": self._finish_count,
                "total_count": self._total,
                "resolved_count": self._resolved,
                "accuracy": (
                    self._resolved / self._total if self._total else 0.0
                ),
                "progress_description": "DeepSWE verifier",
                "other_kwargs": {"message": message},
            }
        )


@TASKS.register_module()
class DeepSWEEvalTask(BaseTask):
    """Grade DeepSWE model_patch predictions with the tasks' own verifiers."""

    name_prefix = "DeepSWEEval"
    log_subdir = "logs/eval"
    output_subdir = "results"

    def __init__(self, cfg: ConfigDict):
        super().__init__(cfg)

    def get_command(self, cfg_path: str, template: str) -> str:
        return template.format(
            task_cmd=f"{sys.executable} {osp.abspath(__file__)} {cfg_path}"
        )

    def run(self, task_state_manager: TaskStateManager):
        self.task_state_manager = task_state_manager
        self.logger.info("DeepSWEEvalTask %s", task_abbr_from_cfg(self.cfg))

        dataset_cfg = self.dataset_cfgs[0]
        model_abbr = model_abbr_from_cfg(self.model_cfg)
        dataset_abbr = dataset_abbr_from_cfg(dataset_cfg)

        dataset = build_dataset_from_cfg(
            dataset_cfg, task_state_manager=task_state_manager
        )
        instances = list(dataset.test)

        pred_path = get_infer_output_path(
            self.model_cfg,
            dataset_cfg,
            osp.join(self.work_dir, "predictions"),
            file_extension="json",
        )
        if not osp.isfile(pred_path):
            raise FileOperationError(
                SWEB_CODES.PREDICTIONS_FILE_NOT_FOUND,
                f"Predictions file not found: {pred_path}. Run infer first.",
            )
        with open(pred_path, encoding="utf-8") as f:
            raw_preds = json.load(f)
        if isinstance(raw_preds, dict):
            predictions = {
                p[KEY_INSTANCE_ID]: p for p in raw_preds.values() if isinstance(p, dict)
            }
        else:
            predictions = {
                p[KEY_INSTANCE_ID]: p for p in raw_preds if isinstance(p, dict)
            }
        for p in predictions.values():
            p.setdefault("model_name_or_path", dataset_abbr)

        out_path = get_infer_output_path(
            self.model_cfg,
            dataset_cfg,
            osp.join(self.work_dir, self.output_subdir),
            file_extension="json",
        )
        mkdir_or_exist(osp.dirname(out_path))
        report_dir = osp.dirname(out_path)

        # Only evaluate tasks with predictions; skip empty patches (graded 0 by construction).
        evaluable = [
            inst
            for inst in instances
            if inst["task_id"] in predictions
            and (predictions[inst["task_id"]].get("model_patch") or "").strip()
        ]
        empty_ids = sorted(
            inst["task_id"]
            for inst in instances
            if inst["task_id"] in predictions
            and not (predictions[inst["task_id"]].get("model_patch") or "").strip()
        )

        ensure_swebench_docker_images(
            evaluable,
            self.logger,
            get_deepswe_docker_image_name,
            task_label="deepswe-eval",
        )

        task_state_manager.update_task_state(
            {
                "status": "eval",
                "finish_count": 0,
                "total_count": len(instances),
                "resolved_count": 0,
                "accuracy": 0.0,
                "progress_description": "DeepSWE verifier",
            }
        )

        session_id = make_deepswe_session_id()

        def _on_interrupt(signum, frame):
            self.logger.info(
                "Interrupted: cleaning up DeepSWE eval containers (session %s)",
                session_id,
            )
            cleanup_deepswe_containers(session_id=session_id)
            os._exit(128 + (2 if signum == signal.SIGINT else 15))

        prev_handlers = (
            signal.signal(signal.SIGINT, _on_interrupt),
            signal.signal(signal.SIGTERM, _on_interrupt),
        )

        per_task = {}
        try:
            progress = _DeepSweEvalProgressManager(task_state_manager, len(instances))
            for inst in evaluable:
                task_id = inst["task_id"]
                result = self._verify_one(inst, predictions[task_id], session_id)
                per_task[task_id] = result
                progress.update(
                    f"{task_id}: {'resolved' if result['resolved'] else 'unresolved'}",
                    resolved_delta=1 if result["resolved"] else 0,
                )
        finally:
            signal.signal(signal.SIGINT, prev_handlers[0])
            signal.signal(signal.SIGTERM, prev_handlers[1])
            cleanup_deepswe_containers(session_id=session_id)

        for task_id in empty_ids:
            per_task[task_id] = {
                "resolved": False,
                "reward": 0,
                "crashed": False,
                "reason": "empty_patch",
            }
        for inst in instances:
            if inst["task_id"] not in per_task:
                per_task[inst["task_id"]] = {
                    "resolved": False,
                    "reward": 0,
                    "crashed": False,
                    "reason": "no_prediction",
                }

        resolved_ids = sorted(t for t, r in per_task.items() if r["resolved"])
        unresolved_ids = sorted(t for t, r in per_task.items() if not r["resolved"])
        total = len(per_task)
        report = {
            "total_instances": total,
            "resolved_instances": len(resolved_ids),
            "unresolved_instances": len(unresolved_ids),
            "resolved_rate": (len(resolved_ids) / total) if total else 0.0,
            "resolved_ids": resolved_ids,
            "unresolved_ids": unresolved_ids,
            "empty_patch_ids": empty_ids,
            "per_task": per_task,
            "dataset": dataset_abbr,
            "model": model_abbr,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")
        self.logger.info(
            "DeepSWE eval finished: %d/%d resolved (rate=%.4f)",
            len(resolved_ids),
            total,
            report["resolved_rate"],
        )
        task_state_manager.update_task_state(
            {
                "status": "finish",
                "accuracy": report["resolved_rate"],
                "progress_description": "DeepSWE verifier",
            }
        )

    def _verify_one(self, instance: dict, prediction: dict, session_id: str) -> dict:
        task_id = instance["task_id"]
        task_dir = Path(instance["task_dir"])
        tests_dir = task_dir / "tests"
        container = f"deepswe-eval-{session_id}-{task_id}"[: 63]
        image = instance["docker_image"]
        verifier_timeout = int(
            float(
                instance.get("verifier_timeout_sec") or DEFAULT_VERIFIER_TIMEOUT_S
            )
        )
        try:
            docker_run_container(
                image,
                container,
                session_id=session_id,
                cpus=instance.get("cpus", 2),
                memory_mb=instance.get("memory_mb", 8192),
                network_none=True,
            )
            prep = docker_exec(
                container,
                f"mkdir -p {VERIFIER_DIR} {ARTIFACTS_DIR} {TESTS_DIR}",
                timeout=120,
            )
            if prep.returncode != 0:
                return {
                    "resolved": False,
                    "reward": 0,
                    "crashed": True,
                    "reason": f"verifier_prep_failed: {prep.stderr.strip()[:200]}",
                }
            # Verifier inputs: tests/ contents + the agent's model.patch.
            # /tests already exists, so docker cp copies *into* it.
            docker_cp(f"{tests_dir}/.", f"{container}:{TESTS_DIR}/")
            patch_local = Path(osp.join(self.work_dir, "deepswe_patches", f"{task_id}.patch"))
            patch_local.parent.mkdir(parents=True, exist_ok=True)
            patch_local.write_text(
                prediction.get("model_patch") or "", encoding="utf-8"
            )
            docker_cp(str(patch_local), f"{container}:{ARTIFACTS_DIR}/model.patch")
            docker_exec(
                container,
                f"chmod -R a+rx {TESTS_DIR}",
                timeout=120,
            )
            docker_exec(
                container,
                f"bash {TESTS_DIR}/test.sh",
                timeout=verifier_timeout + 600,
            )
            reward_json = docker_read_file(container, f"{VERIFIER_DIR}/reward.json")
            reward_txt = docker_read_file(container, f"{VERIFIER_DIR}/reward.txt")
            return parse_verifier_reward(reward_json, reward_txt)
        except Exception as e:
            return {
                "resolved": False,
                "reward": 0,
                "crashed": True,
                "reason": f"verifier_error: {type(e).__name__}: {str(e)[:200]}",
            }
        finally:
            try:
                import subprocess

                subprocess.run(
                    ["docker", "rm", "-f", container],
                    capture_output=True,
                    timeout=120,
                )
            except Exception:
                pass


def main():
    import argparse
    import threading

    from mmengine.config import Config

    parser = argparse.ArgumentParser(description="DeepSWE Eval")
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
                "logs/eval/", f"{task_abbr_from_cfg(cfg)}.out"
            ),
        }
    )
    start_time = time.perf_counter()
    try:
        task = DeepSWEEvalTask(cfg)
        task.run(task_state_manager)
    except KeyboardInterrupt:
        task_state_manager.update_task_state({"status": "cancelled"})
        os._exit(130)
    except Exception:
        task_state_manager.update_task_state({"status": "error"})
        raise
    end_time = time.perf_counter()
    task_state_manager.update_task_state(
        {
            "status": "finish",
            "time_cost": end_time - start_time,
            "progress_description": "DeepSWE verifier",
        }
    )
    manager_t.join()
    return 0


if __name__ == "__main__":
    sys.exit(main())
