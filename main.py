import os
import sys
import logging
import faulthandler
import traceback

from xtask.utils.logger import init_logger
from xtask.utils import get_host_ip
from xtask.utils.arg_parser import ArgumentChecker
from xtask.utils.config_parser import get_xtask_config_data
from xtask.utils.openme import OpenMeClient
from xtask.tasks.task_parser import get_tasks
from xtask.tasks.parameter_search import (
    resolve_para_set_strategy,
    run_tpe_parameter_search,
)
from xtask.tasks.assessment_report import create_assessment_reporter
from xtask.tasks.auto_assessment import process_auto_assessment
from xtask.tasks.execution_workflow import TaskExecutionWorkflow
from xtask.core.scheduler import (
    close_scheduler_session,
    run_scheduler,
    run_scheduler_session_trial,
    start_scheduler_session,
)

def report_benchmark_if_available(result):
    """Invoke the optional bench-reporter without changing xTask behavior.

    Upload is opt-in via XTASK_BENCH_REPORT (default off) so routine debug
    runs never reach the dashboard. Enable with XTASK_BENCH_REPORT=1 for
    daily or release executions.
    """
    import os
    enabled = os.environ.get("XTASK_BENCH_REPORT", "").strip().lower()
    if enabled not in ("1", "true", "on", "yes"):
        return
    project_root = os.path.dirname(os.path.abspath(__file__))
    plugin_roots = [
        os.path.join(project_root, "third_party", "bench-reporter"),
        os.path.join(project_root, "bench-reporter"),
    ]
    plugin_root = next((p for p in plugin_roots if os.path.isdir(p)), None)
    if plugin_root is None:
        return
    if not os.path.isfile(os.path.join(plugin_root, "reporter.py")):
        logging.warning("bench-reporter directory exists but reporter.py is missing: %s", plugin_root)
        return
    try:
        if plugin_root not in sys.path:
            sys.path.insert(0, plugin_root)
        from bench_reporter.integration import report_xtask_result
        from xtask.utils.secrets import redact_tree
        result = redact_tree(result)
        task_config = result.get("task_config", {}) if isinstance(result, dict) else {}

        # TODO: get device_type and engine_version from environment
        task_config.setdefault("device_type", "A3")
        from xtask.benchmarks.asr.config import is_asr_task
        if is_asr_task(task_config):
            from xtask.benchmarks.asr.reporting import report_to_dashboard
            report_to_dashboard(result, task_config)
        else:
            task_config.setdefault("engine_version", "main")
            report_xtask_result(result, task_config)
    except Exception as exc:
        logging.warning("Optional bench-reporter integration failed: %s", exc)

def run_task(current_task_key, output_path, args, scheduler_session=None):
    """Run one task, reusing the service lifecycle only for auto_assess."""
    if getattr(args, 'assess_test_type', None) == 'auto_assess':
        if scheduler_session is None:
            scheduler_session = start_scheduler_session(
                current_task_key, output_path, args
            )
        result = run_scheduler_session_trial(
            scheduler_session, current_task_key, output_path
        )
        return result, scheduler_session

    return run_scheduler(current_task_key, output_path, args), scheduler_session


def run_task_workflow(args, xtask_config, openme_client, para_strategy=None):
    """Build and execute the normal/exhaustive/auto-assess task workflow."""
    workflow = TaskExecutionWorkflow(
        args=args,
        xtask_config=xtask_config,
        openme_client=openme_client,
        para_strategy=para_strategy,
        task_loader=get_tasks,
        task_executor=run_task,
        auto_assessor=process_auto_assessment,
        reporter_factory=create_assessment_reporter,
        session_closer=close_scheduler_session,
        report_benchmark=report_benchmark_if_available,
    )
    return workflow.run()


def run_validated_workflow(args, xtask_config):
    """Dispatch validated CLI arguments to TPE or the task queue workflow."""
    openme_client = OpenMeClient(
        getattr(args, "jdme_version", None) or "main",
        getattr(args, "jdme_device", None) or "A3-ARM",
        getattr(args, "host_addr", None) or get_host_ip(),
    )
    # CLI 覆盖发送群/机器人（换群/换机器人无需改配置文件）
    group_id = getattr(args, "jdme_group_id", None)
    robot_id = getattr(args, "jdme_robot_id", None)
    if group_id:
        openme_client.set_group_id(group_id)
    if robot_id:
        openme_client.dataMap["params"]["robotId"] = robot_id
    assess_test_type = getattr(args, "assess_test_type", None)
    para_strategy = None
    if assess_test_type == "para_set":
        para_strategy = resolve_para_set_strategy(args)

    if assess_test_type == "para_set" and para_strategy == "tpe":
        run_tpe_parameter_search(
            args=args,
            openme_client=openme_client,
            run_trial=run_scheduler,
        )
        return

    workflow_success = run_task_workflow(
        args,
        xtask_config,
        openme_client,
        para_strategy=para_strategy,
    )

    # 发送京me通报（--jdme_notify 显式开启）
    if getattr(args, "jdme_notify", False):
        openme_client.SendJUEMsgCard(args=args)
    return workflow_success


def parse_and_validate_arguments():
    """Parse CLI input and return it together with validation and config."""
    checker = ArgumentChecker()
    args = checker.parse_arguments()
    args_result = checker.validate_arguments(args)
    checker.print_validation_result(args_result)
    logging.debug("args_result is: %s", args_result)
    return args, args_result, get_xtask_config_data()


def _enable_faulthandler():
    """Register SIGSEGV/SIGABRT handlers so crashes during execution print a
    Python traceback.  Output goes to stderr by default; set XTASK_FAULT_LOG
    to also dump to a file (survives terminal close / CI log truncation).

    Note: interpreter-teardown segfaults are prevented separately by calling
    os._exit() at the end of main() — see the comment there for the GDB
    core-dump analysis that motivated it.
    """
    fault_log_path = os.environ.get("XTASK_FAULT_LOG", "").strip()
    fault_file = None
    if fault_log_path:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(fault_log_path)), exist_ok=True)
            fault_file = open(fault_log_path, "a", encoding="utf-8")
        except OSError:
            fault_file = None
    faulthandler.enable(file=fault_file or sys.stderr)


def _hard_exit(exit_code):
    """Immediately terminate the process, skipping interpreter teardown.

    Wrapped in a function so unit tests can mock it — calling os._exit
    directly would kill the pytest runner. See main() for the rationale.
    """
    os._exit(exit_code)


def main():
    """CLI entry point."""
    exit_code = 0
    try:
        _enable_faulthandler()
        init_logger()
        args, args_result, xtask_config = parse_and_validate_arguments()
        if not args_result.is_valid:
            exit_code = 1
        else:
            workflow_success = run_validated_workflow(args, xtask_config)
            if workflow_success is False:
                logging.error("One or more tasks failed; exiting with status 1")
                exit_code = 1
    except SystemExit as exc:
        # Honor sys.exit() codes raised from within the workflow.
        exit_code = exc.code if isinstance(exc.code, int) else 1
    except Exception as error:
        logging.error("Unhandled exception: %s", error)
        traceback.print_exc()
        exit_code = 1

    # Flush everything, then hard-exit to skip interpreter teardown.
    #
    # Rationale (GDB core-dump analysis 2026-12): the process segfaulted
    # during teardown — a C extension .so was dlclose'd (unmapped) while a
    # dangling function pointer still pointed into it (crash PC was at an
    # unmapped address; return address was NULL). This is a classic CPython
    # module-finalization race that does not affect any computed results.
    # os._exit() bypasses finalization entirely, eliminating the crash.
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        logging.shutdown()
    except Exception:
        pass
    _hard_exit(exit_code)


if __name__ == "__main__":
    main()
