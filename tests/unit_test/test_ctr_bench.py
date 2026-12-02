"""CTR 基准测试模块 (xtask.benchmarks.ctr_bench) 单元测试。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from xtask.benchmarks.ctr_bench import generate_ctr_bench_script as gen
from xtask.benchmarks.ctr_bench import ctr_bench_postprocess as post


class GetCtrBenchParamsTests(unittest.TestCase):
    def _task_config(self, **overrides):
        config = {
            "host_addr": "127.0.0.1",
            "port": 9010,
            "model_path": "/mnt/models/ctr",
            "served_model_name": "ctr-model",
            "metrics": ["acc", "perf"],
            "benchmark": {
                "acc": {"request_count": 50, "batch_size": 2},
                "perf": {
                    "request_count": 500,
                    "batch_size": 4,
                    "concurrency": 8,
                },
            },
        }
        config.update(overrides)
        return config

    def test_defaults(self):
        params = gen._get_ctr_bench_params(
            {"model_path": "/m", "served_model_name": "n"}
        )
        self.assertEqual(params["host_addr"], "127.0.0.1")
        self.assertEqual(params["port"], 9010)
        self.assertEqual(params["request_count"], 100)
        self.assertEqual(params["batch_size"], 1)
        self.assertEqual(params["perf_request_count"], 1000)
        self.assertEqual(params["concurrency"], 1)

    def test_overrides(self):
        params = gen._get_ctr_bench_params(self._task_config())
        self.assertEqual(params["request_count"], 50)
        self.assertEqual(params["batch_size"], 2)
        self.assertEqual(params["perf_request_count"], 500)
        self.assertEqual(params["perf_batch_size"], 4)
        self.assertEqual(params["concurrency"], 8)

    def test_host_0_0_0_0_normalized(self):
        params = gen._get_ctr_bench_params(
            self._task_config(host_addr="0.0.0.0")
        )
        self.assertEqual(params["host_addr"], "127.0.0.1")

    def test_benchmark_target_proxy_port(self):
        """benchmark_target_service=9n_proxy 时端口切换到 proxy 端口。"""
        with mock.patch(
            "xtask.serv_fmk.ctr_serv.generate_ctr_serv."
            "get_ctr_benchmark_endpoint",
            return_value=("127.0.0.1", 9011),
        ):
            params = gen._get_ctr_bench_params(
                self._task_config(benchmark_target_service="9n_proxy")
            )
        self.assertEqual(params["port"], 9011)
        self.assertEqual(params["host_addr"], "127.0.0.1")


class GenerateCtrBenchScriptTests(unittest.TestCase):
    def _task_config(self, metrics=("acc", "perf")):
        return {
            "host_addr": "127.0.0.1",
            "port": 9010,
            "model_path": "/mnt/models/ctr",
            "served_model_name": "ctr-model",
            "metrics": list(metrics),
            "benchmark": {
                "acc": {"request_count": 10, "batch_size": 1},
                "perf": {"request_count": 100, "batch_size": 1},
            },
        }

    def _generate(self, output_dir, metrics=("acc", "perf")):
        return gen.generate_ctr_bench_script(
            self._task_config(metrics), str(output_dir)
        )

    def test_generates_python_and_shell_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._generate(tmp)
            py_script = Path(tmp) / "ctr_bench_test.py"
            sh_script = Path(tmp) / "run_ctr_test.sh"
            self.assertTrue(py_script.exists())
            self.assertTrue(sh_script.exists())
            self.assertTrue(os.access(sh_script, os.X_OK))
            self.assertIn("run_ctr_test.sh", cmd)
            self.assertTrue(cmd.startswith("bash "))

    def test_proto_files_copied_to_output(self):
        """内联 proto 文件复制到输出目录 protos/ 子目录。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            for proto_file in gen._INLINE_PROTO_FILES:
                proto_path = Path(tmp) / "protos" / proto_file
                self.assertTrue(
                    proto_path.exists(),
                    f"proto file not copied: {proto_file}",
                )

    def test_acc_test_called_when_acc_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("acc",))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("def run_acc_test()", content)
            self.assertIn("check_score", content)
            self.assertIn("ctr_acc_result.json", content)
            # main 入口调用 acc
            main_body = content.split("if __name__")[1]
            self.assertIn("acc_ok = run_acc_test()", main_body)
            # perf 未被调用
            self.assertNotIn("run_perf_test()", main_body)

    def test_perf_test_called_when_perf_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("perf",))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("def run_perf_test()", content)
            self.assertIn("ctr_perf_result.json", content)
            # main 入口调用 perf
            main_body = content.split("if __name__")[1]
            self.assertIn("run_perf_test()", main_body)
            # acc 未被调用
            self.assertNotIn("run_acc_test()", main_body)

    def test_no_metrics_generates_no_python_scripts(self):
        """metrics 为空时不生成 Python 脚本，shell 仅含框架 echo。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=())
            # acc/perf 和 replay 脚本均不生成
            self.assertFalse((Path(tmp) / "ctr_bench_test.py").exists())
            self.assertFalse((Path(tmp) / "ctr_replay_test.py").exists())
            # shell 脚本仍生成，但不执行任何 Python 脚本
            sh_content = (Path(tmp) / "run_ctr_test.sh").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("ctr_bench_test.py", sh_content)
            self.assertNotIn("ctr_replay_test.py", sh_content)

    def test_python_script_params_embedded(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("'/mnt/models/ctr'", content)
            self.assertIn("'ctr-model'", content)
            self.assertIn("9010", content)

    def test_no_unreplaced_placeholders(self):
        """生成的 Python 脚本不应残留 __PLACEHOLDER__ 占位符。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            for placeholder in [
                "__OUTPUT_DIR__",
                "__MODEL_PATH__",
                "__MODEL_ID__",
                "__HOST_ADDR__",
                "__PORT__",
                "__REQUEST_COUNT__",
                "__BATCH_SIZE__",
                "__PERF_REQUEST_COUNT__",
                "__PERF_BATCH_SIZE__",
                "__MAIN_BODY__",
            ]:
                self.assertNotIn(placeholder, content)

    def test_inline_business_logic_present(self):
        """生成的脚本内联了全部业务逻辑，不依赖 ctr-regression-test import。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("acc", "perf"))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            # 内联类定义
            self.assertIn("class PredictorClient:", content)
            self.assertIn("class SequenceExampleClient:", content)
            # 内联函数
            self.assertIn("def parse_pbtxt(", content)
            self.assertIn("def extract_local_scores_tensor_name(", content)
            self.assertIn("def extract_local_scores_float_val(", content)
            self.assertIn("def extract_real_scores_float_val(", content)
            self.assertIn("def check_score(", content)
            self.assertIn("def is_accept_diff(", content)
            self.assertIn("def iter_tfrecord(", content)
            # 不应包含 ctr-regression-test 的 import
            self.assertNotIn("from request.", content)
            self.assertNotIn("from utils.", content)
            self.assertNotIn("from client.", content)
            self.assertNotIn("CTR_REGRESSION_ROOT", content)

    def test_sequence_example_client_api_usage(self):
        """验证生成的脚本使用正确的 SequenceExampleClient 调用方式。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("acc", "perf"))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            # SequenceExampleClient 构造函数使用正确的参数名
            self.assertIn("tfr_file=tfr_path", content)
            self.assertIn("tensor_stream_file_path=tensor_stream_path", content)
            self.assertIn("feature_spec_file_path=feature_spec_path", content)
            self.assertIn("is_single_common=True", content)
            # do_request 方法调用
            self.assertIn("client.do_request(", content)
            self.assertIn("batch_size=batch", content)
            self.assertIn("total_count=count", content)
            self.assertIn("model_name=model_id", content)
            self.assertIn("out_file=out_file", content)

    def test_proto_imports_from_ctr_proto_root(self):
        """生成的脚本从 CTR_PROTO_ROOT 导入编译后的 pb2 模块。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("acc",))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("CTR_PROTO_ROOT", content)
            self.assertIn("from model_proto_9n.one_predictor", content)
            self.assertIn(
                "from aipaas_proto import predict_result_pb2", content
            )
            self.assertIn(
                "from tf_sequence_example_pb2 import SequenceExample", content
            )

    def test_resolve_data_paths_handles_tf_models_direct_path(self):
        """model_path 直指 tf_models 时 resolve_data_paths 取父目录为 version_dir。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("acc",))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("def resolve_data_paths(model_path):", content)
            # 直指 tf_models 分支：检测 tensor_stream.conf 并取父目录
            self.assertIn(
                "os.path.isfile(os.path.join(model_path, 'tensor_stream.conf'))",
                content,
            )
            self.assertIn("os.path.dirname(model_path.rstrip('/')", content)
            # 旧函数名不应出现
            self.assertNotIn("find_model_version_dir", content)

    def test_resolve_data_paths_handles_version_dir_layout(self):
        """model_path 为含数字版本子目录的根目录时仍走版本目录分支。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("perf",))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            # 版本目录分支保留
            self.assertIn("entry.isdigit()", content)
            self.assertIn("assert len(numeric_dirs) == 1", content)
            self.assertIn(
                "tf_models_dir = os.path.join(version_dir, 'tf_models')",
                content,
            )

    def test_data_paths_built_from_tf_models_dir(self):
        """数据文件路径从 tf_models_dir 构建，而非 version_dir/tf_models。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("acc", "perf"))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn(
                "version_dir, tf_models_dir = resolve_data_paths(model_path)",
                content,
            )
            self.assertIn("os.path.join(tf_models_dir,", content)
            # feature_spec.json 仍在 version_dir 下
            self.assertIn(
                "os.path.join(version_dir,", content
            )

    def test_shell_wrapper_propagates_python_exit_code(self):
        """shell 包装含 set -e，Python 异常退出时整体退出码非 0。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "run_ctr_test.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn("set -e", content)

    def test_shell_clones_9n_model_proto(self):
        """shell 包装脚本包含 9n_model_proto git clone 逻辑。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "run_ctr_test.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn("git@coding.jd.com:9n_infer/9n_model_proto.git", content)
            self.assertIn("git clone --depth 1", content)

    def test_shell_runs_protoc_compile(self):
        """shell 包装脚本包含 protoc 编译步骤。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "run_ctr_test.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn("grpc_tools.protoc", content)
            self.assertIn("--python_out=", content)
            self.assertIn("--grpc_python_out=", content)
            self.assertIn("tf_sequence_example.proto", content)
            self.assertIn("aipaas_proto/predict_result.proto", content)

    def test_shell_sets_git_ssh_command(self):
        """shell 包装脚本设置 GIT_SSH_COMMAND 支持非交互 git clone。

        本地执行直接使用控制机 ~/.ssh，无需 /mnt/host-ssh 挂载复制逻辑。
        """
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "run_ctr_test.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn("GIT_SSH_COMMAND", content)
            self.assertIn("StrictHostKeyChecking=no", content)
            # 本地执行不应包含容器 SSH 挂载复制逻辑
            self.assertNotIn("/mnt/host-ssh", content)
            self.assertNotIn("cp -a /mnt/host-ssh", content)

    def test_shell_pip_fallback_deps(self):
        """shell 包装脚本包含 pip 依赖兜底安装。

        必须用 {python_exec} -m pip 确保包安装到执行脚本的同一条 Python，
        避免容器内 pip（miniconda）与 python3（/usr/bin/python3）不一致
        导致 ModuleNotFoundError（exit code 123）。
        """
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "run_ctr_test.sh").read_text(
                encoding="utf-8"
            )
            # pip 安装必须走 python_exec -m pip，不能用裸 pip
            self.assertIn("python3 -m pip install grpcio", content)
            self.assertIn("python3 -m pip install protobuf", content)
            self.assertIn("python3 -m pip install grpcio-tools", content)
            # ensurepip 兜底：系统 Python 可能未预装 pip 模块
            self.assertIn("python3 -m ensurepip", content)
            # 不应出现裸 pip install（|| pip install 无 python_exec 前缀）
            self.assertNotIn("|| pip install", content)

    def test_shell_exports_proto_root(self):
        """shell 包装脚本导出 CTR_PROTO_ROOT 环境变量。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "run_ctr_test.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn("export CTR_PROTO_ROOT=", content)

    def test_return_command_uses_host_shell_path(self):
        """返回命令使用控制机本地 shell 路径，不做容器路径映射。"""
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._generate(tmp)
            shell_path = str(Path(tmp) / "run_ctr_test.sh")
            self.assertEqual(cmd, f"bash {shell_path}")

    def test_python_script_output_dir_is_host_path(self):
        """生成的 Python 脚本 OUTPUT_DIR 为控制机本地路径。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn(repr(str(tmp)), content)

    def test_shell_proto_dirs_in_output_dir(self):
        """PROTO_ROOT / MODEL_PROTO_DIR 位于 output 目录下，避免 /tmp 并发冲突。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "run_ctr_test.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn(
                f"PROTO_ROOT={repr(os.path.join(str(tmp), 'ctr_protos'))}",
                content,
            )
            self.assertIn(
                f"MODEL_PROTO_DIR={repr(os.path.join(str(tmp), '9n_model_proto'))}",
                content,
            )
            self.assertNotIn("/tmp/ctr_protos", content)
            self.assertNotIn("/tmp/9n_model_proto", content)


class CheckScoreTests(unittest.TestCase):
    def test_all_diffs_below_1e_6(self):
        local = {"t1": [0.1, 0.2, 0.3]}
        real = {
            "t1": [
                0.1 + 1e-7,
                0.2 + 1e-8,
                0.3,
            ]
        }
        result = post.check_score(local, real, ["t1"])
        self.assertAlmostEqual(result["t1"]["less_1e_6"], 100.0)
        self.assertAlmostEqual(result["t1"]["less_1e_5"], 0.0)

    def test_mixed_buckets(self):
        local = {"t1": [0.1, 0.1, 0.1, 0.1]}
        real = {"t1": [0.1, 0.1 + 5e-6, 0.1 + 5e-4, 0.1 + 5e-2]}
        result = post.check_score(local, real, ["t1"])
        # 第 1 个 diff=0 → less_1e_6
        # 第 2 个 diff=5e-6 → 满足 <1e-5 → less_1e_5
        # 第 3 个 diff=5e-4 → 满足 <1e-3 → less_1e_3
        # 第 4 个 diff=5e-2 → 满足 <1e-1 → less_1e_1
        self.assertAlmostEqual(result["t1"]["less_1e_6"], 25.0)
        self.assertAlmostEqual(result["t1"]["less_1e_5"], 25.0)
        self.assertAlmostEqual(result["t1"]["less_1e_3"], 25.0)
        self.assertAlmostEqual(result["t1"]["less_1e_1"], 25.0)

    def test_length_mismatch_raises(self):
        local = {"t1": [0.1, 0.2]}
        real = {"t1": [0.1]}
        with self.assertRaises(ValueError):
            post.check_score(local, real, ["t1"])

    def test_multiple_tensors(self):
        local = {"t1": [0.1], "t2": [0.5]}
        real = {"t1": [0.1], "t2": [0.5 + 1e-4]}
        result = post.check_score(local, real, ["t1", "t2"])
        self.assertAlmostEqual(result["t1"]["less_1e_6"], 100.0)
        self.assertAlmostEqual(result["t2"]["less_1e_4"], 100.0)


class IsAcceptDiffTests(unittest.TestCase):
    def test_accept_when_all_below_1e_5(self):
        name2diff = {
            "t1": {
                "less_1e_6": 100.0,
                "less_1e_5": 0.0,
                "less_1e_4": 0.0,
                "less_1e_3": 0.0,
                "less_1e_2": 0.0,
                "less_1e_1": 0.0,
                "less_1e_0": 0.0,
            }
        }
        self.assertTrue(post.is_accept_diff(name2diff))

    def test_reject_when_any_bucket_above_1e_5(self):
        name2diff = {
            "t1": {
                "less_1e_6": 50.0,
                "less_1e_5": 50.0,
                "less_1e_4": 0.0,
                "less_1e_3": 0.0,
                "less_1e_2": 0.0,
                "less_1e_1": 0.0,
                "less_1e_0": 0.0,
            }
        }
        self.assertFalse(post.is_accept_diff(name2diff))

    def test_reject_large_diff(self):
        name2diff = {
            "t1": {
                "less_1e_6": 0.0,
                "less_1e_5": 0.0,
                "less_1e_4": 0.0,
                "less_1e_3": 0.0,
                "less_1e_2": 0.0,
                "less_1e_1": 0.0,
                "less_1e_0": 100.0,
            }
        }
        self.assertFalse(post.is_accept_diff(name2diff))

    def test_accept_empty(self):
        self.assertTrue(post.is_accept_diff({}))


class CtrBenchPostProcessTests(unittest.TestCase):
    def _write_result(self, output_dir, filename, data):
        with open(os.path.join(output_dir, filename), "w") as f:
            json.dump(data, f)

    def test_perf_post_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_result(
                tmp,
                "ctr_perf_result.json",
                {
                    "total_requests": 1000,
                    "elapsed_seconds": 10.0,
                    "qps": 100.0,
                    "avg_latency_ms": 10.0,
                },
            )
            result, outdir = post.ctr_bench_post_process({}, tmp, [])
            self.assertEqual(result["benchmark_type"], "ctr_bench")
            self.assertEqual(result["qps"], 100.0)
            self.assertEqual(result["avg_latency_ms"], 10.0)
            self.assertEqual(result["total_requests"], 1000)
            self.assertEqual(outdir, tmp)

    def test_perf_post_process_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, outdir = post.ctr_bench_post_process({}, tmp, [])
            self.assertIsNone(result)
            self.assertEqual(outdir, "")

    def test_acc_post_process_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_result(
                tmp,
                "ctr_acc_result.json",
                {"accept_diff": True, "name2diff": {"t1": {"less_1e_6": 100.0}}},
            )
            result, outdir = post.ctr_bench_acc_post_process({}, tmp, [])
            self.assertTrue(result["accept_diff"])
            self.assertEqual(result["benchmark_type"], "ctr_bench")
            self.assertIn("t1", result["name2diff"])

    def test_acc_post_process_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_result(
                tmp,
                "ctr_acc_result.json",
                {"accept_diff": False, "name2diff": {}},
            )
            result, _ = post.ctr_bench_acc_post_process({}, tmp, [])
            self.assertFalse(result["accept_diff"])

    def test_acc_post_process_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, outdir = post.ctr_bench_acc_post_process({}, tmp, [])
            self.assertIsNone(result)
            self.assertEqual(outdir, "")

    def test_post_process_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "ctr_perf_result.json"), "w") as f:
                f.write("{invalid json")
            result, outdir = post.ctr_bench_post_process({}, tmp, [])
            self.assertIsNone(result)


class GetCtrBenchParamsReplayTests(unittest.TestCase):
    """_get_ctr_bench_params 流量回放参数提取。"""

    def _task_config(self, **replay_overrides):
        config = {
            "host_addr": "127.0.0.1",
            "port": 9010,
            "model_path": "/mnt/models/ctr",
            "served_model_name": "ctr-model",
            "metrics": ["replay"],
            "benchmark": {
                "replay": {
                    "project": "my-project",
                    "aalias": "alias-prod-ht-6",
                    "balias": "alias-test-v6-2-test",
                    "traffic_signs": ["sign_a", "sign_b"],
                },
            },
        }
        if replay_overrides:
            config["benchmark"]["replay"].update(replay_overrides)
        return config

    def test_replay_defaults_from_config(self):
        """replay 平台默认值来自 ctr_config.json replay 块。"""
        params = gen._get_ctr_bench_params(self._task_config())
        self.assertEqual(params["replay_project"], "my-project")
        self.assertEqual(params["traffic_signs"], ["sign_a", "sign_b"])
        self.assertEqual(params["replay_aalias"], "alias-prod-ht-6")
        self.assertEqual(params["replay_balias"], "alias-test-v6-2-test")
        self.assertEqual(
            params["sharingan_url"], "https://algo-devops.jd.com"
        )
        self.assertEqual(params["replay_size"], 100)
        self.assertEqual(params["diff_threshold"], 0.01)
        self.assertEqual(params["replay_timeout"], 3600)
        self.assertEqual(params["poll_interval"], 30)
        self.assertEqual(params["http_timeout"], 60)
        self.assertEqual(params["create_timeout"], 300)
        self.assertEqual(params["create_retries"], 3)

    def test_replay_overrides(self):
        """task YAML benchmark.replay 可覆盖 ctr_config.json 默认值。"""
        params = gen._get_ctr_bench_params(
            self._task_config(
                sharingan_url="https://custom.jd.com",
                aalias="custom-a-alias",
                balias="custom-b-alias",
                size=500,
                diff_threshold=0.05,
                timeout=1800,
                poll_interval=10,
                http_timeout=120,
                create_timeout=600,
                create_retries=5,
            )
        )
        self.assertEqual(params["sharingan_url"], "https://custom.jd.com")
        self.assertEqual(params["replay_aalias"], "custom-a-alias")
        self.assertEqual(params["replay_balias"], "custom-b-alias")
        self.assertEqual(params["replay_size"], 500)
        self.assertEqual(params["diff_threshold"], 0.05)
        self.assertEqual(params["replay_timeout"], 1800)
        self.assertEqual(params["poll_interval"], 10)
        self.assertEqual(params["http_timeout"], 120)
        self.assertEqual(params["create_timeout"], 600)
        self.assertEqual(params["create_retries"], 5)

    def test_replay_empty_when_not_configured(self):
        """无 benchmark.replay 时 replay 参数为空/默认。"""
        params = gen._get_ctr_bench_params(
            {"model_path": "/m", "served_model_name": "n", "metrics": ["acc"]}
        )
        self.assertEqual(params["replay_project"], "")
        self.assertEqual(params["traffic_signs"], [])
        self.assertEqual(params["replay_aalias"], "")
        self.assertEqual(params["replay_balias"], "")
        self.assertEqual(params["replay_size"], 100)

    def test_replay_size_fallback_to_ctr_config(self):
        """size 优先取 task YAML，其次回退 ctr_config.json replay 块。"""
        fake_defaults = {"replay": {"size": 200}}
        with mock.patch(
            "xtask.serv_fmk.ctr_serv.generate_ctr_serv"
            "._load_ctr_config_defaults",
            return_value=fake_defaults,
        ):
            # YAML 未指定 size → 回退 ctr_config 的 200
            params = gen._get_ctr_bench_params(self._task_config())
            self.assertEqual(params["replay_size"], 200)
            # YAML 指定 size → 覆盖 ctr_config
            params = gen._get_ctr_bench_params(self._task_config(size=500))
            self.assertEqual(params["replay_size"], 500)


class GenerateCtrReplayScriptTests(unittest.TestCase):
    """generate_ctr_bench_script 流量回放脚本生成。"""

    def _task_config(self, metrics=("replay",), **replay_overrides):
        replay_cfg = {
            "project": "my-ctr-project",
            "aalias": "pred-fundscale-unirank-ht-6",
            "balias": "pred-fundscale-unirank-ht-8layer-v6-2-test",
            "traffic_signs": ["sign_daily", "sign_promo"],
        }
        replay_cfg.update(replay_overrides)
        return {
            "host_addr": "127.0.0.1",
            "port": 9010,
            "model_path": "/mnt/models/ctr",
            "served_model_name": "ctr-model",
            "metrics": list(metrics),
            "benchmark": {
                "replay": replay_cfg,
            },
        }

    def _generate(self, output_dir, metrics=("replay",), **replay_overrides):
        return gen.generate_ctr_bench_script(
            self._task_config(metrics, **replay_overrides),
            str(output_dir),
        )

    def test_replay_only_generates_replay_script(self):
        """metrics=[replay] 只生成 ctr_replay_test.py，不生成 acc/perf 脚本。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            self.assertTrue((Path(tmp) / "ctr_replay_test.py").exists())
            self.assertTrue((Path(tmp) / "run_ctr_test.sh").exists())
            # acc/perf 脚本不应存在
            self.assertFalse((Path(tmp) / "ctr_bench_test.py").exists())
            # protos 目录不应存在（replay 不需要 proto 编译链路）
            self.assertFalse((Path(tmp) / "protos").exists())

    def test_replay_script_params_embedded(self):
        """生成的 replay 脚本内嵌 project/aalias/balias/traffic_signs/sharingan_url。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_replay_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("'my-ctr-project'", content)
            self.assertIn("'pred-fundscale-unirank-ht-6'", content)
            self.assertIn(
                "'pred-fundscale-unirank-ht-8layer-v6-2-test'", content
            )
            self.assertIn("'sign_daily'", content)
            self.assertIn("'sign_promo'", content)
            self.assertIn("https://algo-devops.jd.com", content)

    def test_replay_script_no_unreplaced_placeholders(self):
        """生成的 replay 脚本不应残留 __PLACEHOLDER__ 占位符。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_replay_test.py").read_text(
                encoding="utf-8"
            )
            for placeholder in [
                "__OUTPUT_DIR__",
                "__SHARINGAN_URL__",
                "__PROJECT__",
                "__TRAFFIC_SIGNS__",
                "__AALIAS__",
                "__BALIAS__",
                "__SIZE__",
                "__DIFF_THRESHOLD__",
                "__TIMEOUT__",
                "__POLL_INTERVAL__",
                "__HTTP_TIMEOUT__",
                "__CREATE_TIMEOUT__",
                "__CREATE_RETRIES__",
            ]:
                self.assertNotIn(placeholder, content)

    def test_replay_script_create_retry_and_timeout(self):
        """create 调用使用 CREATE_TIMEOUT 并有重试循环，socket.timeout 被捕获。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_replay_test.py").read_text(
                encoding="utf-8"
            )
            # create 使用独立的较长超时
            self.assertIn("CREATE_TIMEOUT = 300", content)
            self.assertIn("HTTP_TIMEOUT = 60", content)
            self.assertIn("CREATE_RETRIES = 3", content)
            # create 调用传 timeout=CREATE_TIMEOUT
            self.assertIn("timeout=CREATE_TIMEOUT", content)
            # 重试循环存在
            self.assertIn("for attempt in range(1, CREATE_RETRIES + 1)", content)
            # socket.timeout / TimeoutError 被显式捕获（非 URLError 子类）
            self.assertIn("socket.timeout", content)
            self.assertIn("TimeoutError", content)

    def test_replay_script_writes_result_json(self):
        """replay 脚本包含 run_replay_test 入口和结果文件写入。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_replay_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("def run_replay_test()", content)
            self.assertIn("ctr_replay_result.json", content)
            self.assertIn("overall_pass", content)

    def test_replay_script_has_main_entry(self):
        """replay 脚本必须包含 __main__ 入口，否则只定义函数不执行。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_replay_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn('if __name__ == "__main__":', content)
            self.assertIn("run_replay_test()", content)

    def test_replay_script_has_error_fallback(self):
        """replay 脚本 __main__ 块有 try/except 兜底，异常时写 FAIL 结果。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_replay_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("except Exception", content)
            self.assertIn('"error"', content)
            self.assertIn("sys.exit(0)", content)

    def test_replay_script_bypasses_proxy(self):
        """replay 脚本 HTTP 请求绕过容器代理，直连内网 Sharingan。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_replay_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("ProxyHandler({})", content)

    def test_replay_script_create_params_has_ab_alias(self):
        """生成的 replay 脚本 create API params 包含 aalias/balias。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_replay_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn('"aalias": AALIAS', content)
            self.assertIn('"balias": BALIAS', content)

    def test_replay_script_no_sys_exit_1(self):
        """replay 脚本即使 FAIL 也不 sys.exit(1)，确保后处理可读结果文件。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_replay_test.py").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("sys.exit(1)", content)

    def test_replay_script_has_report_url(self):
        """生成的 replay 脚本包含回放报告 URL 构造和打印逻辑。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_replay_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("import datetime", content)
            self.assertIn("def build_report_url", content)
            self.assertIn("/modelreport/", content)
            self.assertIn("report_urls", content)
            # dsl 含 traffic_sign 和 date 数组
            self.assertIn('"traffic_sign"', content)
            self.assertIn('"date"', content)

    def test_replay_shell_no_proto_chain(self):
        """replay-only shell 脚本不含 proto 编译链路（git clone/protoc/SSH）。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "run_ctr_test.sh").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("git clone", content)
            self.assertNotIn("grpc_tools.protoc", content)
            self.assertNotIn("CTR_PROTO_ROOT", content)
            self.assertNotIn("/mnt/host-ssh", content)
            # replay 执行段存在
            self.assertIn("ctr_replay_test.py", content)

    def test_replay_missing_project_raises(self):
        """replay 缺少 project 时抛 ValueError。"""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                gen.generate_ctr_bench_script(
                    {
                        "host_addr": "127.0.0.1",
                        "port": 9010,
                        "model_path": "/m",
                        "served_model_name": "n",
                        "metrics": ["replay"],
                        "benchmark": {
                            "replay": {"traffic_signs": ["s"]},
                        },
                    },
                    str(tmp),
                )
            self.assertIn("project", str(ctx.exception))

    def test_replay_missing_traffic_signs_raises(self):
        """replay 缺少 traffic_signs 时抛 ValueError。"""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                gen.generate_ctr_bench_script(
                    {
                        "host_addr": "127.0.0.1",
                        "port": 9010,
                        "model_path": "/m",
                        "served_model_name": "n",
                        "metrics": ["replay"],
                        "benchmark": {
                            "replay": {"project": "p"},
                        },
                    },
                    str(tmp),
                )
            self.assertIn("traffic_signs", str(ctx.exception))

    def test_replay_missing_aalias_raises(self):
        """replay 缺少 aalias（A 环境 JSF 别名）时抛 ValueError。"""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                gen.generate_ctr_bench_script(
                    {
                        "host_addr": "127.0.0.1",
                        "port": 9010,
                        "model_path": "/m",
                        "served_model_name": "n",
                        "metrics": ["replay"],
                        "benchmark": {
                            "replay": {
                                "project": "p",
                                "traffic_signs": ["s"],
                                "balias": "b-alias",
                            },
                        },
                    },
                    str(tmp),
                )
            self.assertIn("aalias", str(ctx.exception))

    def test_replay_missing_balias_raises(self):
        """replay 缺少 balias（B 环境 JSF 别名）时抛 ValueError。"""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                gen.generate_ctr_bench_script(
                    {
                        "host_addr": "127.0.0.1",
                        "port": 9010,
                        "model_path": "/m",
                        "served_model_name": "n",
                        "metrics": ["replay"],
                        "benchmark": {
                            "replay": {
                                "project": "p",
                                "traffic_signs": ["s"],
                                "aalias": "a-alias",
                            },
                        },
                    },
                    str(tmp),
                )
            self.assertIn("balias", str(ctx.exception))

    def test_mixed_metrics_generates_both_scripts(self):
        """metrics=[acc, perf, replay] 同时生成两类脚本，shell 含两段执行。"""
        with tempfile.TemporaryDirectory() as tmp:
            config = self._task_config(metrics=("acc", "perf", "replay"))
            config["benchmark"]["acc"] = {"request_count": 10}
            config["benchmark"]["perf"] = {"request_count": 100}
            gen.generate_ctr_bench_script(config, str(tmp))
            self.assertTrue((Path(tmp) / "ctr_bench_test.py").exists())
            self.assertTrue((Path(tmp) / "ctr_replay_test.py").exists())
            self.assertTrue((Path(tmp) / "protos").exists())
            sh_content = (Path(tmp) / "run_ctr_test.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn("ctr_bench_test.py", sh_content)
            self.assertIn("ctr_replay_test.py", sh_content)


class CtrBenchReplayPostProcessTests(unittest.TestCase):
    """ctr_bench_replay_post_process 流量回放结果后处理。"""

    def _write_result(self, output_dir, filename, data):
        with open(os.path.join(output_dir, filename), "w") as f:
            json.dump(data, f)

    def test_replay_post_process_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_result(
                tmp,
                "ctr_replay_result.json",
                {
                    "benchmark_type": "ctr_bench",
                    "overall_pass": True,
                    "job": "xtask_123",
                    "session_count": 2,
                    "sharingan_url": "https://algo-devops.jd.com",
                    "project": "my-project",
                    "traffic_signs": ["sign_a"],
                    "diff_threshold": 0.01,
                    "sign_results": {
                        "sign_a": {
                            "errno": 0,
                            "pass": True,
                            "diff_rate": 0.001,
                            "sign_pass": True,
                            "badcases": [],
                        }
                    },
                },
            )
            result, outdir = post.ctr_bench_replay_post_process({}, tmp, [])
            self.assertEqual(result["benchmark_type"], "ctr_bench")
            self.assertTrue(result["overall_pass"])
            self.assertEqual(result["job"], "xtask_123")
            self.assertEqual(result["session_count"], 2)
            self.assertEqual(result["project"], "my-project")
            self.assertIn("sign_a", result["sign_results"])
            self.assertEqual(outdir, tmp)

    def test_replay_post_process_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_result(
                tmp,
                "ctr_replay_result.json",
                {
                    "overall_pass": False,
                    "job": "xtask_456",
                    "session_count": 1,
                    "sign_results": {
                        "sign_a": {
                            "errno": 0,
                            "pass": False,
                            "diff_rate": 0.5,
                            "sign_pass": False,
                            "badcases": [{"id": 1}],
                        }
                    },
                },
            )
            result, _ = post.ctr_bench_replay_post_process({}, tmp, [])
            self.assertFalse(result["overall_pass"])
            self.assertEqual(
                len(result["sign_results"]["sign_a"]["badcases"]), 1
            )

    def test_replay_post_process_report_urls(self):
        """post process 提取 report_urls 并输出到结果。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._write_result(
                tmp,
                "ctr_replay_result.json",
                {
                    "overall_pass": True,
                    "job": "xtask_789",
                    "session_count": 1,
                    "sign_results": {},
                    "report_urls": {
                        "sign_a": (
                            "https://algo-devops.jd.com/modelreport/"
                            "?project=p&job=xtask_789&dsl=%7B%22traffic_sign%22%3A%22sign_a%22%7D"
                        ),
                    },
                },
            )
            result, _ = post.ctr_bench_replay_post_process({}, tmp, [])
            self.assertIn("sign_a", result["report_urls"])
            self.assertIn("/modelreport/", result["report_urls"]["sign_a"])

    def test_replay_post_process_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, outdir = post.ctr_bench_replay_post_process({}, tmp, [])
            self.assertIsNone(result)
            self.assertEqual(outdir, "")


class CtrReplayVerifyResultTests(unittest.TestCase):
    """verify_result 对 metrics=replay 的判定。"""

    def _task_config(self):
        return {
            "case_name": "ctr_replay_test",
            "engine_type": "ctr",
            "metrics": ["replay"],
            "benchmark": {"benchmark_type": "ctr_bench"},
        }

    def _replay_result(self, overall_pass=True):
        return {
            "benchmark_type": "ctr_bench",
            "overall_pass": overall_pass,
            "job": "xtask_123",
            "session_count": 100,
            "sign_results": {},
        }

    def test_verify_pass_when_replay_overall_pass(self):
        from xtask.core.result_processor import verify_result

        result = {"benchmark_success": True, "benchmark_replay_result": self._replay_result(True)}
        self.assertTrue(verify_result(result, self._task_config()))

    def test_verify_fail_when_replay_overall_pass_false(self):
        from xtask.core.result_processor import verify_result

        result = {"benchmark_success": True, "benchmark_replay_result": self._replay_result(False)}
        self.assertFalse(verify_result(result, self._task_config()))

    def test_verify_fail_when_replay_result_missing(self):
        from xtask.core.result_processor import verify_result

        result = {"benchmark_success": True}
        self.assertFalse(verify_result(result, self._task_config()))

    def test_verify_fail_when_replay_result_none(self):
        from xtask.core.result_processor import verify_result

        result = {"benchmark_success": True, "benchmark_replay_result": None}
        self.assertFalse(verify_result(result, self._task_config()))


class ComparisonAliasAutoFillTests(unittest.TestCase):
    """对照部署 comparison.{role}.jsf_alias → replay aalias/balias 自动填充。

    优先级：benchmark.replay 显式配置 > comparison.{role}.jsf_alias >
    ctr_config.json 平台默认值。
    """

    def _task_config(self, comparison=None, replay=None):
        config = {
            "host_addr": "127.0.0.1",
            "port": 9010,
            "model_path": "/mnt/models/ctr",
            "served_model_name": "ctr-model",
            "metrics": ["replay"],
            "benchmark": {"replay": replay if replay is not None else {}},
        }
        if comparison is not None:
            config["comparison"] = comparison
        return config

    def _comparison_cfg(self, base_alias="pred-base-test",
                        stage_alias="pred-stage-test"):
        return {
            "enabled": True,
            "base": {"jsf_alias": base_alias,
                     "model_path": "/mnt/cfs/base_ps"},
            "stage": {"jsf_alias": stage_alias,
                      "model_path": "/mnt/cfs/stage_ps"},
        }

    def test_comparison_enabled_fills_aliases(self):
        """comparison.enabled 时 base→aalias、stage→balias 自动填充。"""
        config = self._task_config(
            comparison=self._comparison_cfg(),
            replay={"project": "cmp-project"},
        )
        params = gen._get_ctr_bench_params(config)
        self.assertEqual(params["replay_aalias"], "pred-base-test")
        self.assertEqual(params["replay_balias"], "pred-stage-test")

    def test_explicit_replay_alias_takes_priority(self):
        """replay 显式 aalias/balias 优先于 comparison 自动填充。"""
        config = self._task_config(
            comparison=self._comparison_cfg(),
            replay={
                "project": "cmp-project",
                "aalias": "explicit-aalias",
                "balias": "explicit-balias",
            },
        )
        params = gen._get_ctr_bench_params(config)
        self.assertEqual(params["replay_aalias"], "explicit-aalias")
        self.assertEqual(params["replay_balias"], "explicit-balias")

    def test_partial_explicit_alias_priority(self):
        """replay 只显式 aalias 时，balias 仍从 comparison.stage 填充。"""
        config = self._task_config(
            comparison=self._comparison_cfg(),
            replay={"project": "cmp-project", "aalias": "explicit-aalias"},
        )
        params = gen._get_ctr_bench_params(config)
        self.assertEqual(params["replay_aalias"], "explicit-aalias")
        self.assertEqual(params["replay_balias"], "pred-stage-test")

    def test_comparison_disabled_aalias_default_balias_from_stage(self):
        """enabled=false 匿名模式：aalias 不自动填充回退默认，balias 从 stage 填充。

        base 即生产环境不自行部署 → aalias 需显式配置或用平台默认值；
        stage 为唯一部署实例（待测环境）→ balias 始终从
        comparison.stage.jsf_alias 自动填充。
        """
        fake_defaults = {
            "replay": {"aalias": "cfg-default-a", "balias": "cfg-default-b"},
        }
        with mock.patch(
            "xtask.serv_fmk.ctr_serv.generate_ctr_serv"
            "._load_ctr_config_defaults",
            return_value=fake_defaults,
        ):
            config = self._task_config(
                comparison={"enabled": False,
                            "base": {"jsf_alias": "pred-base-test"},
                            "stage": {"jsf_alias": "pred-stage-test"}},
                replay={"project": "cmp-project"},
            )
            params = gen._get_ctr_bench_params(config)
            # aalias：enabled=false 不从 base 填充，回退 ctr_config 默认
            self.assertEqual(params["replay_aalias"], "cfg-default-a")
            # balias：始终从 stage.jsf_alias 填充（匿名模式 stage 为待测实例）
            self.assertEqual(params["replay_balias"], "pred-stage-test")

    def test_comparison_no_role_alias_fallback_to_ctr_config(self):
        """comparison.enabled 但 role 无 jsf_alias 时回退 ctr_config 默认。"""
        fake_defaults = {
            "replay": {"aalias": "cfg-default-a", "balias": "cfg-default-b"},
        }
        with mock.patch(
            "xtask.serv_fmk.ctr_serv.generate_ctr_serv"
            "._load_ctr_config_defaults",
            return_value=fake_defaults,
        ):
            config = self._task_config(
                comparison={
                    "enabled": True,
                    "base": {"model_path": "/mnt/cfs/base_ps"},
                    "stage": {"model_path": "/mnt/cfs/stage_ps"},
                },
                replay={"project": "cmp-project"},
            )
            params = gen._get_ctr_bench_params(config)
            self.assertEqual(params["replay_aalias"], "cfg-default-a")
            self.assertEqual(params["replay_balias"], "cfg-default-b")

    def test_comparison_partial_role_alias_fill(self):
        """comparison 只有 base.jsf_alias 时，aalias 用 comp、balias 回退默认。"""
        fake_defaults = {
            "replay": {"aalias": "cfg-default-a", "balias": "cfg-default-b"},
        }
        with mock.patch(
            "xtask.serv_fmk.ctr_serv.generate_ctr_serv"
            "._load_ctr_config_defaults",
            return_value=fake_defaults,
        ):
            config = self._task_config(
                comparison={
                    "enabled": True,
                    "base": {"jsf_alias": "pred-base-test"},
                    "stage": {"model_path": "/mnt/cfs/stage_ps"},
                },
                replay={"project": "cmp-project"},
            )
            params = gen._get_ctr_bench_params(config)
            self.assertEqual(params["replay_aalias"], "pred-base-test")
            self.assertEqual(params["replay_balias"], "cfg-default-b")

    def test_comparison_not_dict_no_fill(self):
        """comparison 非 dict 时视为未配置，不自动填充。"""
        config = self._task_config(
            comparison="not-a-dict",
            replay={"project": "cmp-project"},
        )
        params = gen._get_ctr_bench_params(config)
        self.assertEqual(params["replay_aalias"], "")
        self.assertEqual(params["replay_balias"], "")


if __name__ == "__main__":
    unittest.main()