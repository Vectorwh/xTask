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
        with mock.patch.object(
            gen, "path_mapping_in_container", side_effect=lambda p: p
        ):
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

    def test_acc_test_included_when_acc_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("acc",))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("def run_acc_test()", content)
            self.assertIn("check_score", content)
            self.assertIn("ctr_acc_result.json", content)
            self.assertNotIn("def run_perf_test()", content)

    def test_perf_test_included_when_perf_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("perf",))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("def run_perf_test()", content)
            self.assertIn("ctr_perf_result.json", content)
            self.assertNotIn("def run_acc_test()", content)

    def test_no_metrics_prints_nothing_to_do(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=())
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("No metrics specified", content)

    def test_python_script_params_embedded(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp)
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("'/mnt/models/ctr'", content)
            self.assertIn("'ctr-model'", content)
            self.assertIn("9010", content)

    def test_correct_api_usage(self):
        """验证生成的脚本使用正确的 ctr-regression-test API 调用方式。"""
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
            # 不应包含错误的 API 调用
            self.assertNotIn("ip_address=", content)
            self.assertNotIn("use_common_single_mode=", content)
            self.assertNotIn("client.send_request_by_ip", content)
            # Status 对象处理
            self.assertIn("status.ok()", content)
            self.assertIn("status.value", content)
            # ctr_output_dir 用于 ctr-regression-test 的固定输出目录
            self.assertIn("ctr_output_dir", content)
            self.assertIn("CTR_REGRESSION_ROOT", content)

    def test_acc_status_check_present(self):
        """验证 acc 测试中包含 Status.ok() 错误检查。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(tmp, metrics=("acc",))
            content = (Path(tmp) / "ctr_bench_test.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("if not status.ok():", content)
            self.assertIn("parse_pbtxt error", content)
            self.assertIn("read_list_form_json error", content)
            self.assertIn("check_score error", content)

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


if __name__ == "__main__":
    unittest.main()