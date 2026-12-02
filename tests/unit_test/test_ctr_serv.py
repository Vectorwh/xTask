"""CTR 服务模块 (xtask.serv_fmk.ctr_serv) 单元测试。"""
import copy
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from xtask.serv_fmk.ctr_serv import generate_ctr_serv as ctr
from xtask.utils import container_manager


class UpdateGflagFileTests(unittest.TestCase):
    def _write_gflags(self, path, content):
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    def test_update_existing_param_preserves_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            gflag = os.path.join(tmp, "server.gflags")
            self._write_gflags(gflag, "-port=8000\n--gpu_model=true\n")
            ctr.update_gflag_file(gflag, {"port": 9010, "gpu_model": "false"})
            with open(gflag, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("-port=9010", content)
            self.assertIn("--gpu_model=false", content)
            self.assertNotIn("8000", content)

    def test_append_new_param_with_default_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            gflag = os.path.join(tmp, "server.gflags")
            self._write_gflags(gflag, "-port=8000\n")
            ctr.update_gflag_file(gflag, {"new_param": "abc"})
            with open(gflag, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("--new_param=abc", content)
            self.assertIn("-port=8000", content)

    def test_comment_and_blank_lines_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            gflag = os.path.join(tmp, "server.gflags")
            original = "# comment\n\n-port=8000\n"
            self._write_gflags(gflag, original)
            ctr.update_gflag_file(gflag, {"port": 9010})
            with open(gflag, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("# comment", content)
            self.assertIn("-port=9010", content)


class UpdateDictConfTests(unittest.TestCase):
    def test_writes_json_and_md5_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            dict_conf = os.path.join(tmp, "dict.conf")
            dict_status = os.path.join(tmp, "dict.conf.status")
            model_config = [{"id": "test-model", "path": "/mnt/model"}]
            ctr.update_dict_conf(dict_conf, dict_status, model_config)

            with open(dict_conf, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data, model_config)

            with open(dict_status, "r", encoding="utf-8") as f:
                status = f.read()
            self.assertIn("./conf/dict.conf", status)
            # md5sum 行格式: "<32位md5>  ./conf/dict.conf"
            parts = status.strip().split()
            self.assertEqual(len(parts[0]), 32)


class ResolveHardwareTypeTests(unittest.TestCase):
    """resolve_hardware_type 单元测试。"""

    def test_explicit_hardware_type(self):
        self.assertEqual(ctr.resolve_hardware_type({"hardware_type": "gpu"}), "gpu")
        self.assertEqual(ctr.resolve_hardware_type({"hardware_type": "npu"}), "npu")
        self.assertEqual(ctr.resolve_hardware_type({"hardware_type": "cpu"}), "cpu")

    def test_hardware_type_case_insensitive(self):
        self.assertEqual(ctr.resolve_hardware_type({"hardware_type": "GPU"}), "gpu")
        self.assertEqual(ctr.resolve_hardware_type({"hardware_type": " NPU "}), "npu")

    def test_gpu_mode_true_maps_to_gpu(self):
        self.assertEqual(ctr.resolve_hardware_type({"gpu_mode": True}), "gpu")

    def test_gpu_mode_false_maps_to_cpu(self):
        self.assertEqual(ctr.resolve_hardware_type({"gpu_mode": False}), "cpu")

    def test_hardware_type_takes_precedence(self):
        self.assertEqual(
            ctr.resolve_hardware_type({"hardware_type": "npu", "gpu_mode": True}),
            "npu",
        )

    def test_default_is_gpu(self):
        self.assertEqual(ctr.resolve_hardware_type({}), "gpu")

    def test_defaults_from_config(self):
        defaults = {"hardware_type": "cpu"}
        self.assertEqual(ctr.resolve_hardware_type({}, defaults), "cpu")

    def test_gpu_mode_in_defaults_backward_compat(self):
        defaults = {"gpu_mode": False}
        self.assertEqual(ctr.resolve_hardware_type({}, defaults), "cpu")

    def test_invalid_hardware_type_raises(self):
        with self.assertRaises(ValueError):
            ctr.resolve_hardware_type({"hardware_type": "tpu"})


class BuildScriptParamsTests(unittest.TestCase):
    def test_gpu_defaults(self):
        """默认配置（ctr_config.json 含 predictor download_url）为下载模式。"""
        config = {"hardware_type": "gpu", "port": 9010}
        params = ctr._build_script_params(config)
        self.assertEqual(params["PORT"], 9010)
        self.assertEqual(params["HARDWARE_TYPE"], "gpu")
        self.assertEqual(params["GPU_MODEL_GFLAG"], "True")
        self.assertEqual(params["ENABLE_GE_INFER_ENGINE"], "false")
        # 下载模式：predictor_bins_path 为空（二进制在 {ctr_home}/bin/ 下）
        self.assertEqual(params["PREDICTOR_BINS_PATH"], "")
        self.assertEqual(params["VISIBLE_DEVICES"], "0")

    def test_predictor_bins_path_explicit_override(self):
        """task YAML 显式指定 predictor_bins_path 时优先使用。"""
        config = {
            "hardware_type": "gpu",
            "predictor_bins_path": "custom_output",
        }
        params = ctr._build_script_params(config)
        self.assertEqual(params["PREDICTOR_BINS_PATH"], "custom_output")

    def test_predictor_bins_path_from_svc_entry(self):
        """predictor_bins_path 从 allinone_services 条目读取（新配置方式）。"""
        config = {
            "hardware_type": "gpu",
            "allinone_services": [
                {"name": "9n_predictor", "port": 9010,
                 "predictor_bins_path": "gpu_bin"},
            ],
        }
        params = ctr._build_script_params(config)
        self.assertEqual(params["PREDICTOR_BINS_PATH"], "gpu_bin")
        # BIN_PATH = ctr_home + predictor_bins_path
        self.assertIn("/gpu_bin", params["BIN_PATH"])

    def test_port_falls_back_to_predictor_svc_port(self):
        """task YAML 未指定 port 时，从 predictor 服务条目 port 回退。"""
        config = {
            "hardware_type": "gpu",
            "allinone_services": [
                {"name": "9n_predictor", "port": 9020},
            ],
        }
        params = ctr._build_script_params(config)
        self.assertEqual(params["PORT"], 9020)

    def test_predictor_port_key_overrides_top_level_port(self):
        """9n_predictor_port 优先级高于顶层 port，与 get_allinone_services 一致。"""
        config = {
            "hardware_type": "gpu",
            "port": 8010,
            "9n_predictor_port": 9500,
        }
        params = ctr._build_script_params(config)
        self.assertEqual(params["PORT"], 9500)

    def test_predictor_port_key_overrides_svc_entry_port(self):
        """9n_predictor_port 优先级高于 predictor 服务条目 port。"""
        config = {
            "hardware_type": "gpu",
            "9n_predictor_port": 9500,
            "allinone_services": [
                {"name": "9n_predictor", "port": 9020},
            ],
        }
        params = ctr._build_script_params(config)
        self.assertEqual(params["PORT"], 9500)

    def test_cpu_mode(self):
        config = {"hardware_type": "cpu"}
        params = ctr._build_script_params(config)
        self.assertEqual(params["HARDWARE_TYPE"], "cpu")
        self.assertEqual(params["GPU_MODEL_GFLAG"], "False")
        self.assertEqual(params["ENABLE_GE_INFER_ENGINE"], "false")
        # 下载模式默认：predictor_bins_path 为空
        self.assertEqual(params["PREDICTOR_BINS_PATH"], "")

    def test_npu_mode(self):
        config = {"hardware_type": "npu"}
        params = ctr._build_script_params(config)
        self.assertEqual(params["HARDWARE_TYPE"], "npu")
        self.assertEqual(params["GPU_MODEL_GFLAG"], "False")
        self.assertEqual(params["ENABLE_GE_INFER_ENGINE"], "true")

    def test_gpu_mode_backward_compat(self):
        """gpu_mode 布尔值向后兼容：true→gpu，false→cpu。"""
        params = ctr._build_script_params({"gpu_mode": True})
        self.assertEqual(params["HARDWARE_TYPE"], "gpu")
        self.assertEqual(params["GPU_MODEL_GFLAG"], "True")

        params = ctr._build_script_params({"gpu_mode": False})
        self.assertEqual(params["HARDWARE_TYPE"], "cpu")
        self.assertEqual(params["GPU_MODEL_GFLAG"], "False")

    def test_hardware_type_takes_precedence_over_gpu_mode(self):
        """hardware_type 优先级高于 gpu_mode。"""
        params = ctr._build_script_params(
            {"hardware_type": "npu", "gpu_mode": True}
        )
        self.assertEqual(params["HARDWARE_TYPE"], "npu")

    def test_device_ids_from_string(self):
        config = {"hardware_type": "gpu", "device_ids": "0,1,2"}
        params = ctr._build_script_params(config)
        self.assertEqual(params["VISIBLE_DEVICES"], "0,1,2")

    def test_device_ids_from_list(self):
        config = {"hardware_type": "gpu", "device_ids": [3, 5]}
        params = ctr._build_script_params(config)
        self.assertEqual(params["VISIBLE_DEVICES"], "3,5")


class GenerateCtrScriptTests(unittest.TestCase):
    def _task_config(self, **overrides):
        config = {
            "hardware_type": "gpu",
            "port": 9010,
            "model_path": "/mnt/models/ctr",
            "served_model_name": "ctr-model",
            "device_ids": [0],
        }
        config.update(overrides)
        return config

    def test_generates_script_with_replaced_params(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                name, mapped = ctr.generate_ctr_script(
                    self._task_config(), tmp
                )
            self.assertEqual(name, "start_ctr_serv.sh")
            self.assertEqual(mapped, tmp)
            script = Path(tmp) / "start_ctr_serv.sh"
            self.assertTrue(script.exists())
            content = script.read_text(encoding="utf-8")
            self.assertNotIn("{PORT}", content)
            self.assertNotIn("{HARDWARE_TYPE}", content)
            self.assertNotIn("{GPU_MODEL_GFLAG}", content)
            self.assertNotIn("{ENABLE_GE_INFER_ENGINE}", content)
            self.assertIn("9010", content)
            self.assertIn("ctr-model", content)
            self.assertIn("/mnt/models/ctr", content)
            # gflags 值对齐 ctr-regression-test 格式（大写首字母）
            self.assertIn("--gpu_model=True", content)
            # NPU 推理引擎切换默认关闭（GPU 模式）
            self.assertIn(
                "--enable_replace_xla_infer_engine_to_ge_infer_engine=false",
                content,
            )
            # LD_LIBRARY_PATH 对齐 cuda12.8 镜像 symlink 路径
            self.assertIn("/usr/local/cuda/lib64", content)
            self.assertIn("/usr/local/TensorRT/lib", content)
            self.assertTrue(os.access(script, os.X_OK))

    def test_extensiable_param_inserted(self):
        config = self._task_config(
            **{"9n_predictor_extensiable_param": {"thread_num": 8, "enable_bean": 1}}
        )
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(config, tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # 已存在参数用 sed 原地更新，新参数追加到末尾
            self.assertIn('grep -qE "^-{1,2}thread_num="', content)
            self.assertIn(
                'sed -i -E "s|^-{1,2}thread_num=.*|--thread_num=8|"',
                content,
            )
            self.assertIn(
                'echo "--thread_num=8" >> "${GFLAG_FILE}"', content
            )
            self.assertIn(
                'echo "--enable_bean=1" >> "${GFLAG_FILE}"', content
            )
            self.assertNotIn("$CTR_EXTENSIABLE_GFLAGS", content)

    def test_extensiable_param_dedup_with_heredoc(self):
        """扩展参数与 heredoc 基础配置重复时用 sed 原地更新，不盲目追加。

        生产模板 heredoc 已含 -num_threads=16 / --batch_size=100，
        扩展参数 num_threads=8 / batch_size=50 应生成 sed 更新命令
        而非 echo 追加，避免生成重复行造成混淆。
        """
        config = self._task_config(
            **{"9n_predictor_extensiable_param": {"num_threads": 8, "batch_size": 50}}
        )
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(config, tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # sed 原地更新（num_threads/batch_size 在 heredoc 中已存在）
            self.assertIn(
                'sed -i -E "s|^-{1,2}num_threads=.*|--num_threads=8|"',
                content,
            )
            self.assertIn(
                'sed -i -E "s|^-{1,2}batch_size=.*|--batch_size=50|"',
                content,
            )

    def test_extensiable_param_value_with_slash_uses_pipe_delimiter(self):
        """值含 / 时 sed 用 | 分隔符，避免路径值破坏 sed 命令。"""
        config = self._task_config(
            **{"9n_predictor_extensiable_param": {"log_dir": "/export/Logs"}}
        )
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(config, tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # sed 用 | 分隔符，值中的 / 不冲突
            self.assertIn(
                'sed -i -E "s|^-{1,2}log_dir=.*|--log_dir=/export/Logs|"',
                content,
            )

    def test_no_extensiable_param_placeholder_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("$CTR_EXTENSIABLE_GFLAGS", content)

    def test_bin_path_based_on_ctr_home(self):
        """PREDICTOR_BIN 基于自动解析的输出目录（ctr_home 未配置时）。

        task YAML 与 ctr_config.json 均未配置 ctr_home 时，
        自动解析为 {output_file_path}/9n_predictor，解压产物落在 outputs 目录。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value={}
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # 发布包布局：二进制在 {output_dir}/9n_predictor/bin/ 下
            expected_home = tmp + "/9n_predictor"
            self.assertIn(
                f'PREDICTOR_BIN="{expected_home}/bin/9n_predictor_server"',
                content,
            )
            # 运行时文件在当前目录（outputs 任务目录）生成，无独立 serving 目录
            self.assertNotIn("SERVING_DIR", content)
            # 不应基于 model_path
            self.assertNotIn("/mnt/models/ctr/bin", content)
            self.assertNotIn('PREDICTOR_BIN="./', content)

    def test_bin_path_uses_ctr_home_from_task_config(self):
        """task_config 中的 ctr_home 可覆盖默认值。"""
        config = self._task_config(ctr_home="/opt/9n-predictor")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value={}
            ):
                ctr.generate_ctr_script(config, tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn(
                'PREDICTOR_BIN="/opt/9n-predictor/bin/9n_predictor_server"',
                content,
            )

    def test_bin_path_uses_ctr_home_from_ctr_config_defaults(self):
        """ctr_config.json 中的 ctr_home 作为默认值。"""
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                ctr,
                "_load_ctr_config_defaults",
                return_value={"ctr_home": "/data/9n-predictor"},
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn(
                'PREDICTOR_BIN="/data/9n-predictor/bin/9n_predictor_server"',
                content,
            )

    def test_bin_path_uses_home_from_allinone_services_entry(self):
        """allinone_services 条目的 home 字段作为 predictor 发布包路径。"""
        defaults = {
            "allinone_services": [
                {"name": "9n_predictor", "port": 9010,
                 "home": "/opt/9n-predictor"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn(
                'PREDICTOR_BIN="/opt/9n-predictor/bin/9n_predictor_server"',
                content,
            )

    def test_bin_path_task_config_ctr_home_overrides_svc_home(self):
        """task YAML 顶层 ctr_home 优先于 allinone_services 条目 home。"""
        defaults = {
            "allinone_services": [
                {"name": "9n_predictor", "port": 9010,
                 "home": "/defaults/9n-predictor"},
            ],
        }
        config = self._task_config(ctr_home="/override/9n-predictor")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_script(config, tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn(
                'PREDICTOR_BIN="/override/9n-predictor/bin/9n_predictor_server"',
                content,
            )

    def test_gflag_file_uses_relative_path(self):
        """GFLAG_FILE 等路径相对于服务专属 RUNTIME_DIR（./conf/...）。

        allinone 多服务共享任务输出目录，各服务先 cd 到专属子目录
        （如 ./9n_predictor），再以相对路径 ./conf/ 生成配置，
        避免后启动服务 rm -rf ./conf 删掉先启动服务的配置。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # 服务专属运行时子目录
            self.assertIn('RUNTIME_DIR="./9n_predictor"', content)
            self.assertIn('cd "${RUNTIME_DIR}"', content)
            # GFLAG_FILE 使用 ./conf/ 相对路径（相对于 RUNTIME_DIR）
            self.assertIn('GFLAG_FILE="./conf/9n_predictor_server.gflags"', content)
            self.assertIn('DICT_CONF_FILE="./conf/dict.conf"', content)
            # 不应 cd 到发布包目录，运行时文件在 RUNTIME_DIR 内
            self.assertNotIn("SERVING_DIR", content)

    def test_predictor_bin_existence_check(self):
        """二进制文件不存在时应提前报错退出。"""
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn('if [ ! -f "${PREDICTOR_BIN}" ]', content)
            self.assertIn("exit 1", content)

    def test_runtime_files_in_current_dir_not_output(self):
        """运行时文件在当前目录（outputs 任务目录）生成，不写入编译产物目录。"""
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # 无独立 serving 目录，运行时文件在当前 outputs 目录
            self.assertNotIn("SERVING_DIR", content)
            self.assertNotIn("9n_predictor/serving", content)
            # 二进制用绝对路径执行
            self.assertIn('"${PREDICTOR_BIN}" --flagfile=', content)
            self.assertNotIn("./bin/9n_predictor_server", content)

    def test_binary_runs_in_background_with_nohup(self):
        """二进制后台运行（nohup + &），避免 exec_in_container 同步阻塞。

        scheduler 的 exec_in_container 同步执行启动脚本，若二进制前台
        运行，服务进程永不退出，exec 将阻塞至 startup_timeout。
        对齐 xllm 模板的后台启动模式：nohup + 日志重定向 + PID 文件。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # nohup 后台运行
            self.assertIn("nohup", content)
            self.assertIn(
                '"${PREDICTOR_BIN}" --flagfile=./conf/9n_predictor_server.gflags',
                content,
            )
            # 日志重定向到 logs 目录
            self.assertIn(
                "> ./logs/9n_predictor_server.log 2>&1 &",
                content,
            )
            # PID 记录
            self.assertIn("PREDICTOR_PID=$!", content)
            self.assertIn(
                '> ./logs/9n_predictor_server.pid', content
            )
            # 立即退出检查（kill -0 探测进程存活）
            self.assertIn('kill -0 "${PREDICTOR_PID}"', content)

    def test_runtime_dirs_always_created(self):
        """运行时目录（logs/jsf/ducc_data）首次运行时也必须创建。

        清理循环只在目录已存在时清理，首次运行时 ./logs 不存在，
        nohup 日志重定向会失败（No such file or directory）。
        mkdir -p 保证目录总是存在。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # mkdir -p 无条件创建运行时目录
            self.assertIn(
                "mkdir -p ./logs ./jsf ./ducc_data", content
            )

    def test_dict_conf_model_path_direct(self):
        """dict.conf 直接写入 model_path，无探测逻辑。

        LocalVersionManager 自行扫描 path 下数字版本号子目录加载模型，
        模板不做任何目录结构探测/校验。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # dict.conf 直接写入 {MODEL_PATH} 替换后的值
            self.assertIn('"path": "/mnt/models/ctr"', content)
            # 含 update_interval:-1（禁止自动更新模型注册）
            self.assertIn('"update_interval": -1', content)
            # 无探测逻辑
            self.assertNotIn("VERSION_DIR", content)
            self.assertNotIn("MODEL_DATA_PATH", content)
            self.assertNotIn("is not numeric", content)
            self.assertNotIn("model_versions", content)

    def test_extensiable_param_dict_conf_group(self):
        """dict_conf 分组渲染到 dict.conf，不写入 gflags。

        9n_predictor_extensiable_param 按配置文件分组，dict_conf 子字典的
        字段渲染为 dict.conf JSON 扩展片段（DICT_CONF_EXTENSIBLE 占位符），
        不透传到 gflags 文件。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(
                    self._task_config(
                        **{
                            "9n_predictor_extensiable_param": {
                                "dict_conf": {
                                    "ps_jsf_prefix": "pred-gp-g36281m115486-ht"
                                }
                            }
                        }
                    ),
                    tmp,
                )
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # ps_jsf_prefix 渲染为 dict.conf 字段
            self.assertIn(
                '"ps_jsf_prefix": "pred-gp-g36281m115486-ht"', content
            )
            # update_interval 行末尾带逗号（扩展字段在其后）
            self.assertIn('"update_interval": -1,', content)
            # 占位符已全部替换
            self.assertNotIn("{DICT_CONF_EXTENSIBLE}", content)
            # 不写入 gflags 透传（dict.conf 字段非 gflags 参数）
            self.assertNotIn("--ps_jsf_prefix=", content)
            # 注释中的占位符引用不应被替换为多行片段导致注释泄漏
            # （泄漏行失去 # 前缀会被 shell 当作命令执行）。
            # 合法行仅为注释或 heredoc 内的纯 JSON 行（行尾无注释文字）。
            json_line_re = re.compile(
                r'^\s*"ps_jsf_prefix":\s*"[^"]*"\s*$'
            )
            for line in content.splitlines():
                if '"ps_jsf_prefix"' in line:
                    self.assertTrue(
                        line.lstrip().startswith("#")
                        or json_line_re.match(line),
                        f"ps_jsf_prefix 泄漏到非注释非 JSON 行: {line!r}",
                    )

    def test_extensiable_param_dict_conf_empty(self):
        """无 dict_conf 分组时 dict.conf 保持基础三字段结构。

        即使 9n_predictor_extensiable_param 存在 gflags 分组/扁平键，
        dict.conf 也不含扩展字段。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(
                    self._task_config(
                        **{"9n_predictor_extensiable_param": {"thread_num": 8}}
                    ),
                    tmp,
                )
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # 无 ps_jsf_prefix 字段（带引号区分注释中的说明文字）
            self.assertNotIn('"ps_jsf_prefix"', content)
            # update_interval 行末尾无逗号
            self.assertIn('"update_interval": -1\n', content)
            # 扁平键正常透传 gflags
            self.assertIn("--thread_num=8", content)

    def test_extensiable_param_grouped_mixed(self):
        """gflags 分组 + dict_conf 分组 + 扁平键混用。

        扁平键与 gflags 子字典均透传 gflags，dict_conf 子字典
        渲染到 dict.conf，三者互不干扰。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(
                    self._task_config(
                        **{
                            "9n_predictor_extensiable_param": {
                                "gflags": {"enable_bean": 1},
                                "dict_conf": {
                                    "ps_jsf_prefix": "pred-gp-g36281m115486-ht"
                                },
                                "thread_num": 8,
                            }
                        }
                    ),
                    tmp,
                )
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # gflags 分组和扁平键均透传 gflags
            self.assertIn("--enable_bean=1", content)
            self.assertIn("--thread_num=8", content)
            # dict.conf 分组渲染到 dict.conf
            self.assertIn(
                '"ps_jsf_prefix": "pred-gp-g36281m115486-ht"', content
            )
            self.assertNotIn("--ps_jsf_prefix=", content)

    def test_dict_conf_ext_multiple_fields_types(self):
        """dict.conf 分组支持多字段及非字符串类型。

        str 加引号，int/bool 按 JSON 原生类型输出（json.dumps）。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(
                    self._task_config(
                        **{
                            "9n_predictor_extensiable_param": {
                                "dict_conf": {
                                    "ps_jsf_prefix": "pred-gp-xxx-ht",
                                    "update_interval": 5,
                                    "enable_debug": True,
                                }
                            }
                        }
                    ),
                    tmp,
                )
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # str 加引号
            self.assertIn('"ps_jsf_prefix": "pred-gp-xxx-ht"', content)
            # int 不加引号
            self.assertIn('"update_interval": 5', content)
            # bool 输出 true（JSON 小写）
            self.assertIn('"enable_debug": true', content)

    def test_gflags_generated_inline_with_heredoc(self):
        """gflags 文件由 heredoc 内置生成，含正确 port 和 gpu_model。"""
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # heredoc 生成 gflags，端口和硬件模式直接写入
            self.assertIn("cat > \"${GFLAG_FILE}\" << 'GFLAGS_EOF'", content)
            self.assertIn("-port=9010", content)
            self.assertIn("--gpu_model=True", content)
            self.assertIn(
                "--enable_replace_xla_infer_engine_to_ge_infer_engine=false",
                content,
            )
            # 无扩展参数时不生成 sed 命令
            self.assertNotIn("sed -i", content)

    def test_gflags_heredoc_contains_production_config(self):
        """gflags heredoc 对齐生产 pred-fundscale-unified 典型配置。"""
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # 生产关键参数（jsf/ducc/jimdb/ps/cuda_graph/onnx 等）
            self.assertIn(
                "-platform=pred-fundscale-unirank-ht-8layer-v6-2-test",
                content,
            )
            self.assertIn(
                "--jsf_alias=pred-fundscale-unirank-ht-8layer-v6-2-test",
                content,
            )
            self.assertIn(
                "-jsf_protocol_server_port=9010",
                content,
            )
            self.assertIn("--enable_ucc=false", content)
            # 本地 conf 参数（enable_ucc=false 时回退本地 conf 文件）
            self.assertIn("--conf_path=./conf", content)
            self.assertIn("--conf_ratelimit_file=ratelimit.json", content)
            self.assertIn("--permits_percentage=0.4", content)
            self.assertIn("--default_qps_benchmark=1000", content)
            self.assertIn("--undef_qps_benchmark=1000", content)
            # JimDB 默认预发 space（与生产 space 15181 物理隔离）
            self.assertIn("--jimdb_space_id=28531", content)
            self.assertIn("--jimdb_token=3451446873081173308", content)
            self.assertIn("--jimdb_cfs_url=cfs.jim.jd.local", content)
            # jimdb SDK socket 前置条件（6.1 节）：显式指定短路径
            # /tmp/jimdb，规避 SDK 空值时按 CWD 拼出的绝对路径超
            # sun_path 108 字节（"manager unix sock path is too length"）；
            # 启动前将发布包 bin/ 复制到 /tmp/jimdb/bin
            self.assertIn("--jimdb_unix_socket_root_path=/tmp/jimdb", content)
            self.assertIn("mkdir -p /tmp/jimdb", content)
            # 断言 6.1 节复制命令（BIN_PATH 渲染为 tmp 目录，断言固定后缀）
            self.assertIn('cp -a "', content)
            self.assertIn('/9n_predictor/bin" /tmp/jimdb/bin', content)
            self.assertIn("--ps_multi_model=true", content)
            # 单机测试场景 enable_vvm=false（allinone 部署 remoteps 时
            # 可通过 9n_predictor_extensiable_param 覆盖为 true）
            self.assertIn("--enable_vvm=false", content)
            self.assertIn("--enable_cuda_graph=true", content)
            self.assertIn("--batch_bucket=1", content)
            self.assertIn(
                "--business_domain=pred-fundscale-unified@test@0",
                content,
            )
            # ONNX 推理参数（典型配置新增）
            self.assertIn("--enable_onnx=true", content)
            self.assertIn("--onnx_instance_num=4", content)
            self.assertIn("--max_seq_len=4000", content)
            self.assertIn("--enable_flatten_batch_size=true", content)
            # 日志目录使用当前目录 ./logs（非生产 /export/Logs）
            self.assertIn("-log_dir=./logs", content)
            self.assertIn("-num_threads=16", content)
            # NPU 配置段（精度模式/算子融合/ai_core，NPU 推理引擎切换由
            # hardware_type 决定：GPU 时 false，NPU 时 true）
            self.assertIn("--op_precision_mode_ini_file", content)
            self.assertIn("--fusion_switch_file", content)
            self.assertIn(
                "--enable_replace_xla_infer_engine_to_ge_infer_engine=false",
                content,
            )

    def test_npu_mode_script(self):
        """NPU 模式：gflags 启用 GE 推理引擎，环境 source Ascend toolkit。"""
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(
                    self._task_config(hardware_type="npu"), tmp
                )
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # NPU: gpu_model=False + GE 推理引擎启用
            self.assertIn("--gpu_model=False", content)
            self.assertIn(
                "--enable_replace_xla_infer_engine_to_ge_infer_engine=true",
                content,
            )
            # NPU 环境分支生效：if [ "npu" = "npu" ]
            self.assertIn(
                "/usr/local/Ascend/ascend-toolkit/set_env.sh", content
            )
            self.assertIn("ASCEND_RT_VISIBLE_DEVICES=\"0\"", content)
            # GPU 分支条件不满足：if [ "npu" = "gpu" ]
            self.assertIn('if [ "npu" = "gpu" ]', content)
            self.assertIn('elif [ "npu" = "npu" ]', content)
            # CANN TBE Python 依赖（decorator 缺失时 pip 安装，
            # 修复 GEInitialize 4294967295）
            self.assertIn('python3 -c "import decorator"', content)
            self.assertIn("pip3 install", content)
            self.assertIn("decorator sympy scipy attrs psutil absl-py", content)

    def test_cpu_mode_script(self):
        """CPU 模式：GPU/NPU 环境分支均不满足。"""
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(
                    self._task_config(hardware_type="cpu"), tmp
                )
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn("--gpu_model=False", content)
            self.assertIn(
                "--enable_replace_xla_infer_engine_to_ge_infer_engine=false",
                content,
            )
            # CPU: GPU 和 NPU 分支条件均不满足
            self.assertIn('if [ "cpu" = "gpu" ]', content)
            self.assertIn('elif [ "cpu" = "npu" ]', content)

    def test_conf_files_generated_inline(self):
        """processor_set.conf、processor.conf、jsf-consumer.xml 内置生成。"""
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn("mkdir -p ./conf", content)
            self.assertIn(
                "cat > ./conf/processor_set.conf << 'PSET_EOF'", content
            )
            self.assertIn(
                "cat > ./conf/processor.conf << 'PROC_EOF'", content
            )
            self.assertIn(
                "cat > ./conf/jsf-consumer.xml << 'JSF_EOF'", content
            )
            self.assertIn("GeneralInference", content)
            self.assertIn("TFModelProcessor", content)

    def test_predictor_ge_config_files_generated(self):
        """implmode.ini 与 fusionSwitch.cfg 内置生成（GEInitialize 依赖）。

        回归测试：gflags 无条件引用 --op_precision_mode_ini_file 和
        --fusion_switch_file，NPU 场景 GEInitialize 加载这两个文件，
        缺失会导致 GEInitialize 返回 -1 → GE 未初始化 → AddGraph 失败。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
        # gflags 引用路径
        self.assertIn(
            "--op_precision_mode_ini_file=./conf/implmode.ini", content
        )
        self.assertIn(
            "--fusion_switch_file=./conf/fusionSwitch.cfg", content
        )
        # implmode.ini heredoc 生成
        self.assertIn(
            "cat > ./conf/implmode.ini << 'IMPLMODE_EOF'", content
        )
        self.assertIn(
            "Conv2D=enable_float_32_execution", content
        )
        self.assertIn("GatherV2=high_performance", content)
        # fusionSwitch.cfg heredoc 生成
        self.assertIn(
            "cat > ./conf/fusionSwitch.cfg << 'FUSION_EOF'", content
        )
        self.assertIn("GraphFusion", content)
        self.assertIn("UBFusion", content)
        self.assertIn("SubMulConcatFusionPass", content)

    def test_no_external_conf_mount_dependency(self):
        """不依赖 /mnt/ctr-conf 外部挂载，conf 全部内置生成。"""
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("/mnt/ctr-conf", content)
            self.assertNotIn("cp -a /mnt/ctr-conf", content)


class GetAllinoneServicesTests(unittest.TestCase):
    """get_allinone_services 单元测试。"""

    DEFAULT_SERVICES = [
        {"name": "9n_predictor", "port": 9010,
         "startup_command": "", "image_name": "pred-img", "optional": False},
        {"name": "9n_proxy", "port": 9011,
         "startup_command": "proxy_cmd", "image_name": "proxy-img",
         "optional": False},
        {"name": "9n_featureserver", "port": 9012,
         "startup_command": "fs_cmd", "image_name": "fs-img",
         "optional": False},
        {"name": "9n_remoteps", "port": 9013,
         "startup_command": "rps_cmd", "image_name": "rps-img",
         "optional": True, "enable_key": "enable_remoteps"},
    ]

    def test_optional_service_skipped_by_default(self):
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        names = [s["name"] for s in services]
        self.assertNotIn("9n_remoteps", names)
        self.assertEqual(len(services), 3)

    def test_optional_service_enabled_by_config(self):
        services = ctr.get_allinone_services(
            {"enable_remoteps": True},
            defaults={"allinone_services": self.DEFAULT_SERVICES},
        )
        names = [s["name"] for s in services]
        self.assertIn("9n_remoteps", names)
        self.assertEqual(len(services), 4)

    def test_duplicate_names_raise(self):
        bad = [
            {"name": "svc", "port": 9010},
            {"name": "svc", "port": 9011},
        ]
        with self.assertRaises(ValueError):
            ctr.get_allinone_services(
                {}, defaults={"allinone_services": bad}
            )

    def test_duplicate_ports_raise(self):
        bad = [
            {"name": "a", "port": 9010},
            {"name": "b", "port": 9010},
        ]
        with self.assertRaises(ValueError):
            ctr.get_allinone_services(
                {}, defaults={"allinone_services": bad}
            )

    def test_task_config_overrides_service_list(self):
        custom = [{"name": "custom_svc", "port": 9999,
                    "startup_command": "cmd"}]
        services = ctr.get_allinone_services(
            {"allinone_services": custom},
            defaults={"allinone_services": self.DEFAULT_SERVICES,
                      "gpu_image_name": "pred-gpu-img"},
        )
        self.assertEqual(len(services), 1)
        self.assertEqual(services[0]["name"], "custom_svc")

    def test_enabled_services_whitelist_filters(self):
        """enabled_services 白名单：只部署列表中的服务。"""
        services = ctr.get_allinone_services(
            {"enabled_services": ["9n_predictor"]},
            defaults={"allinone_services": self.DEFAULT_SERVICES},
        )
        names = [s["name"] for s in services]
        self.assertEqual(names, ["9n_predictor"])

    def test_enabled_services_multiple_entries(self):
        """enabled_services 白名单：保留多个指定服务。"""
        services = ctr.get_allinone_services(
            {"enabled_services": ["9n_predictor", "9n_featureserver"]},
            defaults={"allinone_services": self.DEFAULT_SERVICES},
        )
        names = [s["name"] for s in services]
        self.assertEqual(names, ["9n_predictor", "9n_featureserver"])

    def test_enabled_services_empty_deploys_all(self):
        """enabled_services 为空列表时部署全部非可选服务。"""
        services = ctr.get_allinone_services(
            {"enabled_services": []},
            defaults={"allinone_services": self.DEFAULT_SERVICES},
        )
        names = [s["name"] for s in services]
        self.assertEqual(len(names), 3)
        self.assertNotIn("9n_remoteps", names)

    def test_enabled_services_with_optional_service(self):
        """白名单含 optional 服务时仍受 enable_key 控制。"""
        services = ctr.get_allinone_services(
            {"enabled_services": ["9n_remoteps"], "enable_remoteps": True},
            defaults={"allinone_services": self.DEFAULT_SERVICES},
        )
        names = [s["name"] for s in services]
        self.assertEqual(names, ["9n_remoteps"])

    def test_enabled_services_optional_without_enable_key(self):
        """白名单含 optional 服务但未开 enable_key 时不部署。"""
        services = ctr.get_allinone_services(
            {"enabled_services": ["9n_remoteps"]},
            defaults={"allinone_services": self.DEFAULT_SERVICES},
        )
        self.assertEqual(services, [])

    def test_enabled_services_with_allinone_services_override(self):
        """白名单对 allinone_services 整体覆盖后的列表同样生效。"""
        custom = [
            {"name": "svc_a", "port": 9001, "startup_command": "cmd_a"},
            {"name": "svc_b", "port": 9002, "startup_command": "cmd_b"},
        ]
        services = ctr.get_allinone_services(
            {"allinone_services": custom, "enabled_services": ["svc_b"]},
            defaults={"allinone_services": self.DEFAULT_SERVICES,
                      "gpu_image_name": "pred-gpu-img"},
        )
        names = [s["name"] for s in services]
        self.assertEqual(names, ["svc_b"])

    def test_empty_services_returns_empty_list(self):
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": []}
        )
        self.assertEqual(services, [])

    def test_shard_count_expands_into_multiple_entries(self):
        """shard_count > 1 时按分片数展开为多个服务条目。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "image_name": "pred-img", "optional": False},
            {"name": "9n_remoteps", "port": 9013, "optional": False,
             "shard_count": 3,
             "startup_command": "rps --shard={shard_index}"},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def,
                          "gpu_image_name": "pred-gpu-img"}
        )
        names = [s["name"] for s in services]
        self.assertEqual(
            names, ["9n_predictor", "9n_remoteps-0", "9n_remoteps-1",
                    "9n_remoteps-2"]
        )

    def test_shard_ports_increment_from_base(self):
        """分片端口从 base_port 起递增。"""
        services_def = [
            {"name": "9n_remoteps", "port": 9013, "optional": False,
             "shard_count": 4, "startup_command": "rps"},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def,
                          "gpu_image_name": "pred-gpu-img"}
        )
        ports = [s["port"] for s in services]
        self.assertEqual(ports, [9013, 9014, 9015, 9016])

    def test_shard_startup_command_placeholder_substituted(self):
        """startup_command 中 {shard_index}/{shard_count} 被替换。"""
        services_def = [
            {"name": "9n_remoteps", "port": 9013, "optional": False,
             "shard_count": 2,
             "startup_command": "rps --idx={shard_index} --total={shard_count}"},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def,
                          "gpu_image_name": "pred-gpu-img"}
        )
        self.assertEqual(
            services[0]["startup_command"], "rps --idx=0 --total=2"
        )
        self.assertEqual(
            services[1]["startup_command"], "rps --idx=1 --total=2"
        )

    def test_shard_startup_command_shell_variable_preserved(self):
        """回归测试：${shard_index} 等 shell 变量引用不被占位符替换误伤。"""
        services_def = [
            {"name": "9n_remoteps", "port": 9013, "optional": False,
             "shard_count": 2,
             "startup_command": "rps --idx={shard_index} "
                                "--var=${shard_index} --n={shard_count}"},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def,
                          "gpu_image_name": "pred-gpu-img"}
        )
        # {shard_index} 占位符被替换，${shard_index} shell 变量保留
        self.assertEqual(
            services[0]["startup_command"],
            "rps --idx=0 --var=${shard_index} --n=2"
        )
        self.assertEqual(
            services[1]["startup_command"],
            "rps --idx=1 --var=${shard_index} --n=2"
        )

    def test_top_level_shard_count_override(self):
        """task YAML 的 {base_name}_shard_count 覆盖服务条目 shard_count。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "image_name": "pred-img", "optional": False},
            {"name": "9n_remoteps", "port": 8010, "optional": False,
             "shard_count": 1, "startup_command": "rps --idx={shard_index}"},
        ]
        # task YAML 便捷覆盖：9n_remoteps_shard_count=2 覆盖条目内 shard_count=1
        services = ctr.get_allinone_services(
            {"9n_remoteps_shard_count": 2},
            defaults={"allinone_services": services_def,
                      "gpu_image_name": "pred-gpu-img"}
        )
        names = [s["name"] for s in services]
        self.assertEqual(names, ["9n_predictor", "9n_remoteps-0", "9n_remoteps-1"])
        ports = [s["port"] for s in services if s["name"] != "9n_predictor"]
        self.assertEqual(ports, [8010, 8011])
        # 分片元数据正确
        rps0 = next(s for s in services if s["name"] == "9n_remoteps-0")
        self.assertEqual(rps0["shard_index"], 0)
        self.assertEqual(rps0["shard_count"], 2)
        self.assertEqual(rps0["base_name"], "9n_remoteps")
        self.assertEqual(rps0["startup_command"], "rps --idx=0")

    def test_top_level_shard_count_override_absent_uses_entry_value(self):
        """无 {base_name}_shard_count 覆盖时沿用服务条目 shard_count。"""
        services_def = [
            {"name": "9n_remoteps", "port": 8010, "optional": False,
             "shard_count": 1, "startup_command": "rps"},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def,
                          "gpu_image_name": "pred-gpu-img"}
        )
        # 无覆盖，shard_count=1 不展开
        self.assertEqual(len(services), 1)
        self.assertEqual(services[0]["name"], "9n_remoteps")

    def test_service_level_port_override_sharded(self):
        """{base_name}_port 覆盖服务基准端口，分片从新基准递增。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "image_name": "pred-img", "optional": False},
            {"name": "9n_remoteps", "port": 8010, "optional": False,
             "shard_count": 2, "startup_command": "rps"},
        ]
        # 9n_remoteps_port=8110 覆盖条目 port=8010，分片 8110/8111
        services = ctr.get_allinone_services(
            {"9n_remoteps_port": 8110},
            defaults={"allinone_services": services_def,
                      "gpu_image_name": "pred-gpu-img"}
        )
        rps_ports = [s["port"] for s in services if s["base_name"] == "9n_remoteps"]
        self.assertEqual(rps_ports, [8110, 8111])
        # predictor 未覆盖，保持条目端口
        pred = next(s for s in services if s["name"] == "9n_predictor")
        self.assertEqual(pred["port"], 9010)

    def test_service_level_port_override_predictor_beats_top_port(self):
        """9n_predictor_port 优先级高于顶层 port（更明确的服务级配置胜出）。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "image_name": "pred-img", "optional": False},
        ]
        services = ctr.get_allinone_services(
            {"port": 8010, "9n_predictor_port": 9020},
            defaults={"allinone_services": services_def}
        )
        self.assertEqual(services[0]["port"], 9020)

    def test_top_port_predictor_plus_service_port_remoteps_no_conflict(self):
        """顶层 port 覆盖 predictor + 9n_remoteps_port 区分 remoteps，按服务区分避免冲突。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "image_name": "pred-img", "optional": False},
            {"name": "9n_remoteps", "port": 8010, "optional": False,
             "shard_count": 2, "startup_command": "rps"},
        ]
        # e2e yaml 场景：predictor 对齐生产 8010，remoteps 独立基准 8110
        services = ctr.get_allinone_services(
            {"port": 8010, "9n_remoteps_port": 8110},
            defaults={"allinone_services": services_def,
                      "gpu_image_name": "pred-gpu-img"}
        )
        pred = next(s for s in services if s["name"] == "9n_predictor")
        self.assertEqual(pred["port"], 8010)
        rps_ports = [s["port"] for s in services if s["base_name"] == "9n_remoteps"]
        self.assertEqual(rps_ports, [8110, 8111])
        # 单机部署（无 deployment）端口全局唯一，不冲突
        all_ports = [s["port"] for s in services]
        self.assertEqual(len(all_ports), len(set(all_ports)))

    def test_service_level_port_override_absent_uses_entry_value(self):
        """无 {base_name}_port 覆盖时沿用服务条目端口（向后兼容）。"""
        services_def = [
            {"name": "9n_remoteps", "port": 8010, "optional": False,
             "shard_count": 1, "startup_command": "rps"},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def,
                          "gpu_image_name": "pred-gpu-img"}
        )
        self.assertEqual(services[0]["port"], 8010)

    def test_shard_count_1_no_expansion(self):
        """shard_count=1（默认）不展开，name 无后缀。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "image_name": "pred-img", "optional": False},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def}
        )
        self.assertEqual(len(services), 1)
        self.assertEqual(services[0]["name"], "9n_predictor")
        self.assertEqual(services[0]["shard_index"], 0)
        self.assertEqual(services[0]["shard_count"], 1)
        self.assertEqual(services[0]["base_name"], "9n_predictor")

    def test_shard_entries_carry_index_count_base_name(self):
        """展开后的分片条目附带 shard_index/shard_count/base_name。"""
        services_def = [
            {"name": "9n_remoteps", "port": 9013, "optional": False,
             "shard_count": 2, "startup_command": "rps"},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def,
                          "gpu_image_name": "pred-gpu-img"}
        )
        for idx, svc in enumerate(services):
            self.assertEqual(svc["shard_index"], idx)
            self.assertEqual(svc["shard_count"], 2)
            self.assertEqual(svc["base_name"], "9n_remoteps")

    def test_shard_port_conflict_with_other_service_raises(self):
        """分片端口范围与其他服务端口冲突时报错。"""
        bad = [
            {"name": "9n_featureserver", "port": 9014, "optional": False},
            {"name": "9n_remoteps", "port": 9013, "optional": False,
             "shard_count": 3, "startup_command": "rps"},
        ]
        with self.assertRaises(ValueError):
            ctr.get_allinone_services(
                {}, defaults={"allinone_services": bad}
            )

    def test_optional_sharded_service_skipped_when_disabled(self):
        """可选分片服务未启用时整体跳过，不展开。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "image_name": "pred-img", "optional": False},
            {"name": "9n_remoteps", "port": 9013, "optional": True,
             "enable_key": "enable_remoteps", "shard_count": 4,
             "startup_command": "rps"},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def}
        )
        self.assertEqual(len(services), 1)
        self.assertEqual(services[0]["name"], "9n_predictor")

    def test_optional_sharded_service_expanded_when_enabled(self):
        """可选分片服务启用后按 shard_count 展开。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "image_name": "pred-img", "optional": False},
            {"name": "9n_remoteps", "port": 9013, "optional": True,
             "enable_key": "enable_remoteps", "shard_count": 2,
             "startup_command": "rps --idx={shard_index}"},
        ]
        services = ctr.get_allinone_services(
            {"enable_remoteps": True},
            defaults={"allinone_services": services_def,
                      "gpu_image_name": "pred-gpu-img"},
        )
        self.assertEqual(len(services), 3)
        self.assertEqual(services[1]["name"], "9n_remoteps-0")
        self.assertEqual(services[2]["name"], "9n_remoteps-1")

    def test_top_level_port_overrides_predictor_port(self):
        """顶层 port 覆盖 predictor 服务条目端口（与 _build_script_params 一致）。"""
        services = ctr.get_allinone_services(
            {"port": 8010},
            defaults={"allinone_services": self.DEFAULT_SERVICES},
        )
        predictor = next(s for s in services if s["name"] == "9n_predictor")
        self.assertEqual(predictor["port"], 8010)
        # 其他服务端口不受影响
        proxy = next(s for s in services if s["name"] == "9n_proxy")
        self.assertEqual(proxy["port"], 9011)

    def test_top_level_port_override_applies_before_shard_expansion(self):
        """顶层 port 覆盖在分片展开前生效，分片端口从覆盖后基址递增。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "optional": False,
             "shard_count": 2, "startup_command": "pred"},
        ]
        services = ctr.get_allinone_services(
            {"port": 8010},
            defaults={"allinone_services": services_def,
                      "gpu_image_name": "pred-gpu-img"},
        )
        ports = [s["port"] for s in services]
        self.assertEqual(ports, [8010, 8011])

    def test_startup_order_sorts_services_ascending(self):
        """startup_order 控制服务启动顺序：升序排列。"""
        services_def = [
            {"name": "9n_proxy", "port": 9011, "startup_command": "proxy",
             "image_name": "proxy-img", "optional": False,
             "startup_order": 40},
            {"name": "9n_remoteps", "port": 9013, "startup_command": "rps",
             "image_name": "rps-img", "optional": False,
             "startup_order": 10},
            {"name": "9n_featureserver", "port": 9012, "startup_command": "fs",
             "image_name": "fs-img", "optional": False,
             "startup_order": 30},
            {"name": "9n_predictor", "port": 9010, "startup_command": "pred",
             "image_name": "pred-img", "optional": False,
             "startup_order": 20},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def}
        )
        names = [s["name"] for s in services]
        self.assertEqual(
            names, ["9n_remoteps", "9n_predictor",
                    "9n_featureserver", "9n_proxy"]
        )

    def test_startup_order_default_100_sorts_last(self):
        """未指定 startup_order 的服务缺省值 100，排在显式低值之后。"""
        services_def = [
            {"name": "svc_unspecified", "port": 9020,
             "startup_command": "cmd_u", "image_name": "img-u",
             "optional": False},
            {"name": "svc_early", "port": 9010,
             "startup_command": "cmd_e", "image_name": "img-e",
             "optional": False, "startup_order": 5},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def}
        )
        names = [s["name"] for s in services]
        self.assertEqual(names, ["svc_early", "svc_unspecified"])

    def test_startup_order_shard_entries_stay_adjacent(self):
        """分片展开后同 base_name 的分片条目排序后仍相邻。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "startup_command": "pred",
             "image_name": "pred-img", "optional": False,
             "startup_order": 20},
            {"name": "9n_remoteps", "port": 9013, "startup_command": "rps",
             "image_name": "rps-img", "optional": False,
             "startup_order": 10, "shard_count": 3},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def}
        )
        names = [s["name"] for s in services]
        # remoteps 3 个分片相邻，排在 predictor 之前
        self.assertEqual(
            names, ["9n_remoteps-0", "9n_remoteps-1",
                    "9n_remoteps-2", "9n_predictor"]
        )

    def test_startup_order_stable_preserves_definition_order(self):
        """相同 startup_order 的服务保持定义顺序（稳定排序）。"""
        services_def = [
            {"name": "svc_a", "port": 9010, "startup_command": "a",
             "image_name": "img-a", "optional": False, "startup_order": 50},
            {"name": "svc_b", "port": 9011, "startup_command": "b",
             "image_name": "img-b", "optional": False, "startup_order": 50},
            {"name": "svc_c", "port": 9012, "startup_command": "c",
             "image_name": "img-c", "optional": False, "startup_order": 50},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def}
        )
        names = [s["name"] for s in services]
        self.assertEqual(names, ["svc_a", "svc_b", "svc_c"])


class GetCtrBenchmarkEndpointTests(unittest.TestCase):
    """get_ctr_benchmark_endpoint 单元测试。"""

    DEFAULTS = {
        "benchmark_target_service": "9n_predictor",
        "gpu_image_name": "pred-gpu-img",
        "allinone_services": [
            {"name": "9n_predictor", "port": 9010, "image_name": "pred-img", "optional": False},
            {"name": "9n_proxy", "port": 9011, "optional": False},
        ],
    }

    def test_default_target_predictor(self):
        host, port = ctr.get_ctr_benchmark_endpoint(
            {}, defaults=self.DEFAULTS
        )
        self.assertEqual(host, "127.0.0.1")
        self.assertEqual(port, 9010)

    def test_target_proxy(self):
        host, port = ctr.get_ctr_benchmark_endpoint(
            {"benchmark_target_service": "9n_proxy"},
            defaults=self.DEFAULTS,
        )
        self.assertEqual(port, 9011)

    def test_fallback_when_target_not_enabled(self):
        host, port = ctr.get_ctr_benchmark_endpoint(
            {"benchmark_target_service": "9n_nonexistent"},
            defaults=self.DEFAULTS,
        )
        self.assertEqual(port, 9010)

    def test_top_level_port_override_reflected_in_endpoint(self):
        """顶层 port 覆盖 predictor 端口后，benchmark 端点同步使用覆盖端口。"""
        host, port = ctr.get_ctr_benchmark_endpoint(
            {"port": 8010}, defaults=self.DEFAULTS,
        )
        self.assertEqual(port, 8010)

    def test_predictor_port_key_reflected_in_endpoint(self):
        """9n_predictor_port 覆盖 predictor 端口后，benchmark 端点同步使用。"""
        host, port = ctr.get_ctr_benchmark_endpoint(
            {"9n_predictor_port": 9500}, defaults=self.DEFAULTS,
        )
        self.assertEqual(port, 9500)

    def test_predictor_port_key_beats_top_level_port_in_endpoint(self):
        """9n_predictor_port 优先级高于顶层 port。"""
        host, port = ctr.get_ctr_benchmark_endpoint(
            {"port": 8010, "9n_predictor_port": 9500},
            defaults=self.DEFAULTS,
        )
        self.assertEqual(port, 9500)

    def test_host_0_0_0_0_normalized(self):
        host, port = ctr.get_ctr_benchmark_endpoint(
            {"host_addr": "0.0.0.0"}, defaults=self.DEFAULTS
        )
        self.assertEqual(host, "127.0.0.1")

    def test_sharded_target_falls_back_to_first_shard(self):
        """目标服务被分片展开后，回退到首个分片端口。"""
        defaults = {
            "benchmark_target_service": "9n_predictor",
            "gpu_image_name": "pred-gpu-img",
            "allinone_services": [
                {"name": "9n_predictor", "port": 9010, "image_name": "pred-img", "optional": False},
                {"name": "9n_remoteps", "port": 9020, "optional": False,
                 "shard_count": 3, "startup_command": "rps"},
            ],
        }
        host, port = ctr.get_ctr_benchmark_endpoint(
            {"benchmark_target_service": "9n_remoteps"},
            defaults=defaults,
        )
        self.assertEqual(port, 9020)


class GenerateCtrServCommandsTests(unittest.TestCase):
    """generate_ctr_serv_commands 单元测试（allinone 模式）。"""

    MOCK_DEFAULTS = {
        "gpu_image_name": "pred-gpu-img",
        "cpu_image_name": "pred-cpu-img",
        "npu_image_name": "pred-npu-img",
        "allinone_services": [
            {"name": "9n_predictor", "port": 9010,
             "home": "/workspace/9n-predictor",
             "predictor_bins_path": "",
             "startup_command": "", "image_name": "",
             "gpus": "all", "shm_size": "8g", "optional": False},
            {"name": "9n_proxy", "port": 9110,
             "home": "/workspace/9n_proxy",
             "script_template": "ctr_proxy_template.sh",
             "image_name": "",
             "gpus": "", "shm_size": "4g", "optional": False},
            {"name": "9n_featureserver", "port": 22690,
             "home": "/workspace/9n_feature_server",
             "script_template": "ctr_featureserver_template.sh",
             "image_name": "",
             "gpus": "", "shm_size": "4g", "optional": False},
        ],
    }

    def test_returns_allinone_commands_list(self):
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
        self.assertIsInstance(commands, list)
        self.assertEqual(len(commands), 3)
        names = [c["name"] for c in commands]
        self.assertEqual(names, ["9n_predictor", "9n_proxy",
                                 "9n_featureserver"])
        # predictor uses predictor template script
        self.assertIn(
            "bash start_ctr_9n_predictor.sh", commands[0]["startup_cmd"]
        )
        # predictor 按硬件类型选镜像；proxy/featureserver 始终 cpu 镜像
        self.assertEqual(commands[0]["image_name"], "pred-gpu-img")
        self.assertEqual(commands[1]["image_name"], "pred-cpu-img")
        self.assertEqual(commands[2]["image_name"], "pred-cpu-img")
        self.assertEqual(commands[0]["port"], 9010)
        # proxy uses proxy template script
        self.assertIn(
            "bash start_ctr_9n_proxy.sh", commands[1]["startup_cmd"]
        )
        self.assertEqual(commands[1]["port"], 9110)
        # featureserver uses featureserver template script
        self.assertIn(
            "bash start_ctr_9n_featureserver.sh", commands[2]["startup_cmd"]
        )
        self.assertEqual(commands[2]["port"], 22690)

    def test_instance_accepted_returns_commands_with_host(self):
        """instance 参数不再被拒绝——CTR 多机由 allinone 路径自管。

        传入 instance 时返回完整命令列表（含 host 字段），由 scheduler
        按各服务的 host 在对应主机容器中执行。
        """
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                cmd = ctr.generate_ctr_serv_commands(
                    {}, {}, output_file_path=tmp, instance=0
                )
        self.assertTrue(len(cmd) > 0)
        for entry in cmd:
            self.assertIn("host", entry)
            self.assertEqual(entry["host"], "")  # 无 deployment.instances → 本地

    def test_missing_output_path_returns_empty_list(self):
        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ):
            cmd = ctr.generate_ctr_serv_commands(
                {}, {}, output_file_path=None
            )
        self.assertEqual(cmd, [])

    def test_optional_service_excluded(self):
        """remoteps 可选服务未启用时不生成命令。"""
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 9013,
                "startup_command": "rps_cmd", "optional": True,
                "enable_key": "enable_remoteps"}]
        )
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
        self.assertEqual(len(commands), 3)

    def test_optional_service_included_when_enabled(self):
        """remoteps 可选服务启用时生成命令。"""
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 9013,
                "startup_command": "rps_cmd", "optional": True,
                "enable_key": "enable_remoteps"}]
        )
        task_config = {"hardware_type": "gpu", "port": 9010,
                       "enable_remoteps": True}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
        self.assertEqual(len(commands), 4)
        self.assertEqual(commands[3]["name"], "9n_remoteps")

    def test_sharded_service_generates_command_per_shard(self):
        """分片服务按 shard_count 生成多条启动命令。"""
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 9013,
                "startup_command": "rps --idx={shard_index}",
                "image_name": "rps-img", "gpus": "", "shm_size": "4g",
                "optional": False, "shard_count": 2}]
        )
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
        # predictor + proxy + featureserver + 2 shards = 5 commands
        self.assertEqual(len(commands), 5)
        shard_cmds = commands[3:]
        self.assertEqual(shard_cmds[0]["name"], "9n_remoteps-0")
        self.assertEqual(shard_cmds[0]["port"], 9013)
        self.assertEqual(shard_cmds[0]["startup_cmd"], "rps --idx=0")
        self.assertEqual(shard_cmds[1]["name"], "9n_remoteps-1")
        self.assertEqual(shard_cmds[1]["port"], 9014)
        self.assertEqual(shard_cmds[1]["startup_cmd"], "rps --idx=1")

    def test_proxy_template_params_substituted(self):
        """proxy 模板脚本的 PORT/PROXY_HOME 占位符被替换。"""
        task_config = {"hardware_type": "gpu", "port": 9010,
                       "proxy_home": "/custom/proxy/home"}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            # 读取生成的 proxy 脚本验证占位符替换
            proxy_script = os.path.join(tmp, "start_ctr_9n_proxy.sh")
            self.assertTrue(os.path.exists(proxy_script))
            with open(proxy_script) as f:
                content = f.read()
        self.assertIn("/custom/proxy/home", content)
        # ${PROXY_HOME} 是 shell 变量引用会被保留，只断言独立占位符已替换
        self.assertNotRegex(content, r'(?<!\$)\{PROXY_HOME\}')
        self.assertIn("--port=9110", content)
        self.assertNotIn("{PORT}", content)

    def test_proxy_shell_variable_preserved(self):
        """回归测试：${PROXY_HOME} 等 shell 变量引用不被占位符替换误伤。

        旧 bug：str.replace 全局替换 {PROXY_HOME} 时把
        PROXY_BIN="${PROXY_HOME}/bin/9n_proxy_server" 中的 {PROXY_HOME} 也替换了，
        $ 残留导致 PROXY_BIN="$/custom/proxy/home/bin/9n_proxy_server"，
        生产报错 ERROR: proxy binary not found。
        """
        task_config = {"hardware_type": "gpu", "port": 9010,
                       "proxy_home": "/custom/proxy/home"}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            proxy_script = os.path.join(tmp, "start_ctr_9n_proxy.sh")
            with open(proxy_script) as f:
                content = f.read()
        # 占位符替换：PROXY_HOME 赋值行被替换为实际路径
        self.assertIn('PROXY_HOME="/custom/proxy/home"', content)
        # shell 变量引用保留：${PROXY_HOME} 不被替换
        self.assertIn('PROXY_BIN="${PROXY_HOME}/bin/9n_proxy_server"', content)
        # bug 症状：$ 残留导致路径前缀 $/
        self.assertNotIn('$/custom', content)
        self.assertNotIn('$/workspace', content)

    def test_proxy_local_conf_files_generated(self):
        """enable_ucc=false 时 proxy 脚本生成本地 routing/timeout/ratelimit/shard conf。"""
        task_config = {"hardware_type": "gpu", "port": 9010,
                       "served_model_name": "ctr-model"}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            proxy_script = os.path.join(tmp, "start_ctr_9n_proxy.sh")
            with open(proxy_script) as f:
                content = f.read()
        # enable_ucc=false（本地 allinone 不依赖 DUCC）
        self.assertIn("--enable_ucc=false", content)
        # 本地 conf 文件生成
        self.assertIn("cat > ./conf/routing.json", content)
        self.assertIn("cat > ./conf/timeout.json", content)
        self.assertIn("cat > ./conf/ratelimit.json", content)
        self.assertIn("cat > ./conf/shard.json", content)
        # routing.json 含 MODEL_ID 路由到 predictor/featureserver JSF 别名
        self.assertIn("ctr-model", content)
        self.assertIn("pred-fundscale-unirank-ht-8layer-v6-2-test", content)
        # gflags 指向本地 conf 文件
        self.assertIn("--conf_path=./conf", content)
        self.assertIn("--routing_file=routing.json", content)
        self.assertIn("--conf_timeout_file=timeout.json", content)

    def test_proxy_featureserver_alias_in_gflags(self):
        """proxy gflags 含 --jsf_featureserver_alias，对齐 featureserver --platform。

        回归测试：缺失时 ChannelManager::AddChannel name is empty
        (jsf_service: com.jd.NineNService.Feature)，channel 创建失败。
        """
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            proxy_script = os.path.join(tmp, "start_ctr_9n_proxy.sh")
            with open(proxy_script) as f:
                content = f.read()
        self.assertIn(
            "--jsf_featureserver_alias=fs-fundscale-unirank-combo-ht-test",
            content,
        )
        self.assertIn(
            "--jsf_featureserver_service=com.jd.NineNService.Feature", content
        )

    def test_predictor_ratelimit_json_generated(self):
        """enable_ucc=false 时 predictor 脚本生成本地 ratelimit.json。"""
        task_config = {"hardware_type": "gpu", "port": 9010,
                       "served_model_name": "ctr-model"}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                ctr.generate_ctr_script(task_config, tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
        # enable_ucc=false + 本地限流配置
        self.assertIn("--enable_ucc=false", content)
        self.assertIn("--conf_ratelimit_file=ratelimit.json", content)
        # ratelimit.json heredoc 生成
        self.assertIn("cat > ./conf/ratelimit.json", content)
        self.assertIn("model_qps_list", content)

    def test_featureserver_enable_ucc_false(self):
        """featureserver 模板 enable_ucc=false（本地 allinone 部署）。"""
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            fs_script = os.path.join(tmp, "start_ctr_9n_featureserver.sh")
            with open(fs_script) as f:
                content = f.read()
        self.assertIn("--enable_ucc=false", content)
        # 保留热更新开关
        self.assertIn("--enable_fs_hot_update=true", content)

    def test_allinone_runtime_dir_isolation(self):
        """allinone 各服务使用专属 RUNTIME_DIR，conf/logs 互不覆盖。

        回归测试：4 个服务共享任务输出目录，旧模板都用相对路径 ./conf/
        且启动时 rm -rf ./conf，后启动服务会删掉先启动服务的配置。
        修复后各服务先 cd 到专属子目录再操作相对路径。
        """
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            scripts = {
                "predictor": os.path.join(tmp, "start_ctr_9n_predictor.sh"),
                "proxy": os.path.join(tmp, "start_ctr_9n_proxy.sh"),
                "featureserver": os.path.join(
                    tmp, "start_ctr_9n_featureserver.sh"
                ),
            }
            contents = {}
            for name, path in scripts.items():
                with open(path) as f:
                    contents[name] = f.read()
        # 各服务有专属 RUNTIME_DIR 并 cd 进入
        self.assertIn('RUNTIME_DIR="./9n_predictor"', contents["predictor"])
        self.assertIn('RUNTIME_DIR="./9n_proxy"', contents["proxy"])
        self.assertIn(
            'RUNTIME_DIR="./9n_featureserver"', contents["featureserver"]
        )
        for content in contents.values():
            self.assertIn('cd "${RUNTIME_DIR}"', content)
        # 不再 cd 到发布包目录（否则二进制读发布包 conf 而非生成的 conf）
        self.assertNotIn('cd "${PROXY_HOME}"', contents["proxy"])
        self.assertNotIn(
            'cd "${FEATURESERVER_HOME}"', contents["featureserver"]
        )

    def test_proxy_jsf_consumer_file_path_fixed(self):
        """proxy gflags 的 jsf_consumer_file 只写文件名。

        回归测试：proxy 二进制将 --conf_path 与 --jsf_consumer_file
        拼接解析（日志证据：./conf/ + ./conf/jsf-consumer.xml =
        ./conf/./conf/jsf-consumer.xml cannot open file），
        因此只写文件名，由 --conf_path=./conf 提供目录前缀。
        """
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            proxy_script = os.path.join(tmp, "start_ctr_9n_proxy.sh")
            with open(proxy_script) as f:
                content = f.read()
        self.assertIn(
            "--jsf_consumer_file=jsf-consumer.xml", content
        )
        self.assertIn("--conf_path=./conf", content)
        self.assertNotIn(
            "--jsf_consumer_file=./conf/jsf-consumer.xml", content
        )

    def test_predictor_jsf_consumer_file_path_fixed(self):
        """predictor gflags 的 jsf_consumer_file 需带 ./conf/ 前缀。

        回归测试：二进制按 jsf_consumer_file 值原样相对 CWD 打开，
        不与 conf_path 拼接（日志证据：报 jsf-consumer.xml: cannot open file）。
        脚本 cd 到 RUNTIME_DIR 后 conf/ 在其下，因此必须写
        ./conf/jsf-consumer.xml；只填文件名会找不到文件。
        """
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            predictor_script = os.path.join(tmp, "start_ctr_9n_predictor.sh")
            with open(predictor_script) as f:
                content = f.read()
        self.assertIn(
            "-jsf_consumer_file=./conf/jsf-consumer.xml", content
        )
        self.assertIn("--conf_path=./conf", content)
        self.assertNotIn(
            "-jsf_consumer_file=jsf-consumer.xml\n", content
        )

    def test_featureserver_libfg_absolute_path(self):
        """featureserver 的 libfg.so 使用绝对路径。

        cd 到 RUNTIME_DIR 后 ./lib/libfg.so 不再指向发布包，
        需用 {FEATURESERVER_HOME}/lib/libfg.so 绝对路径。
        """
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            fs_script = os.path.join(tmp, "start_ctr_9n_featureserver.sh")
            with open(fs_script) as f:
                content = f.read()
        # 占位符替换后为绝对路径（MOCK_DEFAULTS 的 fs_home=/workspace/9n_feature_server）
        self.assertIn(
            "--onefg_dynamic_lib_path=/workspace/9n_feature_server/lib/libfg.so",
            content,
        )
        self.assertNotIn("--onefg_dynamic_lib_path=./lib/libfg.so", content)

    def test_all_scripts_export_ld_library_path(self):
        """所有服务脚本导出 LD_LIBRARY_PATH 含发布包 lib/ 目录。

        cd 到 RUNTIME_DIR 后二进制依赖发布包 lib/ 中的共享库
        （如 onefs 依赖 libzip.so.2），不导出则报
        cannot open shared object file: No such file or directory。
        """
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            scripts = {
                "predictor": os.path.join(
                    tmp, "start_ctr_9n_predictor.sh"),
                "proxy": os.path.join(tmp, "start_ctr_9n_proxy.sh"),
                "featureserver": os.path.join(
                    tmp, "start_ctr_9n_featureserver.sh"),
            }
            contents = {}
            for name, path in scripts.items():
                with open(path) as f:
                    contents[name] = f.read()
        # predictor: {BIN_PATH} 占位符替换为 home（bins_path 为空）
        self.assertIn(
            'export LD_LIBRARY_PATH="/workspace/9n-predictor/lib:',
            contents["predictor"],
        )
        # proxy/featureserver: 使用 shell 变量引用，占位符在 HOME 赋值处替换
        self.assertIn(
            'export LD_LIBRARY_PATH="${PROXY_HOME}/lib:',
            contents["proxy"],
        )
        self.assertIn(
            'export LD_LIBRARY_PATH="${FEATURESERVER_HOME}/lib:',
            contents["featureserver"],
        )

    def test_remoteps_runtime_dir_with_shard_index(self):
        """remoteps RUNTIME_DIR 带 SHARD_INDEX，多分片 gflags 互不覆盖。

        各分片 ps_id 不同，RUNTIME_DIR 必须含分片索引；
        同时不再 cd REMOTEPS_HOME。
        """
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 9013,
                "script_template": "ctr_remoteps_template.sh",
                "image_name": "", "gpus": "", "shm_size": "4g",
                "optional": False, "shard_count": 2}]
        )
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            # shard_count=2 生成两个脚本，RUNTIME_DIR 各含分片索引
            script0 = os.path.join(tmp, "start_ctr_9n_remoteps-0.sh")
            script1 = os.path.join(tmp, "start_ctr_9n_remoteps-1.sh")
            with open(script0) as f:
                content0 = f.read()
            with open(script1) as f:
                content1 = f.read()
        self.assertIn('RUNTIME_DIR="./9n_remoteps-0"', content0)
        self.assertIn('RUNTIME_DIR="./9n_remoteps-1"', content1)
        self.assertIn('cd "${RUNTIME_DIR}"', content0)
        # 不再 cd 到发布包目录
        self.assertNotIn('cd "${REMOTEPS_HOME}"', content0)

    def test_proxy_extensiable_param_isolated_from_predictor(self):
        """proxy 使用 9n_proxy_extensiable_param，不受 9n_predictor_extensiable_param 影响。"""
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            # predictor 专用参数
            "9n_predictor_extensiable_param": {
                "platform": "pred-test-alias",
                "jsf_alias": "pred-test-alias",
            },
            # proxy 专用参数
            "9n_proxy_extensiable_param": {
                "jsf_alias": "proxy-test-alias",
                "total_timeout_ms": 200,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            proxy_script = os.path.join(tmp, "start_ctr_9n_proxy.sh")
            with open(proxy_script) as f:
                proxy_content = f.read()
            pred_script = os.path.join(tmp, "start_ctr_9n_predictor.sh")
            with open(pred_script) as f:
                pred_content = f.read()
        # proxy 脚本含 proxy 专用参数，不含 predictor 专用参数
        self.assertIn("proxy-test-alias", proxy_content)
        self.assertIn("total_timeout_ms=200", proxy_content)
        self.assertNotIn("pred-test-alias", proxy_content)
        self.assertNotIn("platform=pred", proxy_content)
        # predictor 脚本含 predictor 专用参数
        self.assertIn("pred-test-alias", pred_content)

    def test_featureserver_template_params_substituted(self):
        """featureserver 模板脚本的 PORT/FEATURESERVER_HOME 占位符被替换。"""
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "featureserver_home": "/custom/fs/home",
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            fs_script = os.path.join(tmp, "start_ctr_9n_featureserver.sh")
            self.assertTrue(os.path.exists(fs_script))
            with open(fs_script) as f:
                content = f.read()
        self.assertIn("/custom/fs/home", content)
        # ${FEATURESERVER_HOME} 是 shell 变量引用会被保留，只断言独立占位符已替换
        self.assertNotRegex(content, r'(?<!\$)\{FEATURESERVER_HOME\}')
        self.assertIn("--port=22690", content)
        self.assertNotIn("{PORT}", content)

    def test_featureserver_extensiable_param_isolated(self):
        """featureserver 使用 9n_featureserver_extensiable_param，与其他服务隔离。"""
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "9n_predictor_extensiable_param": {
                "platform": "pred-test-alias",
            },
            "9n_proxy_extensiable_param": {
                "jsf_alias": "proxy-test-alias",
            },
            "9n_featureserver_extensiable_param": {
                "platform": "fs-test-alias",
                "limit_qps": 1000,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            fs_script = os.path.join(tmp, "start_ctr_9n_featureserver.sh")
            with open(fs_script) as f:
                fs_content = f.read()
            pred_script = os.path.join(tmp, "start_ctr_9n_predictor.sh")
            with open(pred_script) as f:
                pred_content = f.read()
        # featureserver 脚本含自己的参数，不含其他服务的
        self.assertIn("fs-test-alias", fs_content)
        self.assertIn("limit_qps=1000", fs_content)
        self.assertNotIn("pred-test-alias", fs_content)
        self.assertNotIn("proxy-test-alias", fs_content)
        # predictor 脚本含 predictor 专用参数
        self.assertIn("pred-test-alias", pred_content)

    def test_remoteps_extensiable_param_grouped_gflags(self):
        """9n_remoteps_extensiable_param 分组形式：gflags 组写入 gflags 文件。

        与 9n_predictor_extensiable_param 走同一套 _split_extensiable_param，
        支持 gflags/dict_conf 分组。remoteps 模板无 dict.conf，
        dict_conf 组不生效（不渲染任何内容）；gflags 组参数 sed 原地
        更新到 9n_remoteps.gflags。同时验证与 9n_predictor_extensiable_param
        隔离（predictor 的参数不泄漏到 remoteps 脚本）。
        """
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["remoteps_home"] = "/workspace/9n_remoteps"
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 8010,
                "script_template": "ctr_remoteps_template.sh",
                "image_name": "rps-img", "gpus": "", "shm_size": "4g",
                "optional": False, "shard_count": 1}]
        )
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "served_model_name": "test-model-001",
            "model_path": "/data/test-model-001",
            # predictor 专用参数（分组形式，含 dict_conf）
            "9n_predictor_extensiable_param": {
                "gflags": {"platform": "pred-test-alias"},
                "dict_conf": {"ps_jsf_prefix": "pred-test-prefix"},
            },
            # remoteps 专用参数（分组形式，与 serving 风格统一）
            "9n_remoteps_extensiable_param": {
                "gflags": {"business_domain": "simple"},
                # dict_conf 组：ps_jsf_prefix 由 Python 解析注入 platform 别名
                # （remoteps 模板无 dict.conf 占位符，不写入脚本文件）
                "dict_conf": {"ps_jsf_prefix": "rps-test-prefix"},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            rps_script = os.path.join(tmp, "start_ctr_9n_remoteps.sh")
            with open(rps_script) as f:
                rps_content = f.read()
            pred_script = os.path.join(tmp, "start_ctr_9n_predictor.sh")
            with open(pred_script) as f:
                pred_content = f.read()
        # gflags 组参数写入 remoteps gflags（sed 原地更新命令含目标值；
        # heredoc 中模板占位值仍在，sed 在运行时覆盖）
        self.assertIn("--business_domain=simple", rps_content)
        # dict_conf 组的 ps_jsf_prefix 注入 platform 别名
        # （remoteps 侧优先：rps-test-prefix，二进制追加 -{ps_id}-{ps_count}）
        self.assertIn("-platform=rps-test-prefix", rps_content)
        self.assertNotIn("-platform=rps-test-prefix-shard", rps_content)
        # 与 9n_predictor_extensiable_param 隔离：predictor 的 gflags 参数不泄漏
        self.assertNotIn("pred-test-alias", rps_content)
        # predictor 脚本含自己的参数
        self.assertIn("--platform=pred-test-alias", pred_content)
        # predictor dict.conf 反向读取 remoteps 侧 ps_jsf_prefix
        # （remoteps 侧优先，覆盖 predictor 侧 pred-test-prefix）
        self.assertIn('"ps_jsf_prefix": "rps-test-prefix"', pred_content)
        self.assertNotIn('"ps_jsf_prefix": "pred-test-prefix"', pred_content)

    def test_remoteps_template_shard_params_substituted(self):
        """remoteps 模板分片展开后 ps_id/ps_count 按分片替换。"""
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["remoteps_home"] = "/workspace/9n_remoteps"
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 8010,
                "script_template": "ctr_remoteps_template.sh",
                "image_name": "rps-img", "gpus": "", "shm_size": "4g",
                "optional": False, "shard_count": 3}]
        )
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            # 3 base services + 3 shards = 6 commands
            self.assertEqual(len(commands), 6)
            shard_cmds = commands[3:]
            for idx, cmd in enumerate(shard_cmds):
                self.assertEqual(cmd["name"], f"9n_remoteps-{idx}")
                self.assertEqual(cmd["port"], 8010 + idx)
                script_name = f"start_ctr_9n_remoteps-{idx}.sh"
                self.assertIn(f"bash {script_name}", cmd["startup_cmd"])
                # 验证每个分片脚本的 ps_id/ps_count
                script_path = os.path.join(tmp, script_name)
                self.assertTrue(os.path.exists(script_path))
                with open(script_path) as f:
                    content = f.read()
                self.assertIn(f"-ps_id={idx}", content)
                self.assertIn("-ps_count=3", content)
                self.assertNotIn("{SHARD_INDEX}", content)
                self.assertNotIn("{SHARD_COUNT}", content)
                self.assertNotIn("{PORT}", content)
                self.assertIn(f"-port={8010 + idx}", content)
                self.assertIn("/workspace/9n_remoteps", content)
                # 3.2 节 bin 复制（jimdb SDK socket 前置条件）：
                # 显式短路径 /tmp/jimdb 规避 sun_path 108 字节限制，
                # REMOTEPS_HOME 为脚本顶部赋值的 shell 变量（字面保留）
                self.assertIn("-jimdb_unix_socket_root_path=/tmp/jimdb", content)
                self.assertIn("mkdir -p /tmp/jimdb", content)
                self.assertIn('cp -a "${REMOTEPS_HOME}/bin" /tmp/jimdb/bin', content)

    def test_remoteps_template_version_manager_conf_array(self):
        """remoteps 模板生成 version_manager.conf 数组格式（防零模型无限重试）。

        根因：旧模板 echo '{}' 写入空对象，ps_multi_model=true 下
        rapidjson document.Size()=0，零模型注册导致 Init() 无限重试。
        修复：改为数组格式，含 id/updateInterval/path/cfsPath/dataClassName
        （camelCase，protobuf JSON 映射），对齐源码 conf/version_manager.conf 示例。
        """
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["remoteps_home"] = "/workspace/9n_remoteps"
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 8010,
                "script_template": "ctr_remoteps_template.sh",
                "image_name": "rps-img", "gpus": "", "shm_size": "4g",
                "optional": False, "shard_count": 1}]
        )
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "served_model_name": "test-model-001",
            "model_path": "/data/test-model-001",
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            script_path = os.path.join(tmp, "start_ctr_9n_remoteps.sh")
            self.assertTrue(os.path.exists(script_path))
            with open(script_path) as f:
                content = f.read()
            # 不再写入空对象 {}（根因：Size()=0 零模型注册 → 无限重试）
            self.assertNotIn("echo '{}'", content)
            # 数组格式 + camelCase 字段（protobuf JSON 映射）
            self.assertIn('"id": "test-model-001"', content)
            self.assertIn('"updateInterval": -1', content)
            self.assertIn('"cfsPath"', content)
            self.assertIn('"dataClassName": "SparseTable"', content)
            # path/cfsPath 直接写入 model_path 原值，无探测逻辑
            self.assertIn('"path": "/data/test-model-001"', content)
            self.assertIn('"cfsPath": "/data/test-model-001"', content)
            self.assertNotIn("VERSION_DIR", content)
            self.assertNotIn("MODEL_DATA_PATH", content)
            # 模板占位符已全部替换
            self.assertNotIn("{MODEL_ID}", content)
            self.assertNotIn("{MODEL_PATH}", content)

    def test_remoteps_template_ps_jsf_prefix_substituted(self):
        """remoteps 模板 platform 别名从 ps_jsf_prefix 解析注入（强制 test 标识）。

        predictor+remoteps 协同模式：remoteps 向 JSF 注册中心注册
        {ps_jsf_prefix}-{i}-{n} 别名（-platform 设前缀，二进制追加 -{ps_id}-{ps_count}），
        predictor 按同格式发现。
        PS_JSF_PREFIX 从 9n_remoteps_extensiable_param 解析（remoteps 定义自己的别名）。
        生产前缀（不含 test 标识）自动追加 -test（_ensure_test_suffix），
        防止 remoteps 注册别名与生产 PS 冲突（生产流量打到测试机器）。
        """
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["remoteps_home"] = "/workspace/9n_remoteps"
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 8010,
                "script_template": "ctr_remoteps_template.sh",
                "image_name": "rps-img", "gpus": "", "shm_size": "4g",
                "optional": False, "shard_count": 2}]
        )
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "9n_remoteps_extensiable_param": {
                "dict_conf": {
                    "ps_jsf_prefix": "pred-gp-g36281m115486-ht",
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            for idx in range(2):
                script_path = os.path.join(
                    tmp, f"start_ctr_9n_remoteps-{idx}.sh"
                )
                self.assertTrue(os.path.exists(script_path))
                with open(script_path) as f:
                    content = f.read()
                # platform 别名 = {ps_jsf_prefix}（二进制自动追加 -{ps_id}-{ps_count}）
                # 生产前缀自动追加 -test（防 JSF 注册中心别名冲突）
                self.assertIn(
                    "-platform=pred-gp-g36281m115486-ht-test",
                    content,
                )
                self.assertNotIn(
                    "-platform=pred-gp-g36281m115486-ht-test-shard",
                    content,
                )
                self.assertNotIn("{PS_JSF_PREFIX}", content)

    def test_remoteps_template_ps_jsf_prefix_default_fallback(self):
        """未配置 ps_jsf_prefix 时 remoteps platform 用防呆默认值。

        默认前缀 xtask-ctr-test 不与生产别名冲突；
        remoteps 侧优先，predictor 侧扁平键作为回退源（向后兼容）。
        """
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["remoteps_home"] = "/workspace/9n_remoteps"
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 8010,
                "script_template": "ctr_remoteps_template.sh",
                "image_name": "rps-img", "gpus": "", "shm_size": "4g",
                "optional": False, "shard_count": 1}]
        )
        # 场景 1：无任何 extensiable_param → 防呆默认值
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            script_path = os.path.join(tmp, "start_ctr_9n_remoteps.sh")
            with open(script_path) as f:
                content = f.read()
            self.assertIn(
                "-platform=xtask-ctr-test", content
            )
            self.assertNotIn("-platform=xtask-ctr-test-shard", content)
            self.assertNotIn("{PS_JSF_PREFIX}", content)

        # 场景 2：remoteps 侧扁平键 ps_jsf_prefix → 解析（新位置），
        # 不含 test 标识自动追加 -test（防生产别名冲突）
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "9n_remoteps_extensiable_param": {
                "ps_jsf_prefix": "rps-flat-prefix-ht",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            script_path = os.path.join(tmp, "start_ctr_9n_remoteps.sh")
            with open(script_path) as f:
                content = f.read()
            self.assertIn(
                "-platform=rps-flat-prefix-ht-test", content
            )
            self.assertNotIn(
                "-platform=rps-flat-prefix-ht-test-shard", content
            )

        # 场景 3：predictor 侧扁平键 ps_jsf_prefix → 回退解析（向后兼容），
        # remoteps 部署时同样强制 test 标识
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "9n_predictor_extensiable_param": {
                "ps_jsf_prefix": "flat-prefix-ht",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            script_path = os.path.join(tmp, "start_ctr_9n_remoteps.sh")
            with open(script_path) as f:
                content = f.read()
            self.assertIn(
                "-platform=flat-prefix-ht-test", content
            )
            self.assertNotIn(
                "-platform=flat-prefix-ht-test-shard", content
            )

    def test_predictor_dict_conf_ps_jsf_prefix_reverse_read(self):
        """predictor dict.conf 从 9n_remoteps_extensiable_param 反向读取 ps_jsf_prefix。

        ps_jsf_prefix 由 remoteps 定义（9n_remoteps_extensiable_param.dict_conf），
        predictor dict.conf 反向读取同值（predictor 按 {ps_jsf_prefix}-{i}-{n}
        发现 remoteps），确保两服务别名始终同源。生产前缀自动追加 -test
        （remoteps 注册别名与 predictor 发现别名同源同规范化）。
        """
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["remoteps_home"] = "/workspace/9n_remoteps"
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 8010,
                "script_template": "ctr_remoteps_template.sh",
                "image_name": "rps-img", "gpus": "", "shm_size": "4g",
                "optional": False, "shard_count": 2}]
        )
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "9n_remoteps_extensiable_param": {
                "dict_conf": {
                    "ps_jsf_prefix": "pred-gp-g36281m115486-ht",
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            pred_script = os.path.join(tmp, "start_ctr_9n_predictor.sh")
            with open(pred_script) as f:
                pred_content = f.read()
            # predictor dict.conf 反向读取 remoteps 侧 ps_jsf_prefix
            # （生产前缀自动追加 -test，与 remoteps 注册别名同源同规范化）
            self.assertIn(
                '"ps_jsf_prefix": "pred-gp-g36281m115486-ht-test"',
                pred_content,
            )
            # 不写入 gflags 透传（dict.conf 字段非 gflags 参数）
            self.assertNotIn("--ps_jsf_prefix=", pred_content)
            # remoteps platform 别名同源（同 -test 后缀）
            for idx in range(2):
                rps_script = os.path.join(
                    tmp, f"start_ctr_9n_remoteps-{idx}.sh"
                )
                with open(rps_script) as f:
                    rps_content = f.read()
                self.assertIn(
                    "-platform=pred-gp-g36281m115486-ht-test",
                    rps_content,
                )
                self.assertNotIn(
                    "-platform=pred-gp-g36281m115486-ht-test-shard",
                    rps_content,
                )

    def test_ps_jsf_prefix_test_suffix_enforced(self):
        """ps_jsf_prefix 强制 test 标识（防生产 JSF 别名冲突）。

        remoteps 部署时（向 JSF 注册中心注册别名）：解析值不含 test 标识
        自动追加 -test（_ensure_test_suffix），避免抢占生产 PS 别名
        （生产流量打到测试机器）；已含 -test/_test 片段原样保留。
        localps 模式（连生产 PS，仅消费不注册）不强制，保留生产别名。
        """
        # _ensure_test_suffix 单元行为
        self.assertEqual(
            ctr._ensure_test_suffix("pred-gp-g36281m115486-ht"),
            "pred-gp-g36281m115486-ht-test",
        )
        # 已含 -test 片段原样返回（幂等）
        self.assertEqual(
            ctr._ensure_test_suffix("xtask-ctr-test"), "xtask-ctr-test"
        )
        self.assertEqual(
            ctr._ensure_test_suffix("rps-test-prefix"), "rps-test-prefix"
        )
        # _test 变体同样识别
        self.assertEqual(
            ctr._ensure_test_suffix("foo_test_bar"), "foo_test_bar"
        )
        # 空串原样返回
        self.assertEqual(ctr._ensure_test_suffix(""), "")

        # localps 模式（MOCK_DEFAULTS 无 remoteps）：生产前缀原样保留
        # （连生产 PS，仅消费不注册，不强制 test 标识）
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "9n_predictor_extensiable_param": {
                "dict_conf": {"ps_jsf_prefix": "pred-gp-g36281m115486-ht"},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            pred_script = os.path.join(tmp, "start_ctr_9n_predictor.sh")
            with open(pred_script) as f:
                pred_content = f.read()
        # 原值保留（无 -test 后缀）
        self.assertIn(
            '"ps_jsf_prefix": "pred-gp-g36281m115486-ht"', pred_content
        )
        self.assertNotRegex(
            pred_content,
            r'"ps_jsf_prefix":\s*"pred-gp-g36281m115486-ht-test"',
        )

        # remoteps 部署 + predictor 侧生产前缀（回退源）：remoteps platform
        # 与 predictor dict.conf 均追加 -test（两服务别名同源同规范化）
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["remoteps_home"] = "/workspace/9n_remoteps"
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 8010,
                "script_template": "ctr_remoteps_template.sh",
                "image_name": "rps-img", "gpus": "", "shm_size": "4g",
                "optional": False, "shard_count": 1}]
        )
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            pred_script = os.path.join(tmp, "start_ctr_9n_predictor.sh")
            with open(pred_script) as f:
                pred_content = f.read()
            rps_script = os.path.join(tmp, "start_ctr_9n_remoteps.sh")
            with open(rps_script) as f:
                rps_content = f.read()
        # predictor dict.conf 反向读取 + 强制 test（覆盖 predictor 侧原值）
        self.assertIn(
            '"ps_jsf_prefix": "pred-gp-g36281m115486-ht-test"', pred_content
        )
        # 原值（不带 -test 后缀的完整字段）不再出现
        self.assertNotRegex(
            pred_content,
            r'(?m)"ps_jsf_prefix":\s*"pred-gp-g36281m115486-ht"\s*$',
        )
        # remoteps platform 别名同源同规范化
        self.assertIn(
            "-platform=pred-gp-g36281m115486-ht-test", rps_content
        )
        self.assertNotIn(
            "-platform=pred-gp-g36281m115486-ht-test-shard", rps_content
        )

    def test_featureserver_template_fs_config_model_configs(self):
        """featureserver 模板生成 fs_config.json modelConfigs 数组。

        根因：旧模板 echo '{}' 写入空对象，onefs_resource.cc:84
        rapidjson 解析报 key not found: model_configs → Init dynamic
        config fail → 进程退出。
        修复：改为 modelConfigs 数组，含 extractorConfig/fgConfig/modelName
        （camelCase，对齐生产 fs_config.json 结构）。
        """
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["featureserver_home"] = "/workspace/9n_feature_server"
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "served_model_name": "fs-model-001",
            "model_path": "/data/fs-model-001",
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            script_path = os.path.join(tmp, "start_ctr_9n_featureserver.sh")
            self.assertTrue(os.path.exists(script_path))
            with open(script_path) as f:
                content = f.read()
            # 不再写入空对象 {}（根因：key not found: model_configs）
            self.assertNotIn("echo '{}'", content)
            # modelConfigs 数组 + camelCase 字段（对齐生产结构）
            self.assertIn("fs_config.json", content)
            self.assertIn("modelConfigs", content)
            self.assertIn("extractorConfig", content)
            self.assertIn("fgConfig", content)
            self.assertIn('"modelName": "fs-model-001"', content)
            self.assertIn("featureDefLocalPath", content)
            self.assertIn("dagsLocalPath", content)
            # 模板占位符已全部替换（{FEATURESERVER_HOME} 不检查：
            # shell 变量 ${FEATURESERVER_HOME} 含该子串，属正常引用）
            self.assertNotIn("{MODEL_ID}", content)
            self.assertNotIn("{MODEL_PATH}", content)

    def test_no_production_pollution_in_scripts(self):
        """生成的服务脚本不得包含生产环境关键配置（防回退）。"""
        defaults = copy.deepcopy(self.MOCK_DEFAULTS)
        defaults["remoteps_home"] = "/workspace/9n_remoteps"
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 8010,
                "script_template": "ctr_remoteps_template.sh",
                "image_name": "rps-img", "gpus": "", "shm_size": "4g",
                "optional": False, "shard_count": 1}]
        )
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
            scripts = [
                "start_ctr_9n_predictor.sh",
                "start_ctr_9n_proxy.sh",
                "start_ctr_9n_featureserver.sh",
                "start_ctr_9n_remoteps.sh",
            ]
            for script_name in scripts:
                script_path = os.path.join(tmp, script_name)
                self.assertTrue(os.path.exists(script_path), script_name)
                with open(script_path) as f:
                    content = f.read()
                # CRITICAL-2: JSF 注册中心配置按服务区分
                # predictor/remoteps：需注册 JSF 注册中心（remoteps 作为 PS
                #   provider 注册，predictor 作为 consumer 发现 remoteps），
                #   别名带 -test/shard 后缀不与生产冲突
                # proxy/featureserver：allinone 本地部署不注册
                if "predictor" in script_name or "remoteps" in script_name:
                    self.assertIn("i.jsf.jd.com", content, script_name)
                else:
                    self.assertNotIn("i.jsf.jd.com", content, script_name)
                # CRITICAL-3: 不使用生产 JSF appid
                for prod_appid in ("1724386", "1725449", "1724387",
                                   "1725015"):
                    self.assertNotIn(
                        f"jsf_appid={prod_appid}", content, script_name
                    )
                # CRITICAL-4: 不使用生产 business_domain（数据隔离红线）
                # JimDB 默认预发 space（28531），与生产 space（15181）物理隔离；
                # 断言精确匹配配置值，注释中的 @pro@ 说明不算违规
                self.assertNotIn(
                    "business_domain=pred-fundscale-unified@pro@",
                    content,
                    script_name,
                )
            # user/item service 别名复用生产（只读，风险可控），
            # 不在防回退断言范围内

    def test_service_without_any_start_method_raises(self):
        """服务既无 script_template 也无 startup_command 时报错。"""
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["allinone_services"] = [
            {"name": "bad_svc", "port": 9999,
             "image_name": "img", "optional": False},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    {}, {}, output_file_path=tmp
                )
        self.assertEqual(commands, [])

    def test_download_cmd_present_when_download_url_set(self):
        """服务定义含 download_url 时返回项包含 download_cmd。"""
        defaults = copy.deepcopy(self.MOCK_DEFAULTS)
        defaults["allinone_services"][0]["download_url"] = (
            "http://oss.example.com/9n_predictor.tgz"
        )
        defaults["allinone_services"][1]["download_url"] = (
            "http://oss.example.com/9n_proxy.tgz"
        )
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
        # predictor 和 proxy 有 download_cmd
        self.assertIn("wget", commands[0]["download_cmd"])
        self.assertIn("9n_predictor.tgz", commands[0]["download_cmd"])
        self.assertIn("wget", commands[1]["download_cmd"])
        # featureserver 无 download_url → download_cmd 为空
        self.assertEqual(commands[2]["download_cmd"], "")

    def test_task_config_download_url_override(self):
        """task YAML 的 {base_name}_download_url 覆盖服务定义中的 download_url。"""
        defaults = copy.deepcopy(self.MOCK_DEFAULTS)
        defaults["allinone_services"][0]["download_url"] = ""
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "9n_predictor_download_url": "http://override.example.com/pred.tgz",
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value=defaults,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
        self.assertIn("http://override.example.com/pred.tgz",
                      commands[0]["download_cmd"])


class BuildServiceScriptParamsTests(unittest.TestCase):
    """_build_service_script_params 单元测试。"""

    def test_proxy_params_include_port_and_home(self):
        svc = {"name": "9n_proxy", "port": 9110, "base_name": "9n_proxy",
               "shard_index": 0, "shard_count": 1}
        params = ctr._build_service_script_params(
            {}, svc, defaults={"proxy_home": "/workspace/9n_proxy"}
        )
        self.assertEqual(params["PORT"], 9110)
        self.assertEqual(params["PROXY_HOME"], "/workspace/9n_proxy")
        self.assertEqual(params["SHARD_INDEX"], 0)
        self.assertEqual(params["SHARD_COUNT"], 1)

    def test_proxy_home_from_task_config_overrides_default(self):
        svc = {"name": "9n_proxy", "port": 9110, "base_name": "9n_proxy"}
        params = ctr._build_service_script_params(
            {"proxy_home": "/custom/home"}, svc,
            defaults={"proxy_home": "/workspace/9n_proxy"},
        )
        self.assertEqual(params["PROXY_HOME"], "/custom/home")

    def test_featureserver_params_include_port_and_home(self):
        svc = {"name": "9n_featureserver", "port": 22690,
               "base_name": "9n_featureserver",
               "shard_index": 0, "shard_count": 1}
        params = ctr._build_service_script_params(
            {}, svc,
            defaults={"featureserver_home": "/workspace/9n_feature_server"},
        )
        self.assertEqual(params["PORT"], 22690)
        self.assertEqual(
            params["FEATURESERVER_HOME"], "/workspace/9n_feature_server"
        )
        self.assertEqual(params["SHARD_INDEX"], 0)
        self.assertEqual(params["SHARD_COUNT"], 1)

    def test_featureserver_home_from_task_config_overrides_default(self):
        svc = {"name": "9n_featureserver", "port": 22690,
               "base_name": "9n_featureserver"}
        params = ctr._build_service_script_params(
            {"featureserver_home": "/custom/fs"}, svc,
            defaults={"featureserver_home": "/workspace/9n_feature_server"},
        )
        self.assertEqual(params["FEATURESERVER_HOME"], "/custom/fs")

    def test_remoteps_params_include_port_home_and_shard(self):
        svc = {"name": "9n_remoteps-1", "port": 8011,
               "base_name": "9n_remoteps",
               "shard_index": 1, "shard_count": 4}
        params = ctr._build_service_script_params(
            {}, svc,
            defaults={"remoteps_home": "/workspace/9n_remoteps"},
        )
        self.assertEqual(params["PORT"], 8011)
        self.assertEqual(
            params["REMOTEPS_HOME"], "/workspace/9n_remoteps"
        )
        self.assertEqual(params["SHARD_INDEX"], 1)
        self.assertEqual(params["SHARD_COUNT"], 4)

    def test_remoteps_params_include_model_id_and_path(self):
        """remoteps 参数包含 MODEL_ID/MODEL_PATH（version_manager.conf 需要）。"""
        svc = {"name": "9n_remoteps", "port": 8010,
               "base_name": "9n_remoteps"}
        params = ctr._build_service_script_params(
            {"served_model_name": "model-a", "model_path": "/data/models"},
            svc,
            defaults={"remoteps_home": "/workspace/9n_remoteps"},
        )
        self.assertEqual(params["MODEL_ID"], "model-a")
        self.assertEqual(params["MODEL_PATH"], "/data/models")

    def test_remoteps_model_id_falls_back_to_model_id_key(self):
        """served_model_name 缺失时 MODEL_ID 回退到 model_id 字段。"""
        svc = {"name": "9n_remoteps", "port": 8010,
               "base_name": "9n_remoteps"}
        params = ctr._build_service_script_params(
            {"model_id": "fallback-id", "model_path": "/data"},
            svc, defaults={},
        )
        self.assertEqual(params["MODEL_ID"], "fallback-id")

    def test_featureserver_params_include_model_id_and_path(self):
        """featureserver 参数包含 MODEL_ID/MODEL_PATH（fs_config.json 需要）。"""
        svc = {"name": "9n_featureserver", "port": 9012,
               "base_name": "9n_featureserver"}
        params = ctr._build_service_script_params(
            {"served_model_name": "model-a", "model_path": "/data/models"},
            svc,
            defaults={"featureserver_home": "/workspace/9n_feature_server"},
        )
        self.assertEqual(params["MODEL_ID"], "model-a")
        self.assertEqual(params["MODEL_PATH"], "/data/models")

    def test_featureserver_model_id_falls_back_to_model_id_key(self):
        """served_model_name 缺失时 MODEL_ID 回退到 model_id 字段。"""
        svc = {"name": "9n_featureserver", "port": 9012,
               "base_name": "9n_featureserver"}
        params = ctr._build_service_script_params(
            {"model_id": "fallback-id", "model_path": "/data"},
            svc, defaults={},
        )
        self.assertEqual(params["MODEL_ID"], "fallback-id")

    def test_remoteps_home_from_task_config_overrides_default(self):
        svc = {"name": "9n_remoteps", "port": 8010,
               "base_name": "9n_remoteps"}
        params = ctr._build_service_script_params(
            {"remoteps_home": "/custom/rps"}, svc,
            defaults={"remoteps_home": "/workspace/9n_remoteps"},
        )
        self.assertEqual(params["REMOTEPS_HOME"], "/custom/rps")

    def test_proxy_home_from_svc_dict(self):
        """allinone_services 条目的 home 字段直接生效（新配置方式）。"""
        svc = {"name": "9n_proxy", "port": 9110, "base_name": "9n_proxy",
               "home": "/opt/9n_proxy"}
        params = ctr._build_service_script_params({}, svc, defaults={})
        self.assertEqual(params["PROXY_HOME"], "/opt/9n_proxy")

    def test_proxy_home_task_config_overrides_svc_home(self):
        """task YAML 顶层 proxy_home 优先于服务条目 home 字段。"""
        svc = {"name": "9n_proxy", "port": 9110, "base_name": "9n_proxy",
               "home": "/defaults/9n_proxy"}
        params = ctr._build_service_script_params(
            {"proxy_home": "/custom/override"}, svc, defaults={},
        )
        self.assertEqual(params["PROXY_HOME"], "/custom/override")

    def test_featureserver_home_from_svc_dict(self):
        """featureserver 条目 home 字段直接生效。"""
        svc = {"name": "9n_featureserver", "port": 22690,
               "base_name": "9n_featureserver",
               "home": "/opt/9n_feature_server"}
        params = ctr._build_service_script_params({}, svc, defaults={})
        self.assertEqual(
            params["FEATURESERVER_HOME"], "/opt/9n_feature_server"
        )

    def test_remoteps_home_from_svc_dict(self):
        """remoteps 条目 home 字段直接生效（分片条目共享同一 home）。"""
        svc = {"name": "9n_remoteps-1", "port": 8011,
               "base_name": "9n_remoteps",
               "home": "/opt/9n_remoteps",
               "shard_index": 1, "shard_count": 4}
        params = ctr._build_service_script_params({}, svc, defaults={})
        self.assertEqual(params["REMOTEPS_HOME"], "/opt/9n_remoteps")

    def test_unknown_service_only_has_port_and_shard(self):
        svc = {"name": "custom_svc", "port": 9999,
               "base_name": "custom_svc",
               "shard_index": 0, "shard_count": 1}
        params = ctr._build_service_script_params(
            {}, svc, defaults={}
        )
        self.assertEqual(params["PORT"], 9999)
        self.assertEqual(params["SHARD_INDEX"], 0)
        self.assertEqual(params["SHARD_COUNT"], 1)
        self.assertNotIn("PROXY_HOME", params)
        self.assertNotIn("FEATURESERVER_HOME", params)
        self.assertNotIn("REMOTEPS_HOME", params)

    def test_shard_params_default_when_missing(self):
        """svc 无 shard 字段时默认 shard_index=0, shard_count=1。"""
        svc = {"name": "9n_proxy", "port": 9110, "base_name": "9n_proxy"}
        params = ctr._build_service_script_params({}, svc, defaults={})
        self.assertEqual(params["SHARD_INDEX"], 0)
        self.assertEqual(params["SHARD_COUNT"], 1)


class CheckCtrServReadyTests(unittest.TestCase):
    def test_returns_true_on_200(self):
        resp = mock.Mock()
        resp.status_code = 200
        with mock.patch.object(ctr.requests, "get", return_value=resp):
            self.assertTrue(ctr.check_ctr_serv_ready("127.0.0.1", 9010))

    def test_returns_false_on_non_200(self):
        resp = mock.Mock()
        resp.status_code = 503
        with mock.patch.object(ctr.requests, "get", return_value=resp):
            self.assertFalse(ctr.check_ctr_serv_ready("127.0.0.1", 9010))

    def test_returns_false_on_exception(self):
        with mock.patch.object(
            ctr.requests, "get", side_effect=ctr.requests.ConnectionError()
        ):
            self.assertFalse(ctr.check_ctr_serv_ready("127.0.0.1", 9010))

    def test_url_uses_endpoint(self):
        resp = mock.Mock()
        resp.status_code = 200
        with mock.patch.object(ctr.requests, "get", return_value=resp) as m:
            ctr.check_ctr_serv_ready("10.0.0.1", 9010, "custom_endpoint")
        m.assert_called_once_with(
            "http://10.0.0.1:9010/custom_endpoint", timeout=5
        )


class WaitCtrServStartTests(unittest.TestCase):
    """wait_ctr_serv_start 单元测试（allinone 多服务就绪检测）。"""

    MOCK_SERVICES = [
        {"name": "9n_predictor", "port": 9010,
         "ready_endpoint": "brpc_metrics"},
        {"name": "9n_proxy", "port": 9011,
         "ready_endpoint": "brpc_metrics"},
    ]

    def _task_config(self, **overrides):
        config = {
            "host_addr": "127.0.0.1",
            "port": 9010,
            "serving_ready_timeout": 30,
            "ready_check_interval": 5,
        }
        config.update(overrides)
        return config

    def test_all_services_ready_immediately(self):
        """所有服务立即就绪，不重复初始等待（scheduler 已 sleep）。

        scheduler 在调用 wait_serv_start 前已 sleep serving_wait_time，
        wait_ctr_serv_start 不应再次 sleep，避免双重等待。
        """
        with mock.patch.object(ctr.time, "sleep") as mock_sleep, \
                mock.patch.object(
                    ctr, "get_allinone_services",
                    return_value=self.MOCK_SERVICES,
                ), \
                mock.patch.object(
                    ctr, "check_ctr_serv_ready", return_value=True
                ) as mock_check:
            result = ctr.wait_ctr_serv_start(self._task_config(), 2, "/tmp")
        self.assertTrue(result)
        mock_sleep.assert_not_called()
        # 2 个服务各检查一次
        self.assertEqual(mock_check.call_count, 2)
        mock_check.assert_any_call("127.0.0.1", 9010, "brpc_metrics")
        mock_check.assert_any_call("127.0.0.1", 9011, "brpc_metrics")

    def test_ready_after_retries(self):
        """部分服务重试后就绪。"""
        side_effects = [False, True, False, True]  # predictor 2次, proxy 2次
        with mock.patch.object(ctr.time, "sleep"), \
                mock.patch.object(
                    ctr, "get_allinone_services",
                    return_value=self.MOCK_SERVICES,
                ), \
                mock.patch.object(
                    ctr, "check_ctr_serv_ready", side_effect=side_effects
                ):
            result = ctr.wait_ctr_serv_start(self._task_config(), 0, "/tmp")
        self.assertTrue(result)

    def test_timeout_returns_false(self):
        """某服务超时未就绪返回 False。"""
        config = self._task_config(serving_ready_timeout=30)

        class FakeClock:
            def __init__(self):
                self.current = 0.0

            def time(self):
                self.current += 100.0
                return self.current

        clock = FakeClock()
        with mock.patch.object(ctr.time, "sleep"), \
                mock.patch.object(
                    ctr.time, "time", side_effect=clock.time
                ), \
                mock.patch.object(
                    ctr, "get_allinone_services",
                    return_value=self.MOCK_SERVICES,
                ), \
                mock.patch.object(
                    ctr, "check_ctr_serv_ready", return_value=False
                ):
            result = ctr.wait_ctr_serv_start(config, 0, "/tmp")
        self.assertFalse(result)

    def test_host_0_0_0_0_mapped_to_localhost(self):
        config = self._task_config(host_addr="0.0.0.0")
        with mock.patch.object(ctr.time, "sleep"), \
                mock.patch.object(
                    ctr, "get_allinone_services",
                    return_value=self.MOCK_SERVICES,
                ), \
                mock.patch.object(
                    ctr, "check_ctr_serv_ready", return_value=True
                ) as mock_check:
            ctr.wait_ctr_serv_start(config, 0, "/tmp")
        for call in mock_check.call_args_list:
            self.assertEqual(call[0][0], "127.0.0.1")

    def test_no_services_returns_false(self):
        with mock.patch.object(
            ctr, "get_allinone_services", return_value=[]
        ):
            result = ctr.wait_ctr_serv_start(self._task_config(), 0, "/tmp")
        self.assertFalse(result)


class GenerateCtrDownloadCommandTests(unittest.TestCase):
    """generate_ctr_download_command 单元测试（发布包下载模式）。"""

    def _svc(self, **overrides):
        svc = {"name": "9n_predictor", "base_name": "9n_predictor"}
        svc.update(overrides)
        return svc

    def _defaults(self, **overrides):
        defaults = {
            "ctr_home": "/workspace/9n-predictor",
            "allinone_services": [],
        }
        defaults.update(overrides)
        return defaults

    def test_returns_empty_when_no_download_url(self):
        """download_url 为空时返回空字符串。"""
        cmd = ctr.generate_ctr_download_command(
            {}, self._svc(), defaults=self._defaults()
        )
        self.assertEqual(cmd, "")

    def test_generates_wget_and_tar_command(self):
        """download_url 非空时生成 wget+tar 下载解压命令。"""
        svc = self._svc(download_url="http://oss.example.com/pred.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        self.assertIn("wget --no-verbose", cmd)
        self.assertIn("http://oss.example.com/pred.tgz", cmd)
        self.assertIn("tar xzf", cmd)
        self.assertIn("/tmp/9n_predictor_release.tgz", cmd)
        # 解压到服务 home 目录
        self.assertIn("cd /workspace/9n-predictor", cmd)
        # 清理临时文件
        self.assertIn("rm -f /tmp/9n_predictor_release.tgz", cmd)

    def test_idempotent_skip_when_binary_exists(self):
        """二进制已存在时跳过下载（幂等设计）。"""
        svc = self._svc(download_url="http://oss.example.com/pred.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        self.assertIn("if [ -f '", cmd)
        self.assertIn("skipping download", cmd)
        # 二进制路径：{ctr_home}/bin/9n_predictor_server
        self.assertIn(
            "/workspace/9n-predictor/bin/9n_predictor_server", cmd
        )

    def test_chmod_plus_x_after_extraction(self):
        """解压后对二进制 chmod +x，防止发布包权限位缺失导致
        启动 Permission denied。"""
        svc = self._svc(download_url="http://oss.example.com/pred.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        binary = "/workspace/9n-predictor/bin/9n_predictor_server"
        # 下载解压分支包含 chmod +x
        self.assertIn(f"chmod +x '{binary}'", cmd)

    def test_chmod_plus_x_in_idempotent_skip_branch(self):
        """幂等跳过分支也补 chmod +x，处理镜像预置无执行权限的二进制。"""
        svc = self._svc(download_url="http://oss.example.com/pred.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        # 幂等跳过分支（skipping download 之后）也应有 chmod +x
        skip_idx = cmd.index("skipping download")
        binary = "/workspace/9n-predictor/bin/9n_predictor_server"
        chmod_after_skip = f"chmod +x '{binary}'"
        self.assertIn(chmod_after_skip, cmd[skip_idx:])

    def test_binary_path_per_service(self):
        """各服务二进制相对路径正确。"""
        # proxy
        svc = self._svc(
            name="9n_proxy", base_name="9n_proxy",
            download_url="http://oss.example.com/proxy.tgz",
        )
        cmd = ctr.generate_ctr_download_command(
            {}, svc,
            defaults=self._defaults(proxy_home="/workspace/9n_proxy"),
        )
        self.assertIn("/workspace/9n_proxy/bin/9n_proxy_server", cmd)
        # featureserver
        svc = self._svc(
            name="9n_featureserver", base_name="9n_featureserver",
            download_url="http://oss.example.com/fs.tgz",
        )
        cmd = ctr.generate_ctr_download_command(
            {}, svc,
            defaults=self._defaults(
                featureserver_home="/workspace/9n_feature_server"
            ),
        )
        self.assertIn(
            "/workspace/9n_feature_server/bin/onefs", cmd
        )
        # remoteps
        svc = self._svc(
            name="9n_remoteps", base_name="9n_remoteps",
            download_url="http://oss.example.com/rps.tgz",
        )
        cmd = ctr.generate_ctr_download_command(
            {}, svc,
            defaults=self._defaults(remoteps_home="/workspace/9n_remoteps"),
        )
        self.assertIn("/workspace/9n_remoteps/bin/9n_predictor_ps", cmd)

    def test_task_config_url_overrides_svc_download_url(self):
        """task YAML 的 {base_name}_download_url 优先于服务定义。"""
        svc = self._svc(download_url="http://svc-url.example.com/old.tgz")
        config = {"9n_predictor_download_url": "http://override.example.com/new.tgz"}
        cmd = ctr.generate_ctr_download_command(
            config, svc, defaults=self._defaults()
        )
        self.assertIn("http://override.example.com/new.tgz", cmd)
        self.assertNotIn("http://svc-url.example.com/old.tgz", cmd)

    def test_task_config_empty_url_disables_download(self):
        """task YAML 显式置空 download_url 时禁用下载。"""
        svc = self._svc(download_url="http://svc-url.example.com/pred.tgz")
        config = {"9n_predictor_download_url": ""}
        cmd = ctr.generate_ctr_download_command(
            config, svc, defaults=self._defaults()
        )
        self.assertEqual(cmd, "")

    def test_proxy_env_included_when_configured(self):
        """配置代理时下载命令包含 proxy 环境变量。"""
        svc = self._svc(download_url="http://oss.example.com/pred.tgz")
        config = {"https_proxy_url": "http://proxy.jd.local:8080"}
        cmd = ctr.generate_ctr_download_command(
            config, svc, defaults=self._defaults()
        )
        self.assertIn("export https_proxy=http://proxy.jd.local:8080", cmd)

    def test_shard_service_uses_base_name_for_paths(self):
        """分片服务（name 含 -N 后缀）用 base_name 解析路径和 URL key。"""
        svc = self._svc(
            name="9n_remoteps-1", base_name="9n_remoteps",
            shard_index=1, shard_count=2,
            download_url="http://oss.example.com/rps.tgz",
        )
        cmd = ctr.generate_ctr_download_command(
            {}, svc,
            defaults=self._defaults(remoteps_home="/workspace/9n_remoteps"),
        )
        # tgz 文件名用 base_name
        self.assertIn("/tmp/9n_remoteps_release.tgz", cmd)
        # 二进制路径用 base_name 对应的 home 和 binary_rel
        self.assertIn("/workspace/9n_remoteps/bin/9n_predictor_ps", cmd)

    def test_svc_home_field_used_for_extract_dir(self):
        """allinone_services 条目 home 字段作为解压目录（新配置方式）。"""
        svc = self._svc(
            download_url="http://oss.example.com/pred.tgz",
            home="/opt/9n-predictor",
        )
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        # 解压到 svc home 字段指定的目录
        self.assertIn("cd /opt/9n-predictor", cmd)
        self.assertIn(
            "/opt/9n-predictor/bin/9n_predictor_server", cmd
        )

    def test_task_config_home_overrides_svc_home(self):
        """task YAML 顶层 ctr_home 优先于服务条目 home 字段。"""
        svc = self._svc(
            download_url="http://oss.example.com/pred.tgz",
            home="/svc/9n-predictor",
        )
        cmd = ctr.generate_ctr_download_command(
            {"ctr_home": "/override/9n-predictor"}, svc,
            defaults=self._defaults(),
        )
        self.assertIn("cd /override/9n-predictor", cmd)

    def test_flatten_cmd_present_for_nested_tarball(self):
        """下载命令包含扁平化逻辑（处理嵌套目录结构的发布包）。"""
        svc = self._svc(download_url="http://oss.example.com/proxy.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        # find 按二进制名定位（处理 pkg/bin/binary 和 pkg/binary 两种结构）
        self.assertIn(
            "find /workspace/9n-predictor -mindepth 2 -name 9n_predictor_server -type f",
            cmd,
        )
        # find -exec 将包含目录内容上移到 service_home
        self.assertIn("-exec sh -c", cmd)
        self.assertIn("dirname", cmd)
        self.assertIn("mv \\$p/*", cmd)
        # 二进制直接在 service_home 下时创建 bin/ 移入
        self.assertIn("mkdir -p /workspace/9n-predictor/bin && mv", cmd)

    def test_flatten_cmd_handles_pkg_without_bin_subdir(self):
        """扁平化逻辑处理 pkg/binary（无 bin/ 子目录）结构。

        当二进制直接在包根目录（不在 bin/ 下）时，basename 判断
        不等于 bin，直接将包根内容上移，再由后续 if 移入 bin/。
        """
        svc = self._svc(download_url="http://oss.example.com/proxy.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        # basename 判断：如果父目录是 bin/ 则再取上一级（包根目录）
        self.assertIn("\\$(basename \\$p) = bin", cmd)
        # 扁平化（情况 1）在根级移入（情况 2）之前执行
        flatten_pos = cmd.index("find /workspace/9n-predictor -mindepth 2")
        mkdir_pos = cmd.index("mkdir -p /workspace/9n-predictor/bin")
        self.assertLess(flatten_pos, mkdir_pos)

    def test_flatten_cmd_escapes_shell_vars_for_container(self):
        r"""扁平化命令中的 shell 变量必须转义（\$），避免宿主机 shell 提前展开。

        背景：exec_in_container 通过 sh -c "<cmd>" + shell=True 执行，
        双引号内的 $var 会被宿主机 shell 展开为空，导致容器内
        [ = '...' ] 报 unary operator expected。
        """
        svc = self._svc(download_url="http://oss.example.com/proxy.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        # 容器内 shell 变量以 \$ 形式存在（宿主机 double-quote 中 \$ → $）
        self.assertIn("\\$p", cmd)
        self.assertIn("\\$1", cmd)
        self.assertIn("\\$(dirname", cmd)
        self.assertIn("\\$(basename", cmd)
        # 不应出现未转义的 "$var" 模式（双引号包裹的 shell 变量）
        self.assertNotIn('"$', cmd)
        # 不应出现旧实现中的 $found / $bdir / $pkg / $d
        self.assertNotIn("$found", cmd)
        self.assertNotIn("$bdir", cmd)
        self.assertNotIn("$pkg", cmd)
        self.assertNotIn("$d", cmd)

    def test_verify_cmd_present_after_flatten(self):
        """下载命令包含校验逻辑（扁平化后二进制仍不存在则报错退出）。"""
        svc = self._svc(download_url="http://oss.example.com/proxy.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        self.assertIn("ERROR: binary not found at", cmd)
        self.assertIn("exit 1", cmd)
        # 校验在 echo 'Downloaded' 之前
        verify_pos = cmd.index("ERROR: binary not found at")
        echo_pos = cmd.index("Downloaded and extracted")
        self.assertLess(verify_pos, echo_pos)

    def test_flatten_cmd_only_runs_when_binary_missing(self):
        """扁平化逻辑仅在二进制不在预期路径时执行。"""
        svc = self._svc(download_url="http://oss.example.com/proxy.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        # flatten_cmd 以 if [ ! -f ... ] 开头，检查二进制不存在时才执行
        self.assertIn("if [ ! -f '/workspace/9n-predictor/bin/9n_predictor_server' ]", cmd)

    def test_local_relative_path_uses_cp(self):
        """download_url 为本地相对路径时用 cp 替代 wget。"""
        svc = self._svc(download_url="./9n_proxy_server_R2.3.9.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        # 不使用 wget
        self.assertNotIn("wget", cmd)
        # 用 cp 从 /workspace 下的绝对路径复制
        self.assertIn("cp '/workspace/9n_proxy_server_R2.3.9.tgz'", cmd)
        # 仍包含 tar 解压和扁平化/校验逻辑
        self.assertIn("tar xzf", cmd)
        self.assertIn("ERROR: binary not found at", cmd)

    def test_local_absolute_path_uses_cp(self):
        """download_url 为容器内绝对路径时原样使用 cp。"""
        svc = self._svc(download_url="/data/release/pred.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        self.assertNotIn("wget", cmd)
        self.assertIn("cp '/data/release/pred.tgz'", cmd)

    def test_local_bare_filename_resolves_to_workspace(self):
        """download_url 为纯文件名（无 ./ 前缀）时解析到 /workspace 下。"""
        svc = self._svc(download_url="onefs_r2.4.9.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        self.assertIn("cp '/workspace/onefs_r2.4.9.tgz'", cmd)

    def test_local_path_includes_existence_check(self):
        """本地路径下载前检查文件是否存在，不存在则报错退出。"""
        svc = self._svc(download_url="./pkg.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        self.assertIn("if [ ! -f '/workspace/pkg.tgz' ]", cmd)
        self.assertIn("ERROR: local release package not found at /workspace/pkg.tgz", cmd)

    def test_local_path_no_proxy_env(self):
        """本地路径下载不包含代理环境变量。"""
        svc = self._svc(download_url="./pkg.tgz")
        config = {"https_proxy_url": "http://proxy.jd.local:8080"}
        cmd = ctr.generate_ctr_download_command(
            config, svc, defaults=self._defaults()
        )
        self.assertNotIn("export https_proxy", cmd)

    def test_remote_url_still_uses_wget(self):
        """远程 URL 仍使用 wget（回归测试）。"""
        svc = self._svc(download_url="https://oss.example.com/pred.tgz")
        cmd = ctr.generate_ctr_download_command(
            {}, svc, defaults=self._defaults()
        )
        self.assertIn("wget --no-verbose", cmd)
        self.assertNotIn("cp '", cmd)


class GenerateCtrLibDownloadCommandTests(unittest.TestCase):
    """generate_ctr_lib_download_command 单元测试（lib 依赖包下载模式）。

    覆盖 featureserver libfg 等动态库依赖包的下载+解压+复制命令生成，
    以及 _get_service_lib_download_url 的 URL 解析优先级。
    """

    LIB_URL = "http://storage.jd.local/pinoctl/onefg/libfg_2_3_10_pb392.tgz"

    def _svc(self, **overrides):
        svc = {
            "name": "9n_featureserver",
            "base_name": "9n_featureserver",
            "lib_download_url": self.LIB_URL,
        }
        svc.update(overrides)
        return svc

    def _defaults(self, **overrides):
        defaults = {
            "featureserver_home": "/workspace/9n_feature_server",
            "allinone_services": [],
        }
        defaults.update(overrides)
        return defaults

    # ---- _get_service_lib_download_url ----

    def test_url_resolver_empty_when_no_url(self):
        """服务条目无 lib_download_url 时解析为空字符串。"""
        url = ctr._get_service_lib_download_url(
            {}, self._svc(lib_download_url=""), defaults=self._defaults()
        )
        self.assertEqual(url, "")

    def test_url_resolver_reads_svc_field(self):
        """URL 解析读取服务条目 lib_download_url 字段。"""
        url = ctr._get_service_lib_download_url(
            {}, self._svc(), defaults=self._defaults()
        )
        self.assertEqual(url, self.LIB_URL)

    def test_url_resolver_task_config_overrides_svc(self):
        """task YAML {base_name}_lib_download_url 优先于服务条目。"""
        config = {
            "9n_featureserver_lib_download_url": "http://override.example.com/lib.tgz"
        }
        url = ctr._get_service_lib_download_url(
            config, self._svc(), defaults=self._defaults()
        )
        self.assertEqual(url, "http://override.example.com/lib.tgz")

    def test_url_resolver_task_config_empty_disables(self):
        """task YAML 显式置空 lib_download_url 时解析为空。"""
        config = {"9n_featureserver_lib_download_url": ""}
        url = ctr._get_service_lib_download_url(
            config, self._svc(), defaults=self._defaults()
        )
        self.assertEqual(url, "")

    # ---- generate_ctr_lib_download_command ----

    def test_returns_empty_when_no_lib_download_url(self):
        """lib_download_url 为空时返回空字符串。"""
        cmd = ctr.generate_ctr_lib_download_command(
            {}, self._svc(lib_download_url=""), defaults=self._defaults()
        )
        self.assertEqual(cmd, "")

    def test_generates_wget_tar_find_command(self):
        """远程 URL 生成 wget+tar+find 下载解压复制命令。"""
        cmd = ctr.generate_ctr_lib_download_command(
            {}, self._svc(), defaults=self._defaults()
        )
        self.assertIn("wget --no-verbose", cmd)
        self.assertIn(self.LIB_URL, cmd)
        self.assertIn("tar xzf", cmd)
        # 临时文件路径用 base_name
        self.assertIn("/tmp/9n_featureserver_lib.tgz", cmd)
        self.assertIn("/tmp/9n_featureserver_lib_extract", cmd)
        # find 定位 .so 文件并复制到 {service_home}/lib/
        self.assertIn("find /tmp/9n_featureserver_lib_extract", cmd)
        self.assertIn("-name '*.so'", cmd)
        self.assertIn("/workspace/9n_feature_server/lib/", cmd)

    def test_find_matches_symlinks_for_lib_dependencies(self):
        """find 同时匹配普通文件和符号链接，cp -fL 解引用生成真实文件。

        libssl.so.10 等依赖在包内通常是指向 libssl.so.1.0.2k 的符号链接，
        仅 -type f 会漏掉链接名导致 dlopen 找不到依赖库。
        """
        cmd = ctr.generate_ctr_lib_download_command(
            {}, self._svc(), defaults=self._defaults()
        )
        # 同时匹配 -type f 和 -type l
        self.assertIn("-type f -o -type l", cmd)
        # cp -fL 解引用符号链接
        self.assertIn("cp -fL", cmd)

    def test_idempotent_skip_when_libfg_exists(self):
        """libfg.so 已存在时跳过下载（幂等设计）。"""
        cmd = ctr.generate_ctr_lib_download_command(
            {}, self._svc(), defaults=self._defaults()
        )
        self.assertIn("if [ -f '", cmd)
        self.assertIn("skipping lib download", cmd)
        # libfg.so 路径：{featureserver_home}/lib/libfg.so
        self.assertIn(
            "/workspace/9n_feature_server/lib/libfg.so", cmd
        )

    def test_libfg_verify_path(self):
        """校验 libfg.so 位于 {service_home}/lib/libfg.so。"""
        cmd = ctr.generate_ctr_lib_download_command(
            {}, self._svc(), defaults=self._defaults()
        )
        self.assertIn(
            "if [ ! -f '/workspace/9n_feature_server/lib/libfg.so' ]", cmd
        )
        self.assertIn("ERROR: libfg.so not found at", cmd)

    def test_task_config_lib_url_overrides_svc(self):
        """task YAML 的 {base_name}_lib_download_url 优先于服务定义。"""
        config = {
            "9n_featureserver_lib_download_url": "http://override.example.com/lib.tgz"
        }
        cmd = ctr.generate_ctr_lib_download_command(
            config, self._svc(), defaults=self._defaults()
        )
        self.assertIn("http://override.example.com/lib.tgz", cmd)
        self.assertNotIn(self.LIB_URL, cmd)

    def test_task_config_empty_lib_url_disables_download(self):
        """task YAML 显式置空 lib_download_url 时禁用下载。"""
        config = {"9n_featureserver_lib_download_url": ""}
        cmd = ctr.generate_ctr_lib_download_command(
            config, self._svc(), defaults=self._defaults()
        )
        self.assertEqual(cmd, "")

    def test_proxy_env_included_when_configured(self):
        """配置代理时下载命令包含 proxy 环境变量。"""
        config = {"https_proxy_url": "http://proxy.jd.local:8080"}
        cmd = ctr.generate_ctr_lib_download_command(
            config, self._svc(), defaults=self._defaults()
        )
        self.assertIn("export https_proxy=http://proxy.jd.local:8080", cmd)

    def test_local_path_uses_cp(self):
        """lib_download_url 为本地路径时用 cp 替代 wget。"""
        svc = self._svc(lib_download_url="./libfg.tgz")
        cmd = ctr.generate_ctr_lib_download_command(
            {}, svc, defaults=self._defaults()
        )
        self.assertNotIn("wget", cmd)
        self.assertIn("cp '/workspace/libfg.tgz'", cmd)
        # 本地路径包含存在性检查
        self.assertIn("if [ ! -f '/workspace/libfg.tgz' ]", cmd)

    def test_cleanup_temp_files(self):
        """命令包含临时文件清理。"""
        cmd = ctr.generate_ctr_lib_download_command(
            {}, self._svc(), defaults=self._defaults()
        )
        self.assertIn("rm -f /tmp/9n_featureserver_lib.tgz", cmd)
        self.assertIn("rm -rf /tmp/9n_featureserver_lib_extract", cmd)

    def test_svc_home_field_used_for_lib_dir(self):
        """服务条目 home 字段决定 lib 目录位置。"""
        svc = self._svc(home="/opt/9n_feature_server")
        cmd = ctr.generate_ctr_lib_download_command(
            {}, svc, defaults=self._defaults()
        )
        self.assertIn("/opt/9n_feature_server/lib/libfg.so", cmd)


class CtrMultiHostDeploymentTests(unittest.TestCase):
    """CTR 多机部署相关函数单元测试。

    覆盖 resolve_ctr_service_hosts / get_ctr_service_host /
    is_ctr_multi_host / get_ctr_benchmark_endpoint 多机分支 /
    wait_ctr_serv_start 多机探测 / generate_ctr_serv_commands host 字段。
    """

    MOCK_DEFAULTS = {
        "gpu_image_name": "pred-gpu-img",
        "cpu_image_name": "pred-cpu-img",
        "npu_image_name": "pred-npu-img",
        "allinone_services": [
            {"name": "9n_predictor", "port": 9010,
             "home": "/workspace/9n-predictor",
             "startup_command": "", "image_name": "",
             "gpus": "all", "shm_size": "8g", "optional": False},
            {"name": "9n_proxy", "port": 9110,
             "home": "/workspace/9n_proxy",
             "script_template": "ctr_proxy_template.sh",
             "image_name": "", "gpus": "", "shm_size": "4g",
             "optional": False},
            {"name": "9n_featureserver", "port": 22690,
             "home": "/workspace/9n_feature_server",
             "script_template": "ctr_featureserver_template.sh",
             "image_name": "", "gpus": "", "shm_size": "4g",
             "optional": False},
        ],
    }

    def _multi_host_config(self):
        """三机部署：predictor/proxy/featureserver 各在一台主机。"""
        return {
            "hardware_type": "gpu",
            "port": 9010,
            "deployment": {
                "instances": [
                    {"host": "10.0.0.1", "role": "predictor",
                     "device_ids": [0, 1]},
                    {"host": "10.0.0.2", "role": "proxy"},
                    {"host": "10.0.0.3", "role": "featureserver"},
                ],
            },
        }

    # ---- resolve_ctr_service_hosts ----

    def test_resolve_hosts_no_deployment_returns_empty(self):
        """无 deployment.instances 时返回空 dict（单机本地部署）。"""
        result = ctr.resolve_ctr_service_hosts({"port": 9010})
        self.assertEqual(result, {})

    def test_resolve_hosts_maps_roles_to_service_names(self):
        """role（predictor/proxy/...）映射到 9n_predictor/9n_proxy/...。"""
        result = ctr.resolve_ctr_service_hosts(self._multi_host_config())
        self.assertEqual(result["9n_predictor"], "10.0.0.1")
        self.assertEqual(result["9n_proxy"], "10.0.0.2")
        self.assertEqual(result["9n_featureserver"], "10.0.0.3")

    def test_resolve_hosts_accepts_full_service_name_as_role(self):
        """role 也可直接写完整服务名（9n_predictor 等）。"""
        config = {
            "deployment": {"instances": [
                {"host": "10.0.0.5", "role": "9n_remoteps"},
            ]},
        }
        result = ctr.resolve_ctr_service_hosts(config)
        self.assertEqual(result.get("9n_remoteps"), "10.0.0.5")

    def test_resolve_hosts_accumulates_multi_instance_hosts(self):
        """同一服务多实例（分布式分片）：值为逗号分隔主机列表。"""
        config = {
            "deployment": {"instances": [
                {"host": "10.0.0.1", "role": "predictor"},
                {"host": "10.0.0.2", "role": "predictor"},
            ]},
        }
        result = ctr.resolve_ctr_service_hosts(config)
        self.assertEqual(result["9n_predictor"], "10.0.0.1,10.0.0.2")

    def test_resolve_hosts_deduplicates_same_host(self):
        """同主机重复注册同一服务不产生重复条目。"""
        config = {
            "deployment": {"instances": [
                {"host": "10.0.0.1", "role": "predictor"},
                {"host": "10.0.0.1", "role": "predictor"},
            ]},
        }
        result = ctr.resolve_ctr_service_hosts(config)
        self.assertEqual(result["9n_predictor"], "10.0.0.1")

    def test_resolve_hosts_ignores_invalid_entries(self):
        """非 dict 条目、空 role、未知 role、空 host 均被忽略。"""
        config = {
            "deployment": {"instances": [
                "not-a-dict",
                {"host": "10.0.0.1", "role": ""},
                {"host": "10.0.0.2", "role": "unknown_role"},
                {"role": "predictor"},  # 无 host
            ]},
        }
        result = ctr.resolve_ctr_service_hosts(config)
        self.assertEqual(result, {})

    # ---- get_ctr_service_host ----

    def test_get_service_host_returns_first_for_multi_instance(self):
        """多实例服务返回首个主机地址。"""
        config = {
            "deployment": {"instances": [
                {"host": "10.0.0.1", "role": "predictor"},
                {"host": "10.0.0.2", "role": "predictor"},
            ]},
        }
        svc = {"base_name": "9n_predictor", "name": "9n_predictor"}
        self.assertEqual(ctr.get_ctr_service_host(config, svc), "10.0.0.1")

    def test_get_service_host_empty_for_single_host_deploy(self):
        """单机部署（无 instances）返回空字符串表示本地。"""
        svc = {"base_name": "9n_predictor", "name": "9n_predictor"}
        self.assertEqual(ctr.get_ctr_service_host({"port": 9010}, svc), "")

    # ---- is_ctr_multi_host ----

    def test_is_multi_host_true_for_distinct_hosts(self):
        """服务分布在不同主机 → True。"""
        self.assertTrue(ctr.is_ctr_multi_host(self._multi_host_config()))

    def test_is_multi_host_false_for_single_host(self):
        """所有服务在同一主机 → False。"""
        config = {
            "deployment": {"instances": [
                {"host": "10.0.0.1", "role": "predictor"},
                {"host": "10.0.0.1", "role": "proxy"},
            ]},
        }
        self.assertFalse(ctr.is_ctr_multi_host(config))

    def test_is_multi_host_false_without_deployment(self):
        """无 deployment.instances → False。"""
        self.assertFalse(ctr.is_ctr_multi_host({"port": 9010}))

    # ---- get_ctr_benchmark_endpoint 多机 ----

    def test_benchmark_endpoint_uses_target_service_host(self):
        """多机时 benchmark 目标地址为目标服务所在主机。"""
        config = self._multi_host_config()
        config["benchmark_target_service"] = "9n_proxy"
        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ):
            host, port = ctr.get_ctr_benchmark_endpoint(config)
        self.assertEqual(host, "10.0.0.2")
        self.assertEqual(port, 9110)

    def test_benchmark_endpoint_predictor_on_remote_host(self):
        """默认目标 predictor 在远端时，host 为 predictor 主机。"""
        config = self._multi_host_config()
        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ):
            host, port = ctr.get_ctr_benchmark_endpoint(config)
        self.assertEqual(host, "10.0.0.1")
        self.assertEqual(port, 9010)

    def test_benchmark_endpoint_shard_name_resolves_base(self):
        """分片名（9n_predictor-0）取 base_name 查主机映射。"""
        config = {
            "hardware_type": "gpu",
            "benchmark_target_service": "9n_predictor-0",
            "deployment": {"instances": [
                {"host": "10.0.0.9", "role": "predictor"},
            ]},
        }
        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ):
            host, port = ctr.get_ctr_benchmark_endpoint(config)
        # 9n_predictor-0 不在 services 中，回退 9n_predictor 端口
        # 但 host 从 base_name 映射解析
        self.assertEqual(host, "10.0.0.9")
        self.assertEqual(port, 9010)

    def test_benchmark_endpoint_single_host_falls_back(self):
        """单机部署回退 host_addr/127.0.0.1。"""
        config = {"hardware_type": "gpu", "port": 9010,
                  "host_addr": "192.168.1.100"}
        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ):
            host, port = ctr.get_ctr_benchmark_endpoint(config)
        self.assertEqual(host, "192.168.1.100")

    # ---- get_ctr_benchmark_endpoint 对照场景 ----

    def test_benchmark_endpoint_comparison_falls_back_to_base(self):
        """对照展开时默认 target 9n_predictor 回退到 base 实例。

        comparison.enabled=true 时 9n_predictor 展开为 -base/-stage，
        无 deployment.instances、无顶层 port：endpoint 取 base 主机 +
        base 端口（与 resolve 取逗号列表首个一致），不误用兜底 9010。
        """
        config = {
            "hardware_type": "npu",
            "comparison": {
                "enabled": True,
                "remoteps_mode": "shared",
                "base": {"host": "10.0.0.1", "port": 8010,
                         "device_ids": [0], "model_path": "/mnt/cfs/base"},
                "stage": {"host": "10.0.0.2", "port": 8011,
                          "device_ids": [1], "model_path": "/mnt/cfs/stage"},
            },
        }
        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ):
            host, port = ctr.get_ctr_benchmark_endpoint(config)
        self.assertEqual(host, "10.0.0.1")
        self.assertEqual(port, 8010)

    def test_benchmark_endpoint_comparison_explicit_stage_target(self):
        """显式 target 9n_predictor-stage 精确匹配 stage 实例。"""
        config = {
            "hardware_type": "npu",
            "benchmark_target_service": "9n_predictor-stage",
            "comparison": {
                "enabled": True,
                "remoteps_mode": "shared",
                "base": {"host": "10.0.0.1", "port": 8010,
                         "device_ids": [0], "model_path": "/mnt/cfs/base"},
                "stage": {"host": "10.0.0.2", "port": 8011,
                          "device_ids": [1], "model_path": "/mnt/cfs/stage"},
            },
        }
        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ):
            host, port = ctr.get_ctr_benchmark_endpoint(config)
        self.assertEqual(host, "10.0.0.2")
        self.assertEqual(port, 8011)

    def test_benchmark_endpoint_anonymous_mode_exact_match(self):
        """匿名模式（enabled=false）实例名 9n_predictor 无后缀，精确匹配。

        stage 单实例 host/port 从 comparison.stage 透传，不走对照回退。
        """
        config = {
            "hardware_type": "npu",
            "comparison": {
                "enabled": False,
                "stage": {"host": "10.0.0.5", "port": 8010,
                          "device_ids": [0], "model_path": "/mnt/cfs/stage"},
            },
        }
        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ):
            host, port = ctr.get_ctr_benchmark_endpoint(config)
        self.assertEqual(host, "10.0.0.5")
        self.assertEqual(port, 8010)

    # ---- wait_ctr_serv_start 多机 ----

    def test_wait_start_probes_each_service_on_its_host(self):
        """多机时每个服务探测自身主机地址，而非统一 host_addr。"""
        config = self._multi_host_config()
        config["serving_ready_timeout"] = 1
        config["ready_check_interval"] = 1

        probed = []

        def fake_check(host, port, endpoint="brpc_metrics", timeout=5):
            probed.append((host, port))
            return True  # 立即就绪

        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ), mock.patch.object(
            ctr, "check_ctr_serv_ready", side_effect=fake_check,
        ):
            result = ctr.wait_ctr_serv_start(config, 0, "/tmp")

        self.assertTrue(result)
        # 3 个服务各探测一次，host 为各自主机
        self.assertEqual(len(probed), 3)
        self.assertEqual(probed[0], ("10.0.0.1", 9010))   # predictor
        self.assertEqual(probed[1], ("10.0.0.2", 9110))   # proxy
        self.assertEqual(probed[2], ("10.0.0.3", 22690))  # featureserver

    def test_wait_start_single_host_uses_default_host(self):
        """单机部署探测 default_host（host_addr 或 127.0.0.1）。"""
        config = {"hardware_type": "gpu", "port": 9010,
                  "host_addr": "0.0.0.0",
                  "serving_ready_timeout": 1, "ready_check_interval": 1}

        probed = []

        def fake_check(host, port, endpoint="brpc_metrics", timeout=5):
            probed.append((host, port))
            return True

        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ), mock.patch.object(
            ctr, "check_ctr_serv_ready", side_effect=fake_check,
        ):
            result = ctr.wait_ctr_serv_start(config, 0, "/tmp")

        self.assertTrue(result)
        # 0.0.0.0 → 127.0.0.1
        for host, _ in probed:
            self.assertEqual(host, "127.0.0.1")

    def test_wait_start_returns_false_when_service_not_ready(self):
        """服务在超时内未就绪 → 返回 False。"""
        config = self._multi_host_config()
        config["serving_ready_timeout"] = 1
        config["ready_check_interval"] = 1

        # mock time.sleep 避免真实等待；mock time.time 快速推进超时
        fake_now = [0.0]

        def fake_time():
            fake_now[0] += 2.0  # 每次调用推进 2 秒，立即超过 1 秒超时
            return fake_now[0]

        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ), mock.patch.object(
            ctr, "check_ctr_serv_ready", return_value=False,
        ), mock.patch.object(
            ctr.time, "time", side_effect=fake_time,
        ), mock.patch.object(
            ctr.time, "sleep",
        ):
            result = ctr.wait_ctr_serv_start(config, 0, "/tmp")

        self.assertFalse(result)

    def test_wait_start_comparison_probes_role_hosts(self):
        """对照展开时 base/stage 实例各自探测 comparison.{role}.host。

        无 deployment.instances：predictor 展开为 base/stage 两实例，
        svc.host 从 comparison.{role}.host 透传，各自探测正确主机与端口；
        未配置 host 的服务（proxy/featureserver）回退 default_host。
        """
        config = {
            "hardware_type": "npu",
            "serving_ready_timeout": 1,
            "ready_check_interval": 1,
            "comparison": {
                "enabled": True,
                "remoteps_mode": "shared",
                "base": {"host": "10.0.0.1", "port": 8010,
                         "device_ids": [0], "model_path": "/mnt/cfs/base"},
                "stage": {"host": "10.0.0.2", "port": 8011,
                          "device_ids": [1], "model_path": "/mnt/cfs/stage"},
            },
        }

        probed = []

        def fake_check(host, port, endpoint="brpc_metrics", timeout=5):
            probed.append((host, port))
            return True  # 立即就绪

        with mock.patch.object(
            ctr, "_load_ctr_config_defaults",
            return_value=self.MOCK_DEFAULTS,
        ), mock.patch.object(
            ctr, "check_ctr_serv_ready", side_effect=fake_check,
        ):
            result = ctr.wait_ctr_serv_start(config, 0, "/tmp")

        self.assertTrue(result)
        # 9n_predictor 展开为 base/stage 两实例 + proxy + featureserver = 4
        self.assertEqual(len(probed), 4)
        self.assertEqual(probed[0], ("10.0.0.1", 8010))   # predictor-base
        self.assertEqual(probed[1], ("10.0.0.2", 8011))   # predictor-stage
        # proxy/featureserver 未配置 host → default_host 127.0.0.1
        self.assertEqual(probed[2], ("127.0.0.1", 9110))  # proxy
        self.assertEqual(probed[3], ("127.0.0.1", 22690))  # featureserver

    # ---- generate_ctr_serv_commands host 字段 ----

    def test_commands_host_field_populated_for_multi_host(self):
        """多机部署时每个命令条目 host 为对应服务主机。"""
        config = self._multi_host_config()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager, "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    config, {}, output_file_path=tmp
                )
        self.assertEqual(len(commands), 3)
        by_name = {c["name"]: c for c in commands}
        self.assertEqual(by_name["9n_predictor"]["host"], "10.0.0.1")
        self.assertEqual(by_name["9n_proxy"]["host"], "10.0.0.2")
        self.assertEqual(by_name["9n_featureserver"]["host"], "10.0.0.3")

    def test_commands_host_field_multi_instance_takes_first(self):
        """多实例服务 host 取首个主机。"""
        config = {
            "hardware_type": "gpu",
            "port": 9010,
            "deployment": {"instances": [
                {"host": "10.0.0.1", "role": "predictor"},
                {"host": "10.0.0.2", "role": "predictor"},
                {"host": "10.0.0.3", "role": "proxy"},
            ]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager, "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    config, {}, output_file_path=tmp
                )
        by_name = {c["name"]: c for c in commands}
        self.assertEqual(by_name["9n_predictor"]["host"], "10.0.0.1")
        self.assertEqual(by_name["9n_proxy"]["host"], "10.0.0.3")

    def test_commands_host_field_empty_for_single_host(self):
        """单机部署 host 为空字符串（scheduler 在本地执行）。"""
        config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager, "path_mapping_in_container",
                side_effect=lambda p: p,
            ), mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                commands = ctr.generate_ctr_serv_commands(
                    config, {}, output_file_path=tmp
                )
        for entry in commands:
            self.assertEqual(entry["host"], "")

    # ---- 多机端口唯一性按主机分组 ----

    def test_port_overlap_allowed_across_hosts(self):
        """多机部署时不同主机端口可重叠（如 predictor 与 remoteps 同用 8010）。"""
        config = {
            "hardware_type": "gpu",
            "port": 8010,  # 覆盖 predictor 端口为 8010
            "enable_remoteps": True,
            "deployment": {"instances": [
                {"host": "10.0.0.1", "role": "predictor"},
                {"host": "10.0.0.2", "role": "proxy"},
                {"host": "10.0.0.2", "role": "remoteps"},
            ]},
        }
        defaults = {
            "gpu_image_name": "pred-gpu-img",
            "allinone_services": [
                {"name": "9n_predictor", "port": 9010, "optional": False},
                {"name": "9n_proxy", "port": 9110, "optional": False},
                {"name": "9n_remoteps", "port": 8010, "optional": True,
                 "enable_key": "enable_remoteps"},
            ],
        }
        services = ctr.get_allinone_services(config, defaults=defaults)
        # predictor(8010) 在 10.0.0.1，remoteps(8010) 在 10.0.0.2 → 合法
        by_name = {s["name"]: s for s in services}
        self.assertEqual(by_name["9n_predictor"]["port"], 8010)
        self.assertEqual(by_name["9n_remoteps"]["port"], 8010)

    def test_port_conflict_on_same_host_still_raises(self):
        """同主机端口冲突仍然报错。"""
        config = {
            "hardware_type": "gpu",
            "port": 9110,  # predictor 覆盖为 9110，与同主机 proxy 冲突
            "deployment": {"instances": [
                {"host": "10.0.0.1", "role": "predictor"},
                {"host": "10.0.0.1", "role": "proxy"},
            ]},
        }
        defaults = {
            "gpu_image_name": "pred-gpu-img",
            "allinone_services": [
                {"name": "9n_predictor", "port": 9010, "optional": False},
                {"name": "9n_proxy", "port": 9110, "optional": False},
            ],
        }
        with self.assertRaises(ValueError) as ctx:
            ctr.get_allinone_services(config, defaults=defaults)
        self.assertIn("Duplicate port 9110 on host 10.0.0.1", str(ctx.exception))

    # ---- 镜像选择（仅 predictor 按硬件类型，其余服务始终 cpu_image_name）----

    def _npu_multi_host_config(self):
        """NPU 多机部署：predictor 在 NPU 机器，其余在 CPU 机器。"""
        return {
            "hardware_type": "npu",
            "port": 8010,
            "deployment": {
                "instances": [
                    {"host": "10.0.0.1", "role": "predictor",
                     "device_ids": [0]},
                    {"host": "10.0.0.2", "role": "proxy"},
                    {"host": "10.0.0.2", "role": "featureserver"},
                ],
            },
        }

    def test_multi_host_cpu_services_use_cpu_image(self):
        """多机部署：predictor 按硬件类型选镜像，其余服务始终 cpu_image_name。"""
        services = ctr.get_allinone_services(
            self._npu_multi_host_config(), defaults=self.MOCK_DEFAULTS,
        )
        by_name = {s["name"]: s for s in services}
        # predictor 在有 device_ids 的 NPU 主机 → npu 镜像
        self.assertEqual(
            by_name["9n_predictor"]["image_name"], "pred-npu-img",
        )
        # proxy/featureserver 不依赖 NPU/GPU 运行时 → 始终 cpu 镜像
        self.assertEqual(
            by_name["9n_proxy"]["image_name"], "pred-cpu-img",
        )
        self.assertEqual(
            by_name["9n_featureserver"]["image_name"], "pred-cpu-img",
        )

    def test_multi_host_hw_type_field(self):
        """多机部署：predictor hw_type=任务硬件类型，其余服务始终 cpu。"""
        services = ctr.get_allinone_services(
            self._npu_multi_host_config(), defaults=self.MOCK_DEFAULTS,
        )
        by_name = {s["name"]: s for s in services}
        self.assertEqual(by_name["9n_predictor"]["hw_type"], "npu")
        self.assertEqual(by_name["9n_proxy"]["hw_type"], "cpu")
        self.assertEqual(by_name["9n_featureserver"]["hw_type"], "cpu")

    def test_single_host_predictor_hw_others_cpu(self):
        """单机部署：predictor 按 hardware_type 选镜像，其余服务始终 cpu。"""
        config = {"hardware_type": "npu", "port": 8010}
        services = ctr.get_allinone_services(
            config, defaults=self.MOCK_DEFAULTS,
        )
        by_name = {s["name"]: s for s in services}
        # predictor：NPU 镜像 + NPU hw_type（挂载 NPU 设备）
        self.assertEqual(by_name["9n_predictor"]["image_name"], "pred-npu-img")
        self.assertEqual(by_name["9n_predictor"]["hw_type"], "npu")
        # proxy/featureserver：始终 CPU 镜像 + cpu hw_type（不挂载设备）
        self.assertEqual(by_name["9n_proxy"]["image_name"], "pred-cpu-img")
        self.assertEqual(by_name["9n_proxy"]["hw_type"], "cpu")
        self.assertEqual(by_name["9n_featureserver"]["image_name"], "pred-cpu-img")
        self.assertEqual(by_name["9n_featureserver"]["hw_type"], "cpu")

    def test_multi_host_service_level_image_override(self):
        """服务级 image_name 非空时优先使用（向后兼容显式覆盖）。"""
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["allinone_services"] = [
            {"name": "9n_predictor", "port": 9010, "optional": False,
             "image_name": "custom-pred-img"},
            {"name": "9n_proxy", "port": 9110, "optional": False},
        ]
        services = ctr.get_allinone_services(
            self._npu_multi_host_config(), defaults=defaults,
        )
        by_name = {s["name"]: s for s in services}
        # 显式覆盖的 image_name 不被 cpu_image_name 替换
        self.assertEqual(by_name["9n_predictor"]["image_name"], "custom-pred-img")
        # 未覆盖的非 predictor 服务始终使用 cpu_image_name
        self.assertEqual(by_name["9n_proxy"]["image_name"], "pred-cpu-img")

    def test_multi_host_predictor_hw_others_cpu_even_with_devices(self):
        """所有 instance 都有 device_ids：仅 predictor 用硬件镜像，其余仍 cpu。

        非 predictor 服务（proxy/featureserver/remoteps）不依赖 NPU/GPU
        运行时，即使所在主机配了 device_ids 也始终使用 cpu_image_name。
        """
        config = {
            "hardware_type": "npu",
            "port": 8010,
            "deployment": {"instances": [
                {"host": "10.0.0.1", "role": "predictor", "device_ids": [0]},
                {"host": "10.0.0.2", "role": "proxy", "device_ids": [0]},
            ]},
        }
        defaults = {
            "npu_image_name": "pred-npu-img",
            "cpu_image_name": "pred-cpu-img",
            "allinone_services": [
                {"name": "9n_predictor", "port": 9010, "optional": False},
                {"name": "9n_proxy", "port": 9110, "optional": False},
            ],
        }
        services = ctr.get_allinone_services(config, defaults=defaults)
        by_name = {s["name"]: s for s in services}
        # predictor：NPU 镜像 + NPU hw_type
        self.assertEqual(by_name["9n_predictor"]["image_name"], "pred-npu-img")
        self.assertEqual(by_name["9n_predictor"]["hw_type"], "npu")
        # proxy：即使主机有 device_ids 也始终 CPU 镜像 + cpu hw_type
        self.assertEqual(by_name["9n_proxy"]["image_name"], "pred-cpu-img")
        self.assertEqual(by_name["9n_proxy"]["hw_type"], "cpu")

    # ---- remoteps 分片展开 + 多机部署（对齐 e2e predictor_remoteps yaml）----

    def test_remoteps_shards_on_dedicated_host(self):
        """remoteps 分片展开 + 多机部署：2 副本部署在独立主机。

        场景：predictor 与 remoteps 分机，remoteps 通过
        9n_remoteps_shard_count 展开为 2 个分片容器（端口递增），
        全部映射到 role: remoteps 主机。
        """
        config = {
            "hardware_type": "npu",
            "port": 8010,  # 覆盖 predictor 端口
            "enabled_services": ["9n_predictor", "9n_remoteps"],
            "enable_remoteps": True,
            "9n_remoteps_shard_count": 2,
            "deployment": {"instances": [
                {"host": "10.0.0.1", "role": "predictor", "device_ids": [0]},
                {"host": "10.0.0.2", "role": "remoteps", "device_ids": [0]},
            ]},
        }
        defaults = {
            "npu_image_name": "pred-npu-img",
            "cpu_image_name": "pred-cpu-img",
            "allinone_services": [
                {"name": "9n_predictor", "port": 9010, "optional": False},
                {"name": "9n_remoteps", "port": 8010, "optional": True,
                 "enable_key": "enable_remoteps", "shard_count": 1,
                 "startup_command": "rps --idx={shard_index} --n={shard_count}"},
            ],
        }
        services = ctr.get_allinone_services(config, defaults=defaults)
        by_name = {s["name"]: s for s in services}
        # 1. 分片展开：predictor + 2 个 remoteps 分片
        self.assertEqual(
            sorted(by_name), ["9n_predictor", "9n_remoteps-0", "9n_remoteps-1"]
        )
        # 2. 端口：predictor 8010（10.0.0.1）/ remoteps 8010+8011（10.0.0.2）
        #    多机部署按主机分组校验，不同主机端口可重叠
        self.assertEqual(by_name["9n_predictor"]["port"], 8010)
        self.assertEqual(by_name["9n_remoteps-0"]["port"], 8010)
        self.assertEqual(by_name["9n_remoteps-1"]["port"], 8011)
        # 3. 分片元数据
        rps0 = by_name["9n_remoteps-0"]
        rps1 = by_name["9n_remoteps-1"]
        self.assertEqual(rps0["shard_index"], 0)
        self.assertEqual(rps1["shard_index"], 1)
        self.assertEqual(rps0["shard_count"], 2)
        self.assertEqual(rps0["base_name"], "9n_remoteps")
        # 4. host 解析：两个分片 base_name 均为 9n_remoteps，映射到同一主机
        self.assertEqual(ctr.get_ctr_service_host(config, rps0), "10.0.0.2")
        self.assertEqual(ctr.get_ctr_service_host(config, rps1), "10.0.0.2")
        # 5. 镜像：remoteps 不依赖 NPU 运行时 → 始终 cpu 镜像 + cpu hw_type
        #    （即使 instance 配了 device_ids 也不拉取 NPU 镜像）
        self.assertEqual(rps0["image_name"], "pred-cpu-img")
        self.assertEqual(rps0["hw_type"], "cpu")
        self.assertEqual(rps1["image_name"], "pred-cpu-img")
        self.assertEqual(rps1["hw_type"], "cpu")

    # ---- 无 deployment.instances 的对照部署主机解析 ----

    def test_resolve_hosts_comparison_role_host_no_deployment(self):
        """comparison.{role}.host 映射 9n_predictor，无需 deployment.instances。

        base/stage 异机时累积为逗号分隔列表（与 svc.host 透传一致）。
        """
        config = {
            "comparison": {
                "enabled": True,
                "remoteps_mode": "shared",
                "base": {"host": "10.0.0.1", "device_ids": 0},
                "stage": {"host": "10.0.0.2", "device_ids": 1},
            },
        }
        result = ctr.resolve_ctr_service_hosts(config)
        self.assertEqual(result["9n_predictor"], "10.0.0.1,10.0.0.2")

    def test_resolve_hosts_remoteps_host_global_key(self):
        """shared 模式 9n_remoteps 主机从 9n_remoteps_host 全局键读取。"""
        config = {
            "9n_remoteps_host": "10.0.0.3",
            "comparison": {
                "enabled": True,
                "remoteps_mode": "shared",
                "base": {"host": "10.0.0.1"},
                "stage": {"host": "10.0.0.2"},
            },
        }
        result = ctr.resolve_ctr_service_hosts(config)
        self.assertEqual(result["9n_predictor"], "10.0.0.1,10.0.0.2")
        # shared 模式 remoteps 不从角色读取，由全局键补充
        self.assertEqual(result["9n_remoteps"], "10.0.0.3")

    def test_resolve_hosts_separate_mode_remoteps_from_roles(self):
        """separate 模式 9n_remoteps 也从 comparison.{role}.host 读取。"""
        config = {
            "comparison": {
                "enabled": True,
                "remoteps_mode": "separate",
                "base": {"host": "10.0.0.1"},
                "stage": {"host": "10.0.0.2"},
            },
        }
        result = ctr.resolve_ctr_service_hosts(config)
        self.assertEqual(result["9n_predictor"], "10.0.0.1,10.0.0.2")
        self.assertEqual(result["9n_remoteps"], "10.0.0.1,10.0.0.2")

    def test_resolve_hosts_anonymous_mode_stage_host(self):
        """匿名模式（enabled=false）stage.host 映射 9n_predictor，
        remoteps 主机从 9n_remoteps_host 全局键读取。"""
        config = {
            "9n_remoteps_host": "10.0.0.6",
            "comparison": {
                "enabled": False,
                "stage": {"host": "10.0.0.5"},
            },
        }
        result = ctr.resolve_ctr_service_hosts(config)
        self.assertEqual(result["9n_predictor"], "10.0.0.5")
        self.assertEqual(result["9n_remoteps"], "10.0.0.6")

    def test_comparison_multi_host_predictor_image_not_degraded(self):
        """对照多机无 deployment.instances：predictor device_ids 从
        comparison.{role}.device_ids 透传，不误降级 CPU 镜像。

        场景：base/stage 异机（NPU 机器），无 deployment.instances；
        svc_with_devices 为空，但 svc 条目 device_ids 有值 → 有设备，
        predictor 使用 NPU 镜像而非误降级 cpu_image_name。
        """
        config = {
            "hardware_type": "npu",
            "port": 8010,
            "comparison": {
                "enabled": True,
                "remoteps_mode": "shared",
                "base": {"host": "10.0.0.1", "device_ids": 0,
                         "model_path": "/mnt/cfs/base_ps"},
                "stage": {"host": "10.0.0.2", "device_ids": 1,
                          "model_path": "/mnt/cfs/stage_ps"},
            },
        }
        services = ctr.get_allinone_services(config, defaults=self.MOCK_DEFAULTS)
        by_name = {s["name"]: s for s in services}
        # device_ids 透传 → 不降级 CPU，使用 NPU 镜像
        self.assertEqual(
            by_name["9n_predictor-base"]["image_name"], "pred-npu-img",
        )
        self.assertEqual(
            by_name["9n_predictor-stage"]["image_name"], "pred-npu-img",
        )
        self.assertEqual(by_name["9n_predictor-base"]["hw_type"], "npu")
        self.assertEqual(by_name["9n_predictor-stage"]["hw_type"], "npu")


class ResolveJimdbParamsTests(unittest.TestCase):
    """jimdb 版本指针参数解析辅助函数测试。"""

    def test_resolve_jimdb_gflags_from_predictor(self):
        config = {"9n_predictor_extensiable_param": {
            "gflags": {"jimdb_space_id": "15181",
                       "jimdb_token": "2855592146199021307"},
        }}
        space, token, cfs_url = ctr._resolve_jimdb_gflags(config)
        self.assertEqual(space, "15181")
        self.assertEqual(token, "2855592146199021307")
        self.assertIsNone(cfs_url)

    def test_resolve_jimdb_gflags_from_remoteps(self):
        config = {"9n_remoteps_extensiable_param": {
            "gflags": {"jimdb_space_id": "999", "jimdb_token": "tok"},
        }}
        space, token, cfs_url = ctr._resolve_jimdb_gflags(config)
        self.assertEqual(space, "999")
        self.assertEqual(token, "tok")
        self.assertIsNone(cfs_url)

    def test_resolve_jimdb_gflags_with_cfs_url(self):
        """jimdb_cfs_url 配置时一并返回。"""
        config = {"9n_predictor_extensiable_param": {
            "gflags": {"jimdb_space_id": "15181", "jimdb_token": "tok",
                       "jimdb_cfs_url": "cfs.jim.jd.local"},
        }}
        space, token, cfs_url = ctr._resolve_jimdb_gflags(config)
        self.assertEqual(space, "15181")
        self.assertEqual(token, "tok")
        self.assertEqual(cfs_url, "cfs.jim.jd.local")

    def test_resolve_jimdb_gflags_predictor_takes_priority(self):
        config = {
            "9n_predictor_extensiable_param": {
                "gflags": {"jimdb_space_id": "111", "jimdb_token": "t1"},
            },
            "9n_remoteps_extensiable_param": {
                "gflags": {"jimdb_space_id": "222", "jimdb_token": "t2"},
            },
        }
        space, token, cfs_url = ctr._resolve_jimdb_gflags(config)
        self.assertEqual(space, "111")
        self.assertIsNone(cfs_url)

    def test_resolve_jimdb_gflags_none_when_unconfigured(self):
        self.assertEqual(ctr._resolve_jimdb_gflags({}), (None, None, None))

    def test_resolve_jimdb_gflags_partial_token_returns_none(self):
        """space_id 有但 token 缺失时返回 (None, None, None)（不传半截参数）。"""
        config = {"9n_predictor_extensiable_param": {
            "gflags": {"jimdb_space_id": "15181"},
        }}
        self.assertEqual(ctr._resolve_jimdb_gflags(config), (None, None, None))

    def test_resolve_enable_vvm_true(self):
        config = {"9n_predictor_extensiable_param": {
            "gflags": {"enable_vvm": True},
        }}
        self.assertTrue(ctr._resolve_enable_vvm(config))

    def test_resolve_enable_vvm_false_by_default(self):
        self.assertFalse(ctr._resolve_enable_vvm({}))

    def test_resolve_enable_vvm_flat_form(self):
        """扁平形式（非 gflags 分组）也能解析。"""
        config = {"9n_predictor_extensiable_param": {"enable_vvm": True}}
        self.assertTrue(ctr._resolve_enable_vvm(config))

    def test_resolve_business_domain_from_remoteps(self):
        config = {
            "9n_remoteps_extensiable_param": {
                "gflags": {"business_domain": "domain-rps"},
            },
            "9n_predictor_extensiable_param": {
                "gflags": {"business_domain": "domain-pred"},
            },
        }
        self.assertEqual(ctr._resolve_business_domain(config), "domain-rps")

    def test_resolve_business_domain_falls_back_to_predictor(self):
        config = {"9n_predictor_extensiable_param": {
            "gflags": {"business_domain": "domain-pred"},
        }}
        self.assertEqual(ctr._resolve_business_domain(config), "domain-pred")

    def test_resolve_business_domain_defaults_to_simple(self):
        self.assertEqual(ctr._resolve_business_domain({}), "simple")

    def test_resolve_remoteps_shard_count_from_override(self):
        config = {"9n_remoteps_shard_count": 4}
        self.assertEqual(
            ctr._resolve_remoteps_shard_count(config, defaults={}), 4
        )

    def test_resolve_remoteps_shard_count_from_defaults_entry(self):
        defaults = {"allinone_services": [
            {"name": "9n_remoteps", "shard_count": 3},
        ]}
        self.assertEqual(ctr._resolve_remoteps_shard_count({}, defaults), 3)

    def test_resolve_remoteps_shard_count_defaults_to_one(self):
        self.assertEqual(ctr._resolve_remoteps_shard_count({}, {}), 1)


class PrepareJimdbVersionPointerTests(unittest.TestCase):
    """prepare_jimdb_version_pointer 单元测试。"""

    DEFAULTS = {
        "allinone_services": [
            {"name": "9n_predictor", "port": 9010, "optional": False},
            {"name": "9n_remoteps", "port": 9013, "optional": True,
             "enable_key": "enable_remoteps", "shard_count": 1},
        ],
    }

    def _remoteps_vvm_config(self, **overrides):
        """构造部署 remoteps + predictor enable_vvm=true 的标准配置。"""
        config = {
            "enable_remoteps": True,
            "enabled_services": ["9n_predictor", "9n_remoteps"],
            "served_model_name": "unirank-v2-8layer-combo-v6-online",
            "9n_predictor_extensiable_param": {
                "gflags": {"enable_vvm": True, "business_domain": "simple"},
            },
            "9n_remoteps_extensiable_param": {
                "gflags": {"business_domain": "simple"},
            },
        }
        config.update(overrides)
        return config

    def _patch_client(self, set_result=True, get_result="__default__"):
        """patch jimdb_tools.JimdbModelVersionClient，返回 mock 实例。

        get_result 默认 "__default__" 时返回正常 dict；显式传 None
        模拟 key 读不到（区分"未指定"与"显式 None"）。
        """
        patcher = mock.patch(
            "xtask.serv_fmk.ctr_serv.jimdb_tools.JimdbModelVersionClient"
        )
        client_cls = patcher.start()
        instance = client_cls.return_value
        instance.set_model_version.return_value = set_result
        if get_result == "__default__":
            get_result = {"servingVersion": {"majorVersion": {"version": "1"}}}
        instance.get_model_version.return_value = get_result
        self.addCleanup(patcher.stop)
        return instance

    # --- 触发条件 ---

    def test_skip_when_remoteps_not_deployed(self):
        config = {"enable_remoteps": False}
        with mock.patch(
            "xtask.serv_fmk.ctr_serv.jimdb_tools.JimdbModelVersionClient"
        ) as client_cls:
            result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        client_cls.assert_not_called()

    def test_skip_when_vvm_disabled(self):
        config = self._remoteps_vvm_config()
        config["9n_predictor_extensiable_param"]["gflags"]["enable_vvm"] = False
        with mock.patch(
            "xtask.serv_fmk.ctr_serv.jimdb_tools.JimdbModelVersionClient"
        ) as client_cls:
            result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        client_cls.assert_not_called()

    # --- 参数解析与写入 ---

    def test_writes_with_resolved_params(self):
        config = self._remoteps_vvm_config(model_version="2")
        config["9n_remoteps_shard_count"] = 2
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        # key = business_domain:model_id
        instance.set_model_version.assert_called_once_with(
            "simple:unirank-v2-8layer-combo-v6-online",
            "2", shard_num=2,
        )

    def test_defaults_version_one_shard_one(self):
        config = self._remoteps_vvm_config()
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        instance.set_model_version.assert_called_once_with(
            "simple:unirank-v2-8layer-combo-v6-online",
            "1", shard_num=1,
        )

    # --- 版本目录自动探测 ---

    def test_detect_version_dir_returns_max_digit(self):
        """_detect_version_dir 扫描纯数字子目录取数值最大者。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = tmp.name
        os.makedirs(os.path.join(root, "1"))
        os.makedirs(os.path.join(root, "20261025123225299"))
        # 非数字目录与文件应被忽略
        os.makedirs(os.path.join(root, "update_version"))
        open(os.path.join(root, "update_version.json"), "w").close()
        result = ctr._detect_version_dir(root)
        self.assertEqual(result, "20261025123225299")

    def test_detect_version_dir_no_digit_dirs(self):
        """无纯数字子目录（仅文件/非数字目录）→ None。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = tmp.name
        os.makedirs(os.path.join(root, "update_version"))
        open(os.path.join(root, "update_version.json"), "w").close()
        self.assertIsNone(ctr._detect_version_dir(root))

    def test_detect_version_dir_not_accessible(self):
        """model_path 为空 / None / 不存在 → None。"""
        self.assertIsNone(ctr._detect_version_dir(""))
        self.assertIsNone(ctr._detect_version_dir(None))
        self.assertIsNone(ctr._detect_version_dir("/nonexistent/path/xyz"))

    def test_version_auto_detected_when_no_model_version(self):
        """未配置 model_version 时自动探测 model_path 下版本目录。"""
        config = self._remoteps_vvm_config(model_path="/mnt/cfs/model_ps")
        with mock.patch.object(
            ctr, "_detect_version_dir", return_value="20261025123225299"
        ) as detect:
            instance = self._patch_client()
            result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        detect.assert_called_once_with("/mnt/cfs/model_ps")
        instance.set_model_version.assert_called_once_with(
            "simple:unirank-v2-8layer-combo-v6-online",
            "20261025123225299", shard_num=1,
        )

    def test_model_version_config_overrides_detection(self):
        """model_version 显式配置优先于自动探测（不触发探测）。"""
        config = self._remoteps_vvm_config(
            model_path="/mnt/cfs/model_ps", model_version="42",
        )
        with mock.patch.object(
            ctr, "_detect_version_dir", return_value="20261025123225299"
        ) as detect:
            instance = self._patch_client()
            result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        detect.assert_not_called()
        instance.set_model_version.assert_called_once_with(
            "simple:unirank-v2-8layer-combo-v6-online",
            "42", shard_num=1,
        )

    def test_defaults_version_one_when_detect_fails(self):
        """model_path 不可达且未配置 model_version → 兜底 "1"。"""
        config = self._remoteps_vvm_config(model_path="/nonexistent/path")
        with mock.patch.object(
            ctr, "_detect_version_dir", return_value=None
        ) as detect:
            instance = self._patch_client()
            result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        detect.assert_called_once_with("/nonexistent/path")
        instance.set_model_version.assert_called_once_with(
            "simple:unirank-v2-8layer-combo-v6-online",
            "1", shard_num=1,
        )

    def test_model_id_falls_back_to_model_id_key(self):
        config = self._remoteps_vvm_config(model_id="fallback-id")
        config.pop("served_model_name")
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        call_args = instance.set_model_version.call_args
        self.assertTrue(call_args[0][0].endswith(":fallback-id"))

    def test_model_id_empty_returns_false(self):
        config = self._remoteps_vvm_config()
        config.pop("served_model_name")
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertFalse(result)
        instance.set_model_version.assert_not_called()

    def test_params_from_gflags_override(self):
        config = self._remoteps_vvm_config()
        config["9n_predictor_extensiable_param"]["gflags"].update({
            "jimdb_space_id": "15181",
            "jimdb_token": "2855592146199021307",
        })
        with mock.patch(
            "xtask.serv_fmk.ctr_serv.jimdb_tools.JimdbModelVersionClient"
        ) as client_cls:
            ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        client_cls.assert_called_once_with(
            space_id="15181",
            token="2855592146199021307",
            cfs_url=None,
        )

    def test_params_none_when_no_override(self):
        """无 jimdb_space_id/jimdb_token 覆盖时参数为 None（用预发默认）。"""
        config = self._remoteps_vvm_config()
        with mock.patch(
            "xtask.serv_fmk.ctr_serv.jimdb_tools.JimdbModelVersionClient"
        ) as client_cls:
            ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        client_cls.assert_called_once_with(
            space_id=None, token=None, cfs_url=None
        )

    # --- 写入与验证 ---

    def test_write_success_returns_true(self):
        config = self._remoteps_vvm_config()
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        instance.get_model_version.assert_called_once()

    def test_write_failure_returns_false(self):
        config = self._remoteps_vvm_config()
        instance = self._patch_client(set_result=False)
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertFalse(result)

    def test_verify_failure_returns_false(self):
        """set 成功但 get 返回 None（写入后读不到）→ False。"""
        config = self._remoteps_vvm_config()
        instance = self._patch_client(get_result=None)
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertFalse(result)

    def test_client_closed_after_call(self):
        config = self._remoteps_vvm_config()
        instance = self._patch_client()
        ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        instance.close.assert_called_once()

    def test_client_closed_on_write_failure(self):
        """写入失败时 finally 仍关闭连接。"""
        config = self._remoteps_vvm_config()
        instance = self._patch_client(set_result=False)
        ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        instance.close.assert_called_once()

    # --- 扁平形式 extensiable_param ---

    def test_flat_extensiable_param_form(self):
        """非分组形式的 extensiable_param（扁平键值）也能解析。"""
        config = self._remoteps_vvm_config()
        config["9n_predictor_extensiable_param"] = {
            "enable_vvm": True, "business_domain": "flat-domain",
        }
        config["9n_remoteps_extensiable_param"] = {}
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        call_args = instance.set_model_version.call_args
        self.assertTrue(call_args[0][0].startswith("flat-domain:"))


class ComparisonConfigTests(unittest.TestCase):
    """_get_comparison_config / _resolve_comparison_remoteps_mode 单元测试。"""

    def test_enabled_true_returns_config(self):
        cfg = {"enabled": True, "base": {"port": 9010}, "stage": {"port": 9011}}
        enabled, comparison = ctr._get_comparison_config({"comparison": cfg})
        self.assertTrue(enabled)
        self.assertEqual(comparison, cfg)

    def test_enabled_false_when_missing(self):
        enabled, comparison = ctr._get_comparison_config({})
        self.assertFalse(enabled)
        self.assertEqual(comparison, {})

    def test_enabled_false_when_explicit_false(self):
        enabled, comparison = ctr._get_comparison_config(
            {"comparison": {"enabled": False, "base": {}}}
        )
        self.assertFalse(enabled)
        self.assertEqual(comparison["base"], {})

    def test_non_dict_comparison_returns_disabled(self):
        enabled, comparison = ctr._get_comparison_config(
            {"comparison": "yes"}
        )
        self.assertFalse(enabled)
        self.assertEqual(comparison, {})

    def test_comparison_none_returns_disabled(self):
        enabled, comparison = ctr._get_comparison_config(
            {"comparison": None}
        )
        self.assertFalse(enabled)
        self.assertEqual(comparison, {})

    def test_remoteps_mode_defaults_shared(self):
        self.assertEqual(ctr._resolve_comparison_remoteps_mode({}), "shared")
        self.assertEqual(
            ctr._resolve_comparison_remoteps_mode({"remoteps_mode": ""}),
            "shared",
        )

    def test_remoteps_mode_separate(self):
        self.assertEqual(
            ctr._resolve_comparison_remoteps_mode(
                {"remoteps_mode": "separate"}
            ),
            "separate",
        )

    def test_remoteps_mode_case_insensitive(self):
        self.assertEqual(
            ctr._resolve_comparison_remoteps_mode(
                {"remoteps_mode": "SEPARATE"}
            ),
            "separate",
        )
        self.assertEqual(
            ctr._resolve_comparison_remoteps_mode(
                {"remoteps_mode": " Shared "}
            ),
            "shared",
        )

    def test_remoteps_mode_invalid_falls_back_shared(self):
        self.assertEqual(
            ctr._resolve_comparison_remoteps_mode({"remoteps_mode": "hybrid"}),
            "shared",
        )


class ExpandComparisonInstancesTests(unittest.TestCase):
    """_expand_comparison_instances 单元测试。"""

    def _svc(self, **overrides):
        svc = {"name": "9n_predictor", "port": 9010, "shard_count": 4,
               "image_name": "pred-img", "optional": False}
        svc.update(overrides)
        return svc

    def _comparison_cfg(self, **overrides):
        cfg = {
            "enabled": True,
            "base": {"model_path": "/mnt/cfs/base_ps",
                     "jsf_alias": "pred-base-test",
                     "device_ids": 0, "port": 9010},
            "stage": {"model_path": "/mnt/cfs/stage_ps",
                      "jsf_alias": "pred-stage-test",
                      "device_ids": 1, "port": 9011},
        }
        cfg.update(overrides)
        return cfg

    def test_names_get_role_suffix(self):
        result = ctr._expand_comparison_instances(
            self._svc(), self._comparison_cfg()
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["name"], "9n_predictor-base")
        self.assertEqual(result[1]["name"], "9n_predictor-stage")

    def test_instance_role_and_base_name_fields(self):
        result = ctr._expand_comparison_instances(
            self._svc(), self._comparison_cfg()
        )
        self.assertEqual(result[0]["instance_role"], "base")
        self.assertEqual(result[1]["instance_role"], "stage")
        self.assertEqual(result[0]["base_name"], "9n_predictor")
        self.assertEqual(result[1]["base_name"], "9n_predictor")

    def test_port_increments_from_base(self):
        """comparison.{role}.port 未配置时按 base_port + idx 递增。"""
        cfg = self._comparison_cfg()
        del cfg["base"]["port"]
        del cfg["stage"]["port"]
        result = ctr._expand_comparison_instances(self._svc(port=9010), cfg)
        self.assertEqual(result[0]["port"], 9010)  # base_port + 0
        self.assertEqual(result[1]["port"], 9011)  # base_port + 1

    def test_explicit_port_override(self):
        """comparison.{role}.port 显式配置优先于递增。"""
        cfg = self._comparison_cfg()
        cfg["base"]["port"] = 9100
        cfg["stage"]["port"] = 9200
        result = ctr._expand_comparison_instances(self._svc(port=9010), cfg)
        self.assertEqual(result[0]["port"], 9100)
        self.assertEqual(result[1]["port"], 9200)

    def test_role_fields_passthrough(self):
        result = ctr._expand_comparison_instances(
            self._svc(), self._comparison_cfg()
        )
        base, stage = result
        self.assertEqual(base["model_path"], "/mnt/cfs/base_ps")
        self.assertEqual(base["jsf_alias"], "pred-base-test")
        self.assertEqual(base["device_ids"], 0)
        self.assertEqual(stage["model_path"], "/mnt/cfs/stage_ps")
        self.assertEqual(stage["jsf_alias"], "pred-stage-test")
        self.assertEqual(stage["device_ids"], 1)

    def test_forced_single_instance(self):
        """force_single=True（默认，predictor 不支持分片）强制单实例。"""
        result = ctr._expand_comparison_instances(
            self._svc(shard_count=8), self._comparison_cfg()
        )
        for inst in result:
            self.assertEqual(inst["shard_count"], 1)
            self.assertEqual(inst["shard_index"], 0)

    def test_force_single_false_preserves_shard_count(self):
        """force_single=False（remoteps separate 模式）保留原 svc shard_count。"""
        result = ctr._expand_comparison_instances(
            self._svc(shard_count=8), self._comparison_cfg(),
            force_single=False,
        )
        for inst in result:
            self.assertEqual(inst["shard_count"], 8)
            # shard_index 不在此设置，由分片展开循环填充
            self.assertNotIn("shard_index", inst)

    def test_missing_role_config_uses_svc_defaults(self):
        """comparison.{role} 缺失时条目保留原 svc 字段值。"""
        cfg = {"enabled": True, "base": {}, "stage": {}}
        result = ctr._expand_comparison_instances(
            self._svc(model_path="/global/model"), cfg
        )
        for inst in result:
            self.assertEqual(inst["model_path"], "/global/model")
            self.assertEqual(inst["shard_count"], 1)

    def test_none_role_field_not_transferred(self):
        """comparison.{role} 中值为 None 的字段不透传（保留 svc 原值）。"""
        cfg = self._comparison_cfg()
        cfg["base"]["model_path"] = None
        result = ctr._expand_comparison_instances(
            self._svc(model_path="/global/model"), cfg
        )
        self.assertEqual(result[0]["model_path"], "/global/model")


class GetAllinoneServicesComparisonTests(unittest.TestCase):
    """get_allinone_services 对照展开单元测试。"""

    DEFAULT_SERVICES = [
        {"name": "9n_predictor", "port": 9010, "startup_command": "",
         "image_name": "pred-img", "optional": False},
        {"name": "9n_proxy", "port": 9020, "startup_command": "proxy_cmd",
         "image_name": "proxy-img", "optional": False},
        {"name": "9n_remoteps", "port": 9030, "startup_command": "rps_cmd",
         "image_name": "rps-img", "optional": True,
         "enable_key": "enable_remoteps"},
    ]

    def _comparison_cfg(self, remoteps_mode="shared"):
        return {
            "enabled": True,
            "remoteps_mode": remoteps_mode,
            "base": {"model_path": "/mnt/cfs/base_ps",
                     "jsf_alias": "pred-base-test", "device_ids": 0},
            "stage": {"model_path": "/mnt/cfs/stage_ps",
                      "jsf_alias": "pred-stage-test", "device_ids": 1},
        }

    def test_predictor_expands_to_base_stage(self):
        config = {"comparison": self._comparison_cfg()}
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        names = [s["name"] for s in services]
        self.assertIn("9n_predictor-base", names)
        self.assertIn("9n_predictor-stage", names)
        self.assertNotIn("9n_predictor", names)
        # proxy 不受影响
        self.assertIn("9n_proxy", names)

    def test_predictor_instances_carry_role_fields(self):
        config = {"comparison": self._comparison_cfg()}
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        by_name = {s["name"]: s for s in services}
        base = by_name["9n_predictor-base"]
        stage = by_name["9n_predictor-stage"]
        self.assertEqual(base["instance_role"], "base")
        self.assertEqual(stage["instance_role"], "stage")
        self.assertEqual(base["base_name"], "9n_predictor")
        self.assertEqual(base["model_path"], "/mnt/cfs/base_ps")
        self.assertEqual(stage["model_path"], "/mnt/cfs/stage_ps")

    def test_predictor_ports_increment(self):
        config = {"comparison": self._comparison_cfg()}
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        by_name = {s["name"]: s for s in services}
        self.assertEqual(by_name["9n_predictor-base"]["port"], 9010)
        self.assertEqual(by_name["9n_predictor-stage"]["port"], 9011)

    def test_separate_mode_expands_remoteps(self):
        config = {
            "enable_remoteps": True,
            "comparison": self._comparison_cfg(remoteps_mode="separate"),
        }
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        names = [s["name"] for s in services]
        self.assertIn("9n_remoteps-base", names)
        self.assertIn("9n_remoteps-stage", names)
        self.assertNotIn("9n_remoteps", names)

    def test_shared_mode_keeps_remoteps_single(self):
        config = {
            "enable_remoteps": True,
            "comparison": self._comparison_cfg(remoteps_mode="shared"),
        }
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        names = [s["name"] for s in services]
        self.assertIn("9n_remoteps", names)
        self.assertNotIn("9n_remoteps-base", names)
        self.assertNotIn("9n_remoteps-stage", names)

    def test_comparison_instances_skip_shard_expansion(self):
        """predictor 不支持分片，对照实例跳过分片展开。"""
        services_def = copy.deepcopy(self.DEFAULT_SERVICES)
        services_def[0]["shard_count"] = 4
        config = {"comparison": self._comparison_cfg()}
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": services_def}
        )
        by_name = {s["name"]: s for s in services}
        self.assertEqual(by_name["9n_predictor-base"]["shard_count"], 1)
        self.assertEqual(by_name["9n_predictor-stage"]["shard_count"], 1)
        names = [s["name"] for s in services]
        self.assertNotIn("9n_predictor-base-0", names)

    def test_comparison_remoteps_separate_shard_expansion(self):
        """separate 模式 remoteps 对照实例允许分片展开（每角色 N 个分片）。"""
        config = {
            "enable_remoteps": True,
            "9n_remoteps_shard_count": 2,
            "comparison": self._comparison_cfg(remoteps_mode="separate"),
        }
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        by_name = {s["name"]: s for s in services}
        # base/stage 各 2 分片：9n_remoteps-base-0/1, 9n_remoteps-stage-0/1
        for role in ("base", "stage"):
            for idx in range(2):
                name = f"9n_remoteps-{role}-{idx}"
                self.assertIn(name, by_name)
                self.assertEqual(by_name[name]["shard_count"], 2)
                self.assertEqual(by_name[name]["shard_index"], idx)
                self.assertEqual(by_name[name]["instance_role"], role)
                self.assertEqual(by_name[name]["base_name"], "9n_remoteps")
        # predictor 对照实例仍单实例
        self.assertEqual(by_name["9n_predictor-base"]["shard_count"], 1)
        names = [s["name"] for s in services]
        self.assertNotIn("9n_remoteps-base", names)
        self.assertNotIn("9n_remoteps-stage", names)

    def test_comparison_remoteps_separate_port_increment(self):
        """separate 模式 remoteps 多分片端口区间按 shard_count 步长隔离。

        不设 comparison.{role}.port 时，remoteps 端口从 9n_remoteps_port
        起按角色步长（=shard_count）递增：shard_count=2 时
        base 8110-8111 / stage 8112-8113，区间不重叠。
        """
        config = {
            "enable_remoteps": True,
            "9n_remoteps_port": 8110,
            "9n_remoteps_shard_count": 2,
            "comparison": self._comparison_cfg(remoteps_mode="separate"),
        }
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        by_name = {s["name"]: s for s in services}
        # base 区间 8110-8111
        self.assertEqual(by_name["9n_remoteps-base-0"]["port"], 8110)
        self.assertEqual(by_name["9n_remoteps-base-1"]["port"], 8111)
        # stage 区间 8112-8113（步长=shard_count=2，不与 base 重叠）
        self.assertEqual(by_name["9n_remoteps-stage-0"]["port"], 8112)
        self.assertEqual(by_name["9n_remoteps-stage-1"]["port"], 8113)

    def test_comparison_remoteps_separate_explicit_role_port(self):
        """comparison.{role}.port 显式配置为角色端口区间起点（优先级最高）。"""
        config = {
            "enable_remoteps": True,
            "9n_remoteps_shard_count": 2,
            "comparison": self._comparison_cfg(remoteps_mode="separate"),
        }
        # 显式配置角色端口区间起点（同时透传到 predictor，
        # 测试中 predictor 与 remoteps 需在不同主机避免端口冲突）
        config["comparison"]["base"]["port"] = 8110
        config["comparison"]["stage"]["port"] = 8120
        config["9n_remoteps_host"] = "11.0.0.2"
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        by_name = {s["name"]: s for s in services}
        self.assertEqual(by_name["9n_remoteps-base-0"]["port"], 8110)
        self.assertEqual(by_name["9n_remoteps-base-1"]["port"], 8111)
        self.assertEqual(by_name["9n_remoteps-stage-0"]["port"], 8120)
        self.assertEqual(by_name["9n_remoteps-stage-1"]["port"], 8121)

    def test_comparison_remoteps_shared_shard_expansion(self):
        """shared 模式 remoteps 走普通分片展开（无 role 后缀）。"""
        config = {
            "enable_remoteps": True,
            "9n_remoteps_shard_count": 2,
            "comparison": self._comparison_cfg(remoteps_mode="shared"),
        }
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        by_name = {s["name"]: s for s in services}
        # shared 模式 remoteps 不展开对照实例，走普通分片展开
        self.assertIn("9n_remoteps-0", by_name)
        self.assertIn("9n_remoteps-1", by_name)
        self.assertEqual(by_name["9n_remoteps-0"]["shard_count"], 2)
        self.assertEqual(by_name["9n_remoteps-0"]["shard_index"], 0)
        self.assertEqual(by_name["9n_remoteps-1"]["shard_index"], 1)
        self.assertNotIn("instance_role", by_name["9n_remoteps-0"])
        names = [s["name"] for s in services]
        self.assertNotIn("9n_remoteps", names)
        self.assertNotIn("9n_remoteps-base-0", names)

    def test_comparison_disabled_no_expansion(self):
        config = {"comparison": {"enabled": False}}
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        names = [s["name"] for s in services]
        self.assertIn("9n_predictor", names)
        self.assertNotIn("9n_predictor-base", names)

    def _anonymous_cfg(self, **stage_overrides):
        stage = {
            "model_path": "/mnt/cfs/stage_ps",
            "jsf_alias": "pred-stage-test",
            "device_ids": 1,
            "port": 9011,
        }
        stage.update(stage_overrides)
        return {"enabled": False, "stage": stage}

    def test_anonymous_mode_stage_only_instance(self):
        """enabled=false + stage 配置 → 只展开 stage 匿名实例（不带后缀）。"""
        config = {"comparison": self._anonymous_cfg()}
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        by_name = {s["name"]: s for s in services}
        # 实例名不带 -stage 后缀（对外普通单实例）
        self.assertIn("9n_predictor", by_name)
        self.assertNotIn("9n_predictor-stage", by_name)
        self.assertNotIn("9n_predictor-base", by_name)
        pred = by_name["9n_predictor"]
        self.assertEqual(pred["instance_role"], "stage")
        self.assertTrue(pred["role_anonymous"])
        self.assertEqual(pred["base_name"], "9n_predictor")

    def test_anonymous_mode_stage_fields_transparent(self):
        """匿名模式 comparison.stage 字段透传到 svc 条目。"""
        config = {
            "comparison": self._anonymous_cfg(
                model_version="20261101", business_domain="stage-domain",
            ),
        }
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        pred = {s["name"]: s for s in services}["9n_predictor"]
        self.assertEqual(pred["model_path"], "/mnt/cfs/stage_ps")
        self.assertEqual(pred["jsf_alias"], "pred-stage-test")
        self.assertEqual(pred["device_ids"], 1)
        self.assertEqual(pred["port"], 9011)
        self.assertEqual(pred["model_version"], "20261101")
        self.assertEqual(pred["business_domain"], "stage-domain")

    def test_anonymous_mode_remoteps_not_expanded(self):
        """匿名模式 remoteps 保持单实例（即使 remoteps_mode=separate）。"""
        config = {
            "enable_remoteps": True,
            "comparison": self._anonymous_cfg(),
        }
        config["comparison"]["remoteps_mode"] = "separate"
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": self.DEFAULT_SERVICES}
        )
        names = [s["name"] for s in services]
        self.assertIn("9n_remoteps", names)
        self.assertNotIn("9n_remoteps-base", names)
        self.assertNotIn("9n_remoteps-stage", names)

    def test_anonymous_mode_forced_single_instance(self):
        """匿名实例强制单实例（shard_count 强制 1，跳过分片展开）。"""
        services_def = copy.deepcopy(self.DEFAULT_SERVICES)
        services_def[0]["shard_count"] = 4
        config = {"comparison": self._anonymous_cfg()}
        services = ctr.get_allinone_services(
            config, defaults={"allinone_services": services_def}
        )
        pred = {s["name"]: s for s in services}["9n_predictor"]
        self.assertEqual(pred["shard_count"], 1)
        self.assertEqual(pred["shard_index"], 0)
        names = [s["name"] for s in services]
        self.assertNotIn("9n_predictor-0", names)


class BuildScriptParamsComparisonTests(unittest.TestCase):
    """_build_script_params 对照实例（svc.instance_role）覆盖单元测试。"""

    def _config(self, **overrides):
        config = {
            "hardware_type": "gpu",
            "port": 9010,
            "model_path": "/mnt/models/global",
            "served_model_name": "global-model",
            "device_ids": [0],
        }
        config.update(overrides)
        return config

    def _svc(self, role="base", **overrides):
        svc = {
            "name": f"9n_predictor-{role}",
            "base_name": "9n_predictor",
            "instance_role": role,
            "port": 9010,
            "model_path": f"/mnt/cfs/{role}_ps",
            "model_id": f"{role}-model-id",
            "device_ids": 1 if role == "stage" else 0,
            "jsf_alias": f"pred-{role}-test",
        }
        svc.update(overrides)
        return svc

    def test_instance_role_overrides_model_path(self):
        params = ctr._build_script_params(self._config(), svc=self._svc("base"))
        self.assertEqual(params["MODEL_PATH"], "/mnt/cfs/base_ps")
        params = ctr._build_script_params(
            self._config(), svc=self._svc("stage")
        )
        self.assertEqual(params["MODEL_PATH"], "/mnt/cfs/stage_ps")

    def test_instance_role_overrides_model_id(self):
        params = ctr._build_script_params(
            self._config(), svc=self._svc("stage")
        )
        self.assertEqual(params["MODEL_ID"], "stage-model-id")

    def test_instance_role_overrides_device_ids(self):
        params = ctr._build_script_params(
            self._config(), svc=self._svc("stage")
        )
        self.assertEqual(params["VISIBLE_DEVICES"], "1")

    def test_instance_role_overrides_port(self):
        svc = self._svc("stage", port=9099)
        params = ctr._build_script_params(self._config(), svc=svc)
        self.assertEqual(params["PORT"], 9099)

    def test_runtime_dir_isolated_by_role(self):
        params = ctr._build_script_params(
            self._config(), svc=self._svc("base")
        )
        self.assertEqual(params["RUNTIME_DIR"], "./9n_predictor-base")
        params = ctr._build_script_params(
            self._config(), svc=self._svc("stage")
        )
        self.assertEqual(params["RUNTIME_DIR"], "./9n_predictor-stage")

    def test_jsf_alias_from_svc(self):
        params = ctr._build_script_params(
            self._config(), svc=self._svc("base")
        )
        self.assertEqual(params["JSF_ALIAS"], "pred-base-test")

    def test_jsf_alias_fallback_to_config(self):
        """svc 未配 jsf_alias 时回退 task YAML 顶层。"""
        svc = self._svc("base")
        svc.pop("jsf_alias")
        config = self._config(jsf_alias="config-level-alias-test")
        params = ctr._build_script_params(config, svc=svc)
        self.assertEqual(params["JSF_ALIAS"], "config-level-alias-test")

    def test_jsf_alias_fallback_to_default(self):
        """svc 与 config 均未配 jsf_alias 时用硬编码默认值。"""
        svc = self._svc("base")
        svc.pop("jsf_alias")
        params = ctr._build_script_params(self._config(), svc=svc)
        self.assertEqual(
            params["JSF_ALIAS"],
            "pred-fundscale-unirank-ht-8layer-v6-2-test",
        )

    def test_svc_none_backward_compat(self):
        """svc=None 时从 config 顶层读取（向后兼容）。"""
        params = ctr._build_script_params(self._config())
        self.assertEqual(params["MODEL_PATH"], "/mnt/models/global")
        self.assertEqual(params["MODEL_ID"], "global-model")
        self.assertEqual(params["PORT"], 9010)
        self.assertEqual(params["RUNTIME_DIR"], "./9n_predictor")

    def test_svc_without_role_backward_compat(self):
        """svc 无 instance_role 时按非对照路径处理。"""
        svc = {"name": "9n_predictor", "port": 9010}
        params = ctr._build_script_params(self._config(), svc=svc)
        self.assertEqual(params["MODEL_PATH"], "/mnt/models/global")
        self.assertEqual(params["RUNTIME_DIR"], "./9n_predictor")


class BuildServiceScriptParamsComparisonTests(unittest.TestCase):
    """_build_service_script_params remoteps 对照实例单元测试。"""

    def _svc(self, role="base", **overrides):
        svc = {
            "name": f"9n_remoteps-{role}",
            "base_name": "9n_remoteps",
            "instance_role": role,
            "port": 8010,
            "shard_index": 0,
            "shard_count": 1,
        }
        svc.update(overrides)
        return svc

    def _config(self, **overrides):
        config = {
            "served_model_name": "global-model",
            "model_path": "/mnt/models/global",
            "9n_remoteps_extensiable_param": {
                "ps_jsf_prefix": "comp-ps-test",
            },
        }
        config.update(overrides)
        return config

    def test_remoteps_comparison_model_id_from_svc(self):
        svc = self._svc("base", model_id="base-model-id")
        params = ctr._build_service_script_params(
            self._config(), svc, defaults={}
        )
        self.assertEqual(params["MODEL_ID"], "base-model-id")

    def test_remoteps_comparison_model_path_from_svc(self):
        svc = self._svc("stage", model_path="/mnt/cfs/stage_ps")
        params = ctr._build_service_script_params(
            self._config(), svc, defaults={}
        )
        self.assertEqual(params["MODEL_PATH"], "/mnt/cfs/stage_ps")

    def test_remoteps_comparison_model_path_fallback(self):
        """svc 未配 model_path 时回退 config 顶层。"""
        svc = self._svc("base")
        params = ctr._build_service_script_params(
            self._config(), svc, defaults={}
        )
        self.assertEqual(params["MODEL_PATH"], "/mnt/models/global")

    def test_remoteps_ps_jsf_prefix_role_suffix(self):
        """对照实例 PS_JSF_PREFIX 追加 -{role} 后缀。"""
        params = ctr._build_service_script_params(
            self._config(), self._svc("base"), defaults={}
        )
        self.assertEqual(params["PS_JSF_PREFIX"], "comp-ps-test-base")
        params = ctr._build_service_script_params(
            self._config(), self._svc("stage"), defaults={}
        )
        self.assertEqual(params["PS_JSF_PREFIX"], "comp-ps-test-stage")

    def test_remoteps_non_comparison_no_role_suffix(self):
        """非对照 remoteps 实例 PS_JSF_PREFIX 不追加 role 后缀。"""
        svc = {"name": "9n_remoteps", "base_name": "9n_remoteps",
               "port": 8010, "shard_index": 0, "shard_count": 1}
        params = ctr._build_service_script_params(
            self._config(), svc, defaults={}
        )
        self.assertEqual(params["PS_JSF_PREFIX"], "comp-ps-test")

    def test_runtime_dir_name_comparison_single_shard(self):
        """对照实例单分片 RUNTIME_DIR_NAME 用实例名（9n_remoteps-{role}）。"""
        params = ctr._build_service_script_params(
            self._config(), self._svc("base"), defaults={}
        )
        self.assertEqual(params["RUNTIME_DIR_NAME"], "9n_remoteps-base")
        params = ctr._build_service_script_params(
            self._config(), self._svc("stage"), defaults={}
        )
        self.assertEqual(params["RUNTIME_DIR_NAME"], "9n_remoteps-stage")

    def test_runtime_dir_name_comparison_multi_shard(self):
        """对照实例多分片 RUNTIME_DIR_NAME 用展开后实例名（含 -{idx}）。"""
        svc = self._svc("base", name="9n_remoteps-base-0",
                        shard_index=0, shard_count=2)
        params = ctr._build_service_script_params(
            self._config(), svc, defaults={}
        )
        self.assertEqual(params["RUNTIME_DIR_NAME"], "9n_remoteps-base-0")
        svc = self._svc("stage", name="9n_remoteps-stage-1",
                        shard_index=1, shard_count=2)
        params = ctr._build_service_script_params(
            self._config(), svc, defaults={}
        )
        self.assertEqual(params["RUNTIME_DIR_NAME"], "9n_remoteps-stage-1")

    def test_runtime_dir_name_non_comparison(self):
        """非对照 remoteps RUNTIME_DIR_NAME 为 9n_remoteps-{SHARD_INDEX}。"""
        svc = {"name": "9n_remoteps", "base_name": "9n_remoteps",
               "port": 8010, "shard_index": 0, "shard_count": 1}
        params = ctr._build_service_script_params(
            self._config(), svc, defaults={}
        )
        self.assertEqual(params["RUNTIME_DIR_NAME"], "9n_remoteps-0")
        svc = {"name": "9n_remoteps", "base_name": "9n_remoteps",
               "port": 8010, "shard_index": 3, "shard_count": 4}
        params = ctr._build_service_script_params(
            self._config(), svc, defaults={}
        )
        self.assertEqual(params["RUNTIME_DIR_NAME"], "9n_remoteps-3")


class GenerateCtrScriptComparisonTests(unittest.TestCase):
    """generate_ctr_script 对照实例 separate/shared 模式单元测试。"""

    def _config(self, comparison=None):
        config = {
            "hardware_type": "gpu",
            "port": 9010,
            "model_path": "/mnt/models/ctr",
            "served_model_name": "ctr-model",
            "device_ids": [0],
            "9n_remoteps_extensiable_param": {
                "ps_jsf_prefix": "comp-ps-test",
            },
        }
        if comparison is not None:
            config["comparison"] = comparison
        return config

    def _svc(self, role):
        return {
            "name": f"9n_predictor-{role}",
            "base_name": "9n_predictor",
            "instance_role": role,
            "port": 9010 if role == "base" else 9011,
            "model_path": f"/mnt/cfs/{role}_ps",
            "jsf_alias": f"pred-{role}-test",
            "device_ids": 0 if role == "base" else 1,
        }

    def _generate(self, config, svc, tmp):
        with mock.patch.object(
            container_manager, "path_mapping_in_container",
            side_effect=lambda p: p,
        ), mock.patch.object(
            ctr, "_is_remoteps_deployed", return_value=True,
        ):
            return ctr.generate_ctr_script(
                config, tmp,
                output_file=f"start_ctr_{svc['name']}.sh",
                svc=svc,
            )

    def test_separate_mode_ps_jsf_prefix_role_derived(self):
        """separate 模式 dict.conf ps_jsf_prefix 按 -{role} 派生。"""
        comparison = {
            "enabled": True,
            "remoteps_mode": "separate",
            "base": {}, "stage": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(self._config(comparison), self._svc("base"), tmp)
            content = (
                Path(tmp) / "start_ctr_9n_predictor-base.sh"
            ).read_text(encoding="utf-8")
            self.assertIn('"ps_jsf_prefix": "comp-ps-test-base"', content)

            self._generate(self._config(comparison), self._svc("stage"), tmp)
            content = (
                Path(tmp) / "start_ctr_9n_predictor-stage.sh"
            ).read_text(encoding="utf-8")
            self.assertIn('"ps_jsf_prefix": "comp-ps-test-stage"', content)

    def test_shared_mode_ps_jsf_prefix_not_derived(self):
        """shared 模式 dict.conf ps_jsf_prefix 不按 role 派生。"""
        comparison = {
            "enabled": True,
            "remoteps_mode": "shared",
            "base": {}, "stage": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(self._config(comparison), self._svc("base"), tmp)
            content = (
                Path(tmp) / "start_ctr_9n_predictor-base.sh"
            ).read_text(encoding="utf-8")
            self.assertIn('"ps_jsf_prefix": "comp-ps-test"', content)
            self.assertNotIn("comp-ps-test-base", content)

    def test_separate_mode_business_domain_no_derivation(self):
        """separate 模式角色级 extensiable_param 的 business_domain 不派生 -{role}。

        角色级 extensiable_param 完全独立（不回退全局
        9n_predictor_extensiable_param），business_domain 须通过
        comparison.{role}.extensiable_param.gflags.business_domain
        显式配置；不自动派生后缀，保留配置原值（与非对照行为一致）。
        """
        comparison = {
            "enabled": True,
            "remoteps_mode": "separate",
            "base": {
                "extensiable_param": {
                    "gflags": {"business_domain": "simple"},
                },
            },
            "stage": {
                "extensiable_param": {
                    "gflags": {"business_domain": "simple"},
                },
            },
        }
        config = self._config(comparison)
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(config, self._svc("base"), tmp)
            content = (
                Path(tmp) / "start_ctr_9n_predictor-base.sh"
            ).read_text(encoding="utf-8")
            self.assertIn("--business_domain=simple", content)
            self.assertNotIn("--business_domain=simple-base", content)

            self._generate(config, self._svc("stage"), tmp)
            content = (
                Path(tmp) / "start_ctr_9n_predictor-stage.sh"
            ).read_text(encoding="utf-8")
            self.assertIn("--business_domain=simple", content)
            self.assertNotIn("--business_domain=simple-stage", content)

    def test_separate_mode_business_domain_explicit_override(self):
        """separate 模式 comparison.{role}.business_domain 顶层字段优先。

        comparison.{role}.business_domain 透传到 svc 条目后，
        generate_ctr_script 优先取透传值，覆盖角色级
        extensiable_param.gflags.business_domain，不做 -{role} 派生。
        """
        comparison = {
            "enabled": True,
            "remoteps_mode": "separate",
            "base": {
                "business_domain": "explicit-base-domain",
                "extensiable_param": {
                    "gflags": {"business_domain": "simple"},
                },
            },
            "stage": {},
        }
        config = self._config(comparison)
        with tempfile.TemporaryDirectory() as tmp:
            svc = self._svc("base")
            svc["business_domain"] = "explicit-base-domain"
            self._generate(config, svc, tmp)
            content = (
                Path(tmp) / "start_ctr_9n_predictor-base.sh"
            ).read_text(encoding="utf-8")
            self.assertIn(
                "--business_domain=explicit-base-domain", content
            )
            self.assertNotIn("--business_domain=simple-base", content)

    def test_shared_mode_business_domain_not_derived(self):
        """shared 模式角色级 business_domain 不按 role 派生。"""
        comparison = {
            "enabled": True,
            "remoteps_mode": "shared",
            "base": {
                "extensiable_param": {
                    "gflags": {"business_domain": "simple"},
                },
            },
            "stage": {},
        }
        config = self._config(comparison)
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(config, self._svc("base"), tmp)
            content = (
                Path(tmp) / "start_ctr_9n_predictor-base.sh"
            ).read_text(encoding="utf-8")
            self.assertIn("--business_domain=simple", content)
            self.assertNotIn("--business_domain=simple-base", content)

    def test_output_file_per_instance(self):
        """对照实例生成独立脚本文件（start_ctr_9n_predictor-base.sh）。"""
        comparison = {"enabled": True, "remoteps_mode": "shared",
                      "base": {}, "stage": {}}
        with tempfile.TemporaryDirectory() as tmp:
            name, _ = self._generate(
                self._config(comparison), self._svc("base"), tmp
            )
            self.assertEqual(name, "start_ctr_9n_predictor-base.sh")
            self.assertTrue(
                (Path(tmp) / "start_ctr_9n_predictor-base.sh").exists()
            )

    def _anonymous_svc(self):
        """匿名模式 svc 条目：实例名不带 -stage 后缀。"""
        return {
            "name": "9n_predictor",
            "base_name": "9n_predictor",
            "instance_role": "stage",
            "role_anonymous": True,
            "port": 9011,
            "model_path": "/mnt/cfs/stage_ps",
            "jsf_alias": "pred-stage-test",
            "device_ids": 1,
        }

    def test_anonymous_mode_script_name_no_suffix(self):
        """匿名模式脚本名不带 -stage 后缀（start_ctr_9n_predictor.sh）。"""
        comparison = {
            "enabled": False,
            "stage": {"model_path": "/mnt/cfs/stage_ps"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            name, _ = self._generate(
                self._config(comparison), self._anonymous_svc(), tmp
            )
            self.assertEqual(name, "start_ctr_9n_predictor.sh")
            content = (
                Path(tmp) / "start_ctr_9n_predictor.sh"
            ).read_text(encoding="utf-8")
            # 运行时目录 ./9n_predictor（不带 -stage 后缀）
            self.assertIn('RUNTIME_DIR="./9n_predictor"', content)
            self.assertNotIn('RUNTIME_DIR="./9n_predictor-stage"', content)

    def test_anonymous_mode_extensiable_param_from_stage(self):
        """匿名模式 extensiable_param 从 comparison.stage 读取。"""
        comparison = {
            "enabled": False,
            "stage": {
                "extensiable_param": {
                    "gflags": {"business_domain": "anon-domain"},
                },
            },
        }
        config = self._config(comparison)
        # 全局 extensiable_param 不应被匿名实例读取
        config["9n_predictor_extensiable_param"] = {
            "gflags": {"business_domain": "global-domain"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            self._generate(config, self._anonymous_svc(), tmp)
            content = (
                Path(tmp) / "start_ctr_9n_predictor.sh"
            ).read_text(encoding="utf-8")
            self.assertIn("--business_domain=anon-domain", content)
            self.assertNotIn("--business_domain=global-domain", content)

    def test_role_extensiable_param_no_global_fallback(self):
        """角色级 extensiable_param 完全独立，不回退全局。

        全局配置了 9n_predictor_extensiable_param 但角色未配置
        extensiable_param 时，角色实例不继承全局值（空参数）。
        """
        comparison = {
            "enabled": True,
            "remoteps_mode": "shared",
            "base": {}, "stage": {},
        }
        config = self._config(comparison)
        config["9n_predictor_extensiable_param"] = {
            "gflags": {"business_domain": "global-domain"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            _, content = self._generate(
                config, self._svc("base"), tmp
            )
            # 角色未配置 extensiable_param → 不继承全局 business_domain
            self.assertNotIn("--business_domain=global-domain", content)

    def _generate_remoteps(self, config, svc, tmp):
        """生成 remoteps 模板脚本（对照实例）。"""
        params = ctr._build_service_script_params(
            config, svc, defaults={}, output_file_path=tmp
        )
        with mock.patch.object(
            container_manager, "path_mapping_in_container",
            side_effect=lambda p: p,
        ):
            return ctr.generate_ctr_script(
                config, tmp,
                output_file=f"start_ctr_{svc['name']}.sh",
                template_name="ctr_remoteps_template.sh",
                params=params,
                extensiable_param={},
            )

    def _remoteps_svc(self, role, name=None, shard_index=0, shard_count=1):
        return {
            "name": name or f"9n_remoteps-{role}",
            "base_name": "9n_remoteps",
            "instance_role": role,
            "port": 8110,
            "shard_index": shard_index,
            "shard_count": shard_count,
        }

    def test_remoteps_comparison_runtime_dir_role_isolated(self):
        """对照实例 RUNTIME_DIR 按 role 隔离（9n_remoteps-base / -stage）。"""
        comparison = {
            "enabled": True,
            "remoteps_mode": "separate",
            "base": {}, "stage": {},
        }
        config = self._config(comparison)
        with tempfile.TemporaryDirectory() as tmp:
            self._generate_remoteps(
                config, self._remoteps_svc("base"), tmp
            )
            content = (
                Path(tmp) / "start_ctr_9n_remoteps-base.sh"
            ).read_text(encoding="utf-8")
            self.assertIn('RUNTIME_DIR="./9n_remoteps-base"', content)
            self.assertNotIn('RUNTIME_DIR="./9n_remoteps-0"', content)

            self._generate_remoteps(
                config, self._remoteps_svc("stage"), tmp
            )
            content = (
                Path(tmp) / "start_ctr_9n_remoteps-stage.sh"
            ).read_text(encoding="utf-8")
            self.assertIn('RUNTIME_DIR="./9n_remoteps-stage"', content)

    def test_remoteps_comparison_multi_shard_runtime_dir(self):
        """对照实例多分片 RUNTIME_DIR 含 role+idx（9n_remoteps-base-0）。"""
        comparison = {
            "enabled": True,
            "remoteps_mode": "separate",
            "base": {}, "stage": {},
        }
        config = self._config(comparison)
        with tempfile.TemporaryDirectory() as tmp:
            self._generate_remoteps(
                config,
                self._remoteps_svc(
                    "base", name="9n_remoteps-base-0",
                    shard_index=0, shard_count=2,
                ),
                tmp,
            )
            content = (
                Path(tmp) / "start_ctr_9n_remoteps-base-0.sh"
            ).read_text(encoding="utf-8")
            self.assertIn('RUNTIME_DIR="./9n_remoteps-base-0"', content)
            # 不与 stage-0 冲突
            self.assertNotIn('RUNTIME_DIR="./9n_remoteps-0"', content)

            self._generate_remoteps(
                config,
                self._remoteps_svc(
                    "stage", name="9n_remoteps-stage-0",
                    shard_index=0, shard_count=2,
                ),
                tmp,
            )
            content = (
                Path(tmp) / "start_ctr_9n_remoteps-stage-0.sh"
            ).read_text(encoding="utf-8")
            self.assertIn('RUNTIME_DIR="./9n_remoteps-stage-0"', content)


class PrepareJimdbVersionPointerComparisonTests(unittest.TestCase):
    """prepare_jimdb_version_pointer 对照部署（separate/shared）单元测试。"""

    DEFAULTS = {
        "allinone_services": [
            {"name": "9n_predictor", "port": 9010, "optional": False},
            {"name": "9n_remoteps", "port": 9013, "optional": True,
             "enable_key": "enable_remoteps", "shard_count": 1},
        ],
    }

    MODEL_ID = "unirank-v2-8layer-combo-v6-online"

    def _remoteps_vvm_config(self, **overrides):
        config = {
            "enable_remoteps": True,
            "enabled_services": ["9n_predictor", "9n_remoteps"],
            "served_model_name": self.MODEL_ID,
            "9n_predictor_extensiable_param": {
                "gflags": {"enable_vvm": True, "business_domain": "simple"},
            },
            "9n_remoteps_extensiable_param": {
                "gflags": {"business_domain": "simple"},
            },
        }
        config.update(overrides)
        return config

    def _patch_client(self, set_result=True, get_result="__default__"):
        patcher = mock.patch(
            "xtask.serv_fmk.ctr_serv.jimdb_tools.JimdbModelVersionClient"
        )
        client_cls = patcher.start()
        instance = client_cls.return_value
        instance.set_model_version.return_value = set_result
        if get_result == "__default__":
            get_result = {
                "servingVersion": {"majorVersion": {"version": "1"}}
            }
        instance.get_model_version.return_value = get_result
        self.addCleanup(patcher.stop)
        return instance

    def test_separate_writes_two_pointers(self):
        """separate 模式写两个指针，key 按 comparison.{role}.business_domain 显式区分。"""
        config = self._remoteps_vvm_config(
            comparison={
                "enabled": True,
                "remoteps_mode": "separate",
                "base": {"model_version": "100",
                         "business_domain": "base-domain"},
                "stage": {"model_version": "200",
                          "business_domain": "stage-domain"},
            },
        )
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        calls = instance.set_model_version.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[0],
            mock.call(f"base-domain:{self.MODEL_ID}", "100", shard_num=1),
        )
        self.assertEqual(
            calls[1],
            mock.call(f"stage-domain:{self.MODEL_ID}", "200", shard_num=1),
        )

    def test_separate_business_domain_required(self):
        """separate 模式 comparison.{role}.business_domain 未配置时报错。

        business_domain 不回退全局值，必须显式配置；
        base 未配置时立即返回 False，不写任何指针。
        """
        config = self._remoteps_vvm_config(
            comparison={
                "enabled": True,
                "remoteps_mode": "separate",
                "base": {"model_version": "100"},
                "stage": {"model_version": "200",
                          "business_domain": "stage-domain"},
            },
        )
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertFalse(result)
        # base 未配置 → 报错中止，不写任何指针
        self.assertEqual(instance.set_model_version.call_count, 0)

    def test_separate_uses_role_model_path(self):
        """separate 模式 version_dir 从 comparison.{role}.model_path 探测。"""
        config = self._remoteps_vvm_config(
            comparison={
                "enabled": True,
                "remoteps_mode": "separate",
                "base": {"model_path": "/mnt/cfs/base_ps",
                         "business_domain": "base-domain"},
                "stage": {"model_path": "/mnt/cfs/stage_ps",
                          "business_domain": "stage-domain"},
            },
        )
        version_map = {"base_ps": "v100", "stage_ps": "v200"}

        def fake_detect(path):
            return version_map.get(path.rstrip("/").split("/")[-1])

        with mock.patch.object(ctr, "_detect_version_dir", side_effect=fake_detect):
            instance = self._patch_client()
            result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        calls = instance.set_model_version.call_args_list
        self.assertEqual(calls[0][0][1], "v100")
        self.assertEqual(calls[1][0][1], "v200")

    def test_separate_role_model_path_fallback(self):
        """comparison.{role}.model_path 缺失时回退 config 顶层。"""
        config = self._remoteps_vvm_config(
            model_path="/mnt/cfs/global_ps",
            comparison={
                "enabled": True,
                "remoteps_mode": "separate",
                "base": {"business_domain": "base-domain"},
                "stage": {"model_path": "/mnt/cfs/stage_ps",
                          "model_version": "200",
                          "business_domain": "stage-domain"},
            },
        )
        with mock.patch.object(
            ctr, "_detect_version_dir", return_value="v999"
        ) as detect:
            instance = self._patch_client()
            result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        # base 回退全局 model_path → 探测 v999；stage 显式 model_version=200
        calls = instance.set_model_version.call_args_list
        self.assertEqual(calls[0][0][1], "v999")
        self.assertEqual(calls[1][0][1], "200")
        detect.assert_called_once_with("/mnt/cfs/global_ps")

    def test_separate_first_write_fails(self):
        """separate 模式 base 写入失败时中止，不写 stage。"""
        config = self._remoteps_vvm_config(
            comparison={
                "enabled": True,
                "remoteps_mode": "separate",
                "base": {"model_version": "100",
                         "business_domain": "base-domain"},
                "stage": {"model_version": "200",
                          "business_domain": "stage-domain"},
            },
        )
        instance = self._patch_client(set_result=False)
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertFalse(result)
        self.assertEqual(instance.set_model_version.call_count, 1)

    def test_shared_writes_single_pointer(self):
        """shared 模式写单指针，从 comparison.base 读取（base 为共享
        remoteps 的模型基准），未配置字段回退全局。"""
        config = self._remoteps_vvm_config(
            model_version="42",
            comparison={
                "enabled": True,
                "remoteps_mode": "shared",
                "base": {"model_version": "100"},
                "stage": {"model_version": "200"},
            },
        )
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        # comparison.base.model_version 优先；business_domain 未配置回退全局 simple
        instance.set_model_version.assert_called_once_with(
            f"simple:{self.MODEL_ID}", "100", shard_num=1,
        )

    def test_comparison_disabled_writes_single_pointer(self):
        """comparison.enabled=false 时写单指针。"""
        config = self._remoteps_vvm_config(
            model_version="42",
            comparison={"enabled": False},
        )
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        instance.set_model_version.assert_called_once_with(
            f"simple:{self.MODEL_ID}", "42", shard_num=1,
        )

    def test_anonymous_mode_writes_single_pointer_from_stage(self):
        """匿名模式（enabled=false + stage）写单指针，从 comparison.stage 读取。

        business_domain 从 comparison.stage.extensiable_param.gflags
        解析；model_path/model_version 从 comparison.stage 读取。
        """
        config = self._remoteps_vvm_config(
            comparison={
                "enabled": False,
                "stage": {
                    "model_path": "/mnt/cfs/stage_ps",
                    "model_version": "200",
                    "extensiable_param": {
                        "gflags": {"business_domain": "stage-domain"},
                    },
                },
            },
        )
        instance = self._patch_client()
        result = ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        self.assertTrue(result)
        instance.set_model_version.assert_called_once_with(
            f"stage-domain:{self.MODEL_ID}", "200", shard_num=1,
        )

    def test_separate_client_closed(self):
        """separate 模式写入后连接关闭。"""
        config = self._remoteps_vvm_config(
            comparison={
                "enabled": True,
                "remoteps_mode": "separate",
                "base": {"model_version": "100"},
                "stage": {"model_version": "200"},
            },
        )
        instance = self._patch_client()
        ctr.prepare_jimdb_version_pointer(config, self.DEFAULTS)
        instance.close.assert_called_once()


class GenerateCtrServCommandsComparisonTests(unittest.TestCase):
    """generate_ctr_serv_commands 对照部署 host 解析单元测试。

    对照实例 host 优先取 svc.host（comparison.{role}.host 透传），
    未配置时回退 deployment.instances 的 base_name → host 映射。
    """

    MOCK_DEFAULTS = {
        "gpu_image_name": "pred-gpu-img",
        "cpu_image_name": "pred-cpu-img",
        "npu_image_name": "pred-npu-img",
        "allinone_services": [
            {"name": "9n_predictor", "port": 9010,
             "home": "/workspace/9n-predictor",
             "startup_command": "run_predictor", "image_name": "",
             "gpus": "all", "shm_size": "8g", "optional": False},
            {"name": "9n_remoteps", "port": 9013,
             "home": "/workspace/9n_remoteps",
             "startup_command": "run_remoteps", "image_name": "",
             "gpus": "", "shm_size": "4g", "optional": True,
             "enable_key": "enable_remoteps"},
        ],
    }

    def _comparison_cfg(self, base_host=None, stage_host=None):
        base = {"model_path": "/mnt/cfs/base_ps", "device_ids": 0}
        stage = {"model_path": "/mnt/cfs/stage_ps", "device_ids": 1}
        if base_host:
            base["host"] = base_host
        if stage_host:
            stage["host"] = stage_host
        return {
            "enabled": True,
            "remoteps_mode": "shared",
            "base": base,
            "stage": stage,
        }

    def _generate(self, task_config):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                return ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )

    def test_comparison_host_from_svc_entry(self):
        """comparison.{role}.host 透传到命令 host，base/stage 可不同主机。"""
        task_config = {
            "comparison": self._comparison_cfg(
                base_host="10.0.0.1", stage_host="10.0.0.2"
            ),
        }
        commands = self._generate(task_config)
        by_name = {c["name"]: c for c in commands}
        self.assertEqual(by_name["9n_predictor-base"]["host"], "10.0.0.1")
        self.assertEqual(by_name["9n_predictor-stage"]["host"], "10.0.0.2")

    def test_comparison_host_fallback_to_deployment_instances(self):
        """comparison.{role}.host 未配置时回退 deployment.instances 映射。"""
        task_config = {
            "comparison": self._comparison_cfg(),
            "deployment": {
                "instances": [
                    {"host": "10.0.0.5", "role": "predictor"},
                ],
            },
        }
        commands = self._generate(task_config)
        by_name = {c["name"]: c for c in commands}
        # base/stage 未配置 host → 回退 base_name 映射，两实例同主机
        self.assertEqual(by_name["9n_predictor-base"]["host"], "10.0.0.5")
        self.assertEqual(by_name["9n_predictor-stage"]["host"], "10.0.0.5")

    def test_comparison_svc_host_beats_deployment_instances(self):
        """svc.host（comparison.{role}.host）优先于 deployment.instances。"""
        task_config = {
            "comparison": self._comparison_cfg(
                base_host="10.0.0.1", stage_host="10.0.0.2"
            ),
            "deployment": {
                "instances": [
                    {"host": "10.0.0.99", "role": "predictor"},
                ],
            },
        }
        commands = self._generate(task_config)
        by_name = {c["name"]: c for c in commands}
        self.assertEqual(by_name["9n_predictor-base"]["host"], "10.0.0.1")
        self.assertEqual(by_name["9n_predictor-stage"]["host"], "10.0.0.2")

    def test_comparison_no_host_local(self):
        """未配置任何 host 时命令 host 为空（本地部署）。"""
        task_config = {"comparison": self._comparison_cfg()}
        commands = self._generate(task_config)
        by_name = {c["name"]: c for c in commands}
        self.assertEqual(by_name["9n_predictor-base"]["host"], "")
        self.assertEqual(by_name["9n_predictor-stage"]["host"], "")

    def test_comparison_remoteps_host_from_global_key(self):
        """shared 模式无 deployment.instances：remoteps 命令 host 从
        9n_remoteps_host 全局键解析。

        predictor host 从 comparison.{role}.host 透传；remoteps 在
        shared 模式不展开、无 svc.host，由 9n_remoteps_host 指定主机。
        """
        task_config = {
            "enable_remoteps": True,
            "9n_remoteps_host": "10.0.0.3",
            "comparison": self._comparison_cfg(
                base_host="10.0.0.1", stage_host="10.0.0.2"
            ),
        }
        commands = self._generate(task_config)
        by_name = {c["name"]: c for c in commands}
        self.assertEqual(by_name["9n_predictor-base"]["host"], "10.0.0.1")
        self.assertEqual(by_name["9n_predictor-stage"]["host"], "10.0.0.2")
        # shared 模式 remoteps 单实例，host 从全局键
        self.assertEqual(by_name["9n_remoteps"]["host"], "10.0.0.3")


if __name__ == "__main__":
    unittest.main()