"""CTR 服务模块 (xtask.serv_fmk.ctr_serv) 单元测试。"""
import copy
import json
import os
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

    def test_gpu_compile_mode_when_no_download_url(self):
        """无 download_url 时回退编译模式，predictor_bins_path="output"。"""
        defaults = ctr._load_ctr_config_defaults()
        # 移除 predictor 的 download_url 模拟纯编译模式
        for svc in defaults.get("allinone_services", []):
            svc.pop("download_url", None)
        with mock.patch.object(
            ctr, "_load_ctr_config_defaults", return_value=defaults
        ):
            params = ctr._build_script_params({"hardware_type": "gpu"})
        self.assertEqual(params["PREDICTOR_BINS_PATH"], "output")

    def test_predictor_bins_path_explicit_override(self):
        """task YAML 显式指定 predictor_bins_path 时优先使用。"""
        config = {
            "hardware_type": "gpu",
            "predictor_bins_path": "custom_output",
        }
        params = ctr._build_script_params(config)
        self.assertEqual(params["PREDICTOR_BINS_PATH"], "custom_output")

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
            serving_extensiable_param={"thread_num": 8, "enable_bean": 1}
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
            serving_extensiable_param={"num_threads": 8, "batch_size": 50}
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
            serving_extensiable_param={"log_dir": "/export/Logs"}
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
        """BIN_PATH 基于 ctr_home（9n-predictor 仓库根目录），非 model_path。"""
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                ctr, "_load_ctr_config_defaults", return_value={}
            ):
                ctr.generate_ctr_script(self._task_config(), tmp)
            content = (Path(tmp) / "start_ctr_serv.sh").read_text(
                encoding="utf-8"
            )
            # BIN_PATH 基于 ctr_home + predictor_bins_path（无 gpu_bin 子目录）
            self.assertIn(
                'BIN_PATH="/workspace/9n-predictor/output"',
                content,
            )
            # 运行时文件在当前目录（outputs 任务目录）生成，无独立 serving 目录
            self.assertNotIn("SERVING_DIR", content)
            # 不应基于 model_path
            self.assertNotIn("/mnt/models/ctr/output", content)
            self.assertNotIn('BIN_PATH="./', content)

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
                'BIN_PATH="/opt/9n-predictor/output"',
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
                'BIN_PATH="/data/9n-predictor/output"',
                content,
            )

    def test_gflag_file_uses_relative_path(self):
        """GFLAG_FILE 等路径相对于当前目录（outputs 任务目录，./conf/...）。"""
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
            # GFLAG_FILE 使用 ./conf/ 相对路径（相对于 outputs 任务目录）
            self.assertIn('GFLAG_FILE="./conf/9n_predictor_server.gflags"', content)
            self.assertIn('DICT_CONF_FILE="./conf/dict.conf"', content)
            # 不应 cd 到其他目录，运行时文件就在当前 outputs 目录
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
            self.assertNotIn("9n-predictor/serving", content)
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

    def test_dict_conf_model_path_auto_detection(self):
        """dict.conf 模型路径自动探测：四步 if/elif 探测含 tf_models 直指。"""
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
            # 自动探测逻辑（4 步）：
            # 1. {MODEL_PATH}/tf_models 存在 → model_path 已是版本目录
            self.assertIn(
                'if [ -d "/mnt/models/ctr/tf_models" ]; then',
                content,
            )
            # 2. basename 为 tf_models → 取父目录
            self.assertIn(
                'elif [ "$(basename "/mnt/models/ctr")" = "tf_models" ]; then',
                content,
            )
            self.assertIn(
                'MODEL_DATA_PATH="$(dirname "/mnt/models/ctr")"',
                content,
            )
            # 3. {MODEL_PATH}/{MODEL_ID}/tf_models 存在
            self.assertIn(
                'elif [ -d "/mnt/models/ctr/ctr-model/tf_models" ]; then',
                content,
            )
            # 4. 回退 {MODEL_PATH}/{MODEL_ID}
            self.assertIn(
                'MODEL_DATA_PATH="/mnt/models/ctr/ctr-model"',
                content,
            )
            # 初始默认值为 {MODEL_PATH}
            self.assertIn('MODEL_DATA_PATH="/mnt/models/ctr"', content)
            # dict.conf 含 update_interval:-1（禁止自动更新模型注册）
            self.assertIn('"update_interval": -1', content)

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
            self.assertIn("--jimdb_space_id=0", content)
            self.assertIn("--ps_multi_model=true", content)
            # 单机测试场景 enable_vvm=false（allinone 部署 remoteps 时
            # 可通过 serving_extensiable_param 覆盖为 true）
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
        {"name": "9n_predictor", "port": 9010, "compile": True,
         "startup_command": "", "optional": False},
        {"name": "9n_proxy", "port": 9011, "compile": False,
         "startup_command": "proxy_cmd", "optional": False},
        {"name": "9n_featureserver", "port": 9012, "compile": False,
         "startup_command": "fs_cmd", "optional": False},
        {"name": "9n_remoteps", "port": 9013, "compile": False,
         "startup_command": "rps_cmd", "optional": True,
         "enable_key": "enable_remoteps"},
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
            defaults={"allinone_services": self.DEFAULT_SERVICES},
        )
        self.assertEqual(len(services), 1)
        self.assertEqual(services[0]["name"], "custom_svc")

    def test_empty_services_returns_empty_list(self):
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": []}
        )
        self.assertEqual(services, [])

    def test_shard_count_expands_into_multiple_entries(self):
        """shard_count > 1 时按分片数展开为多个服务条目。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "optional": False},
            {"name": "9n_remoteps", "port": 9013, "optional": False,
             "shard_count": 3,
             "startup_command": "rps --shard={shard_index}"},
        ]
        services = ctr.get_allinone_services(
            {}, defaults={"allinone_services": services_def}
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
            {}, defaults={"allinone_services": services_def}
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
            {}, defaults={"allinone_services": services_def}
        )
        self.assertEqual(
            services[0]["startup_command"], "rps --idx=0 --total=2"
        )
        self.assertEqual(
            services[1]["startup_command"], "rps --idx=1 --total=2"
        )

    def test_shard_count_1_no_expansion(self):
        """shard_count=1（默认）不展开，name 无后缀。"""
        services_def = [
            {"name": "9n_predictor", "port": 9010, "optional": False},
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
            {}, defaults={"allinone_services": services_def}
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
            {"name": "9n_predictor", "port": 9010, "optional": False},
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
            {"name": "9n_predictor", "port": 9010, "optional": False},
            {"name": "9n_remoteps", "port": 9013, "optional": True,
             "enable_key": "enable_remoteps", "shard_count": 2,
             "startup_command": "rps --idx={shard_index}"},
        ]
        services = ctr.get_allinone_services(
            {"enable_remoteps": True},
            defaults={"allinone_services": services_def},
        )
        self.assertEqual(len(services), 3)
        self.assertEqual(services[1]["name"], "9n_remoteps-0")
        self.assertEqual(services[2]["name"], "9n_remoteps-1")


class GetCtrBenchmarkEndpointTests(unittest.TestCase):
    """get_ctr_benchmark_endpoint 单元测试。"""

    DEFAULTS = {
        "benchmark_target_service": "9n_predictor",
        "allinone_services": [
            {"name": "9n_predictor", "port": 9010, "optional": False},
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

    def test_host_0_0_0_0_normalized(self):
        host, port = ctr.get_ctr_benchmark_endpoint(
            {"host_addr": "0.0.0.0"}, defaults=self.DEFAULTS
        )
        self.assertEqual(host, "127.0.0.1")

    def test_sharded_target_falls_back_to_first_shard(self):
        """目标服务被分片展开后，回退到首个分片端口。"""
        defaults = {
            "benchmark_target_service": "9n_predictor",
            "allinone_services": [
                {"name": "9n_predictor", "port": 9010, "optional": False},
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
        "ctr_home": "/workspace/9n-predictor",
        "predictor_bins_path": "output",
        "compile_version": "2.18",
        "compile_mode": "release",
        "force_compile": False,
        "proxy_home": "/workspace/9n_proxy",
        "allinone_services": [
            {"name": "9n_predictor", "port": 9010, "compile": True,
             "startup_command": "", "image_name": "pred-img",
             "gpus": "all", "shm_size": "8g", "optional": False},
            {"name": "9n_proxy", "port": 9110, "compile": False,
             "script_template": "ctr_proxy_template.sh",
             "image_name": "proxy-img",
             "gpus": "", "shm_size": "4g", "optional": False},
            {"name": "9n_featureserver", "port": 22690, "compile": False,
             "script_template": "ctr_featureserver_template.sh",
             "image_name": "fs-img",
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
        self.assertTrue(commands[0]["compile"])
        self.assertEqual(commands[0]["port"], 9010)
        # proxy uses proxy template script
        self.assertIn(
            "bash start_ctr_9n_proxy.sh", commands[1]["startup_cmd"]
        )
        self.assertFalse(commands[1]["compile"])
        self.assertEqual(commands[1]["port"], 9110)
        # featureserver uses featureserver template script
        self.assertIn(
            "bash start_ctr_9n_featureserver.sh", commands[2]["startup_cmd"]
        )
        self.assertFalse(commands[2]["compile"])
        self.assertEqual(commands[2]["port"], 22690)

    def test_instance_not_supported_returns_empty_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                ctr, "_load_ctr_config_defaults",
                return_value=self.MOCK_DEFAULTS,
            ):
                cmd = ctr.generate_ctr_serv_commands(
                    {}, {}, output_file_path=tmp, instance=0
                )
        self.assertEqual(cmd, [])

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
            + [{"name": "9n_remoteps", "port": 9013, "compile": False,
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
            + [{"name": "9n_remoteps", "port": 9013, "compile": False,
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
            + [{"name": "9n_remoteps", "port": 9013, "compile": False,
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
        self.assertNotIn("{PROXY_HOME}", content)
        self.assertIn("--port=9110", content)
        self.assertNotIn("{PORT}", content)

    def test_proxy_local_conf_files_generated(self):
        """enable_ucc=false 时 proxy 脚本生成本地 routing/timeout/ratelimit conf。"""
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
        # routing.json 含 MODEL_ID 路由到 predictor/featureserver JSF 别名
        self.assertIn("ctr-model", content)
        self.assertIn("pred-fundscale-unirank-ht-8layer-v6-2-test", content)
        # gflags 指向本地 conf 文件
        self.assertIn("--conf_path=./conf", content)
        self.assertIn("--routing_file=routing.json", content)
        self.assertIn("--conf_timeout_file=timeout.json", content)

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

    def test_proxy_extensiable_param_isolated_from_predictor(self):
        """proxy 使用 9n_proxy_extensiable_param，不受 serving_extensiable_param 影响。"""
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            # predictor 专用参数
            "serving_extensiable_param": {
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
        self.assertNotIn("{FEATURESERVER_HOME}", content)
        self.assertIn("--port=22690", content)
        self.assertNotIn("{PORT}", content)

    def test_featureserver_extensiable_param_isolated(self):
        """featureserver 使用 9n_featureserver_extensiable_param，与其他服务隔离。"""
        task_config = {
            "hardware_type": "gpu", "port": 9010,
            "serving_extensiable_param": {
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

    def test_remoteps_template_shard_params_substituted(self):
        """remoteps 模板分片展开后 ps_id/ps_count 按分片替换。"""
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["remoteps_home"] = "/workspace/9n_remoteps"
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 8010, "compile": False,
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

    def test_no_production_pollution_in_scripts(self):
        """生成的服务脚本不得包含生产环境关键配置（防回退）。"""
        defaults = copy.deepcopy(self.MOCK_DEFAULTS)
        defaults["remoteps_home"] = "/workspace/9n_remoteps"
        defaults["allinone_services"] = (
            self.MOCK_DEFAULTS["allinone_services"]
            + [{"name": "9n_remoteps", "port": 8010, "compile": False,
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
                # CRITICAL-2: 不注册生产 JSF 注册中心
                self.assertNotIn("i.jsf.jd.com", content, script_name)
                # CRITICAL-3: 不使用生产 JSF appid
                for prod_appid in ("1724386", "1725449", "1724387",
                                   "1725015"):
                    self.assertNotIn(
                        f"jsf_appid={prod_appid}", content, script_name
                    )
                # CRITICAL-4: 不使用生产 JimDB 凭据 / business_domain
                self.assertNotIn(
                    "jimdb_token=2855592146199021307", content, script_name
                )
                self.assertNotIn("cfs.jim.jd.local", content, script_name)
                self.assertNotIn("@pro@", content, script_name)
            # CRITICAL-1: featureserver 不消费生产 user/item 服务
            fs_path = os.path.join(tmp, "start_ctr_9n_featureserver.sh")
            with open(fs_path) as f:
                fs_content = f.read()
            self.assertNotIn("golden_process-ht-prod", fs_content)
            self.assertIn(
                "userServiceProvider-golden_process-ht-test", fs_content
            )
            self.assertIn(
                "itemServiceProvider-golden_process-ht-test", fs_content
            )

    def test_service_without_any_start_method_raises(self):
        """服务既无 compile 也无 script_template 也无 startup_command 时报错。"""
        defaults = dict(self.MOCK_DEFAULTS)
        defaults["allinone_services"] = [
            {"name": "bad_svc", "port": 9999, "compile": False,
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

    def test_compile_false_when_download_cmd_present(self):
        """download_cmd 非空时 compile 为 False（下载优先于编译，互斥）。"""
        defaults = copy.deepcopy(self.MOCK_DEFAULTS)
        defaults["allinone_services"][0]["download_url"] = (
            "http://oss.example.com/9n_predictor.tgz"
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
        # predictor 原本 compile=True，但有 download_url → compile=False
        self.assertNotEqual(commands[0]["download_cmd"], "")
        self.assertFalse(commands[0]["compile"])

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
        # 覆盖后 compile 也应为 False
        self.assertFalse(commands[0]["compile"])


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

    def test_remoteps_home_from_task_config_overrides_default(self):
        svc = {"name": "9n_remoteps", "port": 8010,
               "base_name": "9n_remoteps"}
        params = ctr._build_service_script_params(
            {"remoteps_home": "/custom/rps"}, svc,
            defaults={"remoteps_home": "/workspace/9n_remoteps"},
        )
        self.assertEqual(params["REMOTEPS_HOME"], "/custom/rps")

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


class GenerateCtrCompileCommandTests(unittest.TestCase):
    """generate_ctr_compile_command 单元测试。"""

    def test_gpu_compile_command(self):
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        # GPU 构建: -g 1
        self.assertIn("./compile.sh -v 2.18 -g 1 -n 0 -m release", cmd)
        # safe.directory 使用 ctr_home 绝对路径
        self.assertIn(
            "git config --global --add safe.directory /workspace/9n-predictor",
            cmd,
        )
        # 编译产物二进制路径（无 gpu_bin 子目录）
        self.assertIn(
            "/workspace/9n-predictor/output/bin/9n_predictor_server", cmd
        )

    def test_cpu_compile_command(self):
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "cpu"})
        # CPU 构建: -g 0
        self.assertIn("./compile.sh -v 2.18 -g 0 -n 0 -m release", cmd)
        # CPU 与 GPU 产物路径相同（-g 只影响编译参数，不影响输出路径）
        self.assertIn(
            "/workspace/9n-predictor/output/bin/9n_predictor_server", cmd
        )

    def test_npu_compile_command(self):
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "npu"})
        # NPU 构建: -g 0（与 CPU 相同，仅 gflags/环境变量不同）
        self.assertIn("./compile.sh -v 2.18 -g 0 -n 0 -m release", cmd)
        self.assertIn(
            "/workspace/9n-predictor/output/bin/9n_predictor_server", cmd
        )

    def test_skip_check_when_binary_exists(self):
        """编译产物已存在且 force_compile=False 时包含跳过分支。"""
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        self.assertIn("if [ -f '", cmd)
        self.assertIn("skipping compilation", cmd)
        # force_compile=False 时条件为 'false' != 'true'
        self.assertIn("'false' != 'true'", cmd)

    def test_force_compile_overrides_skip(self):
        """force_compile=True 时条件不满足跳过分支。"""
        cmd = ctr.generate_ctr_compile_command(
            {"hardware_type": "gpu", "force_compile": True}
        )
        self.assertIn("'true' != 'true'", cmd)

    def test_custom_compile_version_and_mode(self):
        cmd = ctr.generate_ctr_compile_command(
            {"hardware_type": "gpu", "compile_version": "2.20", "compile_mode": "debug"}
        )
        self.assertIn("./compile.sh -v 2.20 -g 1 -n 0 -m debug", cmd)

    def test_ctr_home_from_task_config(self):
        cmd = ctr.generate_ctr_compile_command(
            {"hardware_type": "gpu", "ctr_home": "/opt/9n-predictor"}
        )
        self.assertIn("cd /opt/9n-predictor", cmd)
        self.assertIn(
            "git config --global --add safe.directory /opt/9n-predictor",
            cmd,
        )

    def test_no_dollar_pwd_in_command(self):
        """命令中不应出现 $(pwd)，避免被宿主机 shell 提前展开。"""
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        self.assertNotIn("$(pwd)", cmd)

    def test_command_uses_single_quotes_inside(self):
        """内部条件判断使用单引号，避免与 exec_in_container 的外层双引号冲突。"""
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        # 路径用单引号包裹
        self.assertIn(
            "'/workspace/9n-predictor/output/bin/9n_predictor_server'", cmd
        )

    def test_ssh_copy_step_present(self):
        """编译命令包含 SSH 凭据复制步骤（解决 bazel git fetch 失败）。"""
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        self.assertIn("if [ -d /mnt/host-ssh ]", cmd)
        self.assertIn("cp -a /mnt/host-ssh/. /root/.ssh/", cmd)
        self.assertIn("chown -R root:root /root/.ssh", cmd)
        self.assertIn("chmod 700 /root/.ssh", cmd)

    def test_ssh_copy_uses_if_guard(self):
        """/mnt/host-ssh 不存在时跳过复制（if 守卫，不中断编译链）。"""
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        # if ... fi 结构完整
        self.assertIn("if [ -d /mnt/host-ssh ]; then", cmd)
        self.assertIn("find /root/.ssh -type f -exec chmod 600 {} +; fi", cmd)

    def test_gitconfig_copy_step_present(self):
        """编译命令包含 gitconfig 复制步骤。"""
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        self.assertIn("if [ -f /mnt/host-gitconfig ]", cmd)
        self.assertIn("cp /mnt/host-gitconfig /root/.gitconfig", cmd)

    def test_ssh_setup_before_compile(self):
        """SSH 复制在 compile.sh 之前执行（; 分隔不阻断，&& 保证编译依赖）。"""
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        ssh_pos = cmd.index("if [ -d /mnt/host-ssh ]")
        compile_pos = cmd.index("./compile.sh")
        self.assertLess(ssh_pos, compile_pos)

    def test_git_ssh_command_bypasses_host_key_verification(self):
        """GIT_SSH_COMMAND 设置 StrictHostKeyChecking=no 绕过主机密钥验证。"""
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        self.assertIn("export GIT_SSH_COMMAND=", cmd)
        self.assertIn("StrictHostKeyChecking=no", cmd)
        self.assertIn("UserKnownHostsFile=/dev/null", cmd)

    def test_git_ssh_command_before_compile(self):
        """GIT_SSH_COMMAND 在 compile.sh 之前 export（同一 shell 会话生效）。"""
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        git_ssh_pos = cmd.index("export GIT_SSH_COMMAND=")
        compile_pos = cmd.index("./compile.sh")
        self.assertLess(git_ssh_pos, compile_pos)

    def test_git_ssh_command_uses_single_quotes(self):
        """GIT_SSH_COMMAND 值用单引号包裹（避免与外层双引号冲突）。"""
        cmd = ctr.generate_ctr_compile_command({"hardware_type": "gpu"})
        self.assertIn(
            "'ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null'",
            cmd,
        )


class GenerateCtrCompileBackgroundCommandTests(unittest.TestCase):
    """generate_ctr_compile_background_command 单元测试。"""

    def test_command_writes_exit_code_file(self):
        """后台命令完成后写退出码到 /tmp/ctr_compile.exit_code。"""
        cmd = ctr.generate_ctr_compile_background_command({"hardware_type": "gpu"})
        self.assertIn("rm -f /tmp/ctr_compile.exit_code", cmd)
        self.assertIn("echo \\$? > /tmp/ctr_compile.exit_code", cmd)

    def test_command_redirects_output_to_log(self):
        """编译输出重定向到 /tmp/ctr_compile.log。"""
        cmd = ctr.generate_ctr_compile_background_command({"hardware_type": "gpu"})
        self.assertIn("> /tmp/ctr_compile.log 2>&1", cmd)

    def test_command_contains_inner_compile_logic(self):
        """后台命令包含完整的编译逻辑（SSH 复制/compile.sh 等）。"""
        cmd = ctr.generate_ctr_compile_background_command({"hardware_type": "gpu"})
        self.assertIn("./compile.sh -v 2.18 -g 1 -n 0 -m release", cmd)
        self.assertIn("if [ -d /mnt/host-ssh ]", cmd)
        self.assertIn("export GIT_SSH_COMMAND=", cmd)

    def test_dollar_question_mark_escaped(self):
        """$? 转义为 \\$?，避免被宿主机 shell 提前展开。"""
        cmd = ctr.generate_ctr_compile_background_command({"hardware_type": "gpu"})
        self.assertIn("\\$?", cmd)
        self.assertNotIn("echo $?", cmd)

    def test_skip_check_preserved_in_background(self):
        """产物已存在时的跳过逻辑保留在后台命令中。"""
        cmd = ctr.generate_ctr_compile_background_command({"hardware_type": "gpu"})
        self.assertIn("skipping compilation", cmd)

    def test_force_compile_preserved_in_background(self):
        cmd = ctr.generate_ctr_compile_background_command(
            {"hardware_type": "gpu", "force_compile": True}
        )
        self.assertIn("'true' != 'true'", cmd)


class GenerateCtrDownloadCommandTests(unittest.TestCase):
    """generate_ctr_download_command 单元测试（发布包下载模式）。"""

    def _svc(self, **overrides):
        svc = {"name": "9n_predictor", "base_name": "9n_predictor",
               "compile": True}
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

    def test_binary_path_per_service(self):
        """各服务二进制相对路径正确。"""
        # proxy
        svc = self._svc(
            name="9n_proxy", base_name="9n_proxy", compile=False,
            download_url="http://oss.example.com/proxy.tgz",
        )
        cmd = ctr.generate_ctr_download_command(
            {}, svc,
            defaults=self._defaults(proxy_home="/workspace/9n_proxy"),
        )
        self.assertIn("/workspace/9n_proxy/bin/9n_proxy", cmd)
        # featureserver
        svc = self._svc(
            name="9n_featureserver", base_name="9n_featureserver",
            compile=False,
            download_url="http://oss.example.com/fs.tgz",
        )
        cmd = ctr.generate_ctr_download_command(
            {}, svc,
            defaults=self._defaults(
                featureserver_home="/workspace/9n_feature_server"
            ),
        )
        self.assertIn(
            "/workspace/9n_feature_server/bin/9n_feature_server", cmd
        )
        # remoteps
        svc = self._svc(
            name="9n_remoteps", base_name="9n_remoteps", compile=False,
            download_url="http://oss.example.com/rps.tgz",
        )
        cmd = ctr.generate_ctr_download_command(
            {}, svc,
            defaults=self._defaults(remoteps_home="/workspace/9n_remoteps"),
        )
        self.assertIn("/workspace/9n_remoteps/bin/9n_remoteps", cmd)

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
            compile=False, shard_index=1, shard_count=2,
            download_url="http://oss.example.com/rps.tgz",
        )
        cmd = ctr.generate_ctr_download_command(
            {}, svc,
            defaults=self._defaults(remoteps_home="/workspace/9n_remoteps"),
        )
        # tgz 文件名用 base_name
        self.assertIn("/tmp/9n_remoteps_release.tgz", cmd)
        # 二进制路径用 base_name 对应的 home 和 binary_rel
        self.assertIn("/workspace/9n_remoteps/bin/9n_remoteps", cmd)


class CheckCtrCompileStatusCommandTests(unittest.TestCase):
    """编译状态检查命令单元测试。"""

    def test_returns_running_when_no_exit_code(self):
        cmd = ctr.check_ctr_compile_status_command()
        self.assertIn("cat /tmp/ctr_compile.exit_code", cmd)
        self.assertIn("echo RUNNING", cmd)

    def test_uses_2_dev_null_to_suppress_missing_file_error(self):
        cmd = ctr.check_ctr_compile_status_command()
        self.assertIn("2>/dev/null", cmd)


class GetCtrCompileLogTailCommandTests(unittest.TestCase):
    """编译日志尾部命令单元测试。"""

    def test_default_10_lines(self):
        cmd = ctr.get_ctr_compile_log_tail_command()
        self.assertIn("tail -n 10 /tmp/ctr_compile.log", cmd)

    def test_custom_lines(self):
        cmd = ctr.get_ctr_compile_log_tail_command(5)
        self.assertIn("tail -n 5", cmd)


class GetCtrCompileKillCommandTests(unittest.TestCase):
    """编译终止命令单元测试。"""

    def test_kills_compile_and_bazel(self):
        cmd = ctr.get_ctr_compile_kill_command()
        self.assertIn("pkill -TERM -f compile.sh", cmd)
        self.assertIn("pkill -TERM -f bazel", cmd)


class WaitCtrCompileTests(unittest.TestCase):
    """wait_ctr_compile 轮询逻辑单元测试。"""

    def _make_manager(self, responses):
        """构造 mock ContainerManager，exec_in_container 按顺序返回 responses。

        responses: list of CommandResult（每次 exec_in_container 调用返回一个）
        """
        manager = mock.MagicMock()
        manager.exec_in_container.side_effect = responses
        return manager

    def _result(self, success=True, stdout="", stderr="", exit_code=0):
        return container_manager.CommandResult(
            success=success, exit_code=exit_code,
            stdout=stdout, stderr=stderr, execution_time=0.1,
        )

    def test_compile_success(self):
        """退出码 0 → success=True。"""
        manager = self._make_manager([
            self._result(stdout="0\n"),       # 状态检查：已完成
            self._result(stdout="bazel done"),  # 日志尾部
        ])
        result = ctr.wait_ctr_compile(manager, "ctr-container", timeout=60)
        self.assertTrue(result.success)
        self.assertEqual(result.exit_code, 0)

    def test_compile_failure(self):
        """退出码非 0 → success=False。"""
        manager = self._make_manager([
            self._result(stdout="1\n"),       # 状态检查：失败
            self._result(stdout="error log"),  # 日志尾部
        ])
        result = ctr.wait_ctr_compile(manager, "ctr-container", timeout=60)
        self.assertFalse(result.success)
        self.assertIn("1", result.stderr)

    def test_running_then_success(self):
        """先 RUNNING 再完成 → 轮询两次后成功。"""
        manager = self._make_manager([
            self._result(stdout="RUNNING"),    # 第一次：运行中
            self._result(stdout="building..."),  # 进度日志
            self._result(stdout="0\n"),        # 第二次：完成
            self._result(stdout="done"),       # 日志尾部
        ])
        result = ctr.wait_ctr_compile(
            manager, "ctr-container", timeout=60, poll_interval=0
        )
        self.assertTrue(result.success)

    def test_status_check_failure(self):
        """状态检查命令失败 → 返回失败。"""
        manager = self._make_manager([
            self._result(success=False, stderr="container gone"),
        ])
        result = ctr.wait_ctr_compile(manager, "ctr-container", timeout=60)
        self.assertFalse(result.success)
        self.assertIn("compile status check failed", result.stderr)

    def test_timeout_terminates_compile(self):
        """超时后终止编译进程并返回失败。"""
        # 持续返回 RUNNING，直到超时
        running = self._result(stdout="RUNNING")
        progress = self._result(stdout="still building")
        kill = self._result(stdout="killed")
        manager = self._make_manager(
            [running, progress] * 10 + [kill]
        )
        result = ctr.wait_ctr_compile(
            manager, "ctr-container", timeout=0, poll_interval=0
        )
        self.assertFalse(result.success)
        self.assertIn("timeout", result.stderr)
        # 验证 kill 命令被执行
        last_call_args = manager.exec_in_container.call_args_list[-1]
        self.assertIn("pkill", last_call_args[0][1])

    def test_invalid_exit_code_treated_as_failure(self):
        """退出码文件内容非数字 → 按失败处理。"""
        manager = self._make_manager([
            self._result(stdout="garbage\n"),  # 非数字
            self._result(stdout="log"),        # 日志尾部
        ])
        result = ctr.wait_ctr_compile(manager, "ctr-container", timeout=60)
        self.assertFalse(result.success)
        self.assertEqual(result.exit_code, -1)


if __name__ == "__main__":
    unittest.main()