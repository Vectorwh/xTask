"""CTR 服务模块 (xtask.serv_fmk.ctr_serv) 单元测试。"""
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
        config = {"hardware_type": "gpu", "port": 9010}
        params = ctr._build_script_params(config)
        self.assertEqual(params["PORT"], 9010)
        self.assertEqual(params["HARDWARE_TYPE"], "gpu")
        self.assertEqual(params["GPU_MODEL_GFLAG"], "True")
        self.assertEqual(params["ENABLE_GE_INFER_ENGINE"], "false")
        self.assertEqual(params["PREDICTOR_BINS_PATH"], "output")
        self.assertEqual(params["VISIBLE_DEVICES"], "0")

    def test_cpu_mode(self):
        config = {"hardware_type": "cpu"}
        params = ctr._build_script_params(config)
        self.assertEqual(params["HARDWARE_TYPE"], "cpu")
        self.assertEqual(params["GPU_MODEL_GFLAG"], "False")
        self.assertEqual(params["ENABLE_GE_INFER_ENGINE"], "false")
        self.assertEqual(params["PREDICTOR_BINS_PATH"], "output")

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
        """gflags heredoc 对齐生产 pred-gp-golden-process-rank 配置。"""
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
            # 生产关键参数（jsf/ducc/jimdb/ps/cuda_graph 等）
            self.assertIn(
                "-platform=pred-gp-golden-process-rank-cross-v3-ol-lf",
                content,
            )
            self.assertIn(
                "--jsf_alias=pred-gp-golden-process-rank-cross-v3-ol-lf",
                content,
            )
            self.assertIn(
                "-jsf_protocol_server_port=9010",
                content,
            )
            self.assertIn("--enable_ucc=true", content)
            self.assertIn(
                "--ducc_application=jdos_pred-golden-process-rank", content
            )
            self.assertIn("--jimdb_space_id=15181", content)
            self.assertIn("--ps_multi_model=true", content)
            # 单机测试场景 enable_vvm=false（生产多机 PS+VM 架构才开启）
            self.assertIn("--enable_vvm=false", content)
            self.assertIn("--enable_cuda_graph=true", content)
            self.assertIn("--batch_bucket=100", content)
            self.assertIn(
                "--business_domain=pred-golden-process-rank@pro", content
            )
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


class GenerateCtrServCommandsTests(unittest.TestCase):
    def test_returns_command_string(self):
        task_config = {"hardware_type": "gpu", "port": 9010}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                container_manager,
                "path_mapping_in_container",
                side_effect=lambda p: p,
            ):
                cmd = ctr.generate_ctr_serv_commands(
                    task_config, {}, output_file_path=tmp
                )
        self.assertIn("bash start_ctr_serv.sh", cmd)
        self.assertTrue(cmd.endswith(";"))

    def test_instance_not_supported_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = ctr.generate_ctr_serv_commands(
                {}, {}, output_file_path=tmp, instance=0
            )
        self.assertEqual(cmd, "")

    def test_missing_output_path_returns_empty(self):
        cmd = ctr.generate_ctr_serv_commands({}, {}, output_file_path=None)
        self.assertEqual(cmd, "")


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
    def _task_config(self, **overrides):
        config = {
            "host_addr": "127.0.0.1",
            "port": 9010,
            "serving_ready_timeout": 30,
            "ready_check_interval": 5,
        }
        config.update(overrides)
        return config

    def test_ready_immediately_without_double_wait(self):
        """就绪探测立即开始，不再重复初始等待（scheduler 已 sleep）。

        scheduler 在调用 wait_serv_start 前已 sleep serving_wait_time，
        wait_ctr_serv_start 不应再次 sleep，避免双重等待。
        """
        with mock.patch.object(ctr.time, "sleep") as mock_sleep, \
                mock.patch.object(
                    ctr, "check_ctr_serv_ready", return_value=True
                ) as mock_check:
            result = ctr.wait_ctr_serv_start(self._task_config(), 2, "/tmp")
        self.assertTrue(result)
        # 不应发生初始 sleep（scheduler 已等待）
        mock_sleep.assert_not_called()
        mock_check.assert_called_once_with("127.0.0.1", 9010, "brpc_metrics")

    def test_ready_after_retries(self):
        side_effects = [False, False, True]
        with mock.patch.object(ctr.time, "sleep"), \
                mock.patch.object(
                    ctr, "check_ctr_serv_ready", side_effect=side_effects
                ):
            result = ctr.wait_ctr_serv_start(self._task_config(), 0, "/tmp")
        self.assertTrue(result)

    def test_timeout_returns_false(self):
        config = self._task_config(serving_ready_timeout=30)

        class FakeClock:
            def __init__(self):
                self.current = 0.0

            def time(self):
                self.current += 100.0
                return self.current

        clock = FakeClock()
        with mock.patch.object(ctr.time, "sleep"), \
                mock.patch.object(ctr.time, "time", side_effect=clock.time), \
                mock.patch.object(
                    ctr, "check_ctr_serv_ready", return_value=False
                ):
            result = ctr.wait_ctr_serv_start(config, 0, "/tmp")
        self.assertFalse(result)

    def test_host_0_0_0_0_mapped_to_localhost(self):
        config = self._task_config(host_addr="0.0.0.0")
        with mock.patch.object(ctr.time, "sleep"), \
                mock.patch.object(
                    ctr, "check_ctr_serv_ready", return_value=True
                ) as mock_check:
            ctr.wait_ctr_serv_start(config, 0, "/tmp")
        mock_check.assert_called_once_with("127.0.0.1", 9010, "brpc_metrics")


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