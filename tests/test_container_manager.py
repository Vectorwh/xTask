import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from xtask.core.scheduler import ContainerConfigBuilder, Json_Reader
from xtask.utils.container_manager import ContainerConfig, ContainerManager


class ContainerManagerTests(unittest.TestCase):
    def _create_command(self, ipc_mode=None, shm_size=None, gpus=None,
                        security_opt=None, hardware_type=None):
        config = ContainerConfig(
            image_home="example/xllm",
            image_name="latest",
            container_name="runtime-0",
            volumes={},
            environment={},
            network_mode="host",
            ipc_mode=ipc_mode,
            shm_size=shm_size,
            gpus=gpus,
            security_opt=security_opt,
            hardware_type=hardware_type or "",
        )
        manager = ContainerManager(config)
        manager.image_exists = mock.Mock(return_value=True)
        manager.run_command = mock.Mock(
            return_value=SimpleNamespace(success=True, stdout="container-id", stderr="")
        )

        success, _container_id = manager.create_container()

        self.assertTrue(success)
        return manager.run_command.call_args.args[0]

    def test_default_ipc_mode_remains_host(self):
        command = self._create_command()

        self.assertIn("--network=host", command)
        self.assertIn("--ipc=host", command)
        self.assertNotIn("--shm-size=", command)

    def test_shm_size_without_ipc_mode_skips_ipc_fallback(self):
        """shm_size 显式设置且 ipc_mode 未设置时，不回退 --ipc=host。

        --ipc=host 让容器共享宿主机 /dev/shm，会架空 --shm-size。
        对齐 9n-predictor run.sh：只用 --shm-size=8g，无 --ipc=host。
        """
        command = self._create_command(shm_size="8g")

        self.assertIn("--network=host", command)
        self.assertIn("--shm-size=8g", command)
        self.assertNotIn("--ipc=host", command)

    def test_ctr_typical_config_has_no_ipc_host(self):
        """CTR 典型配置（gpus=all + shm_size=8g）不产生 --ipc=host。"""
        command = self._create_command(gpus="all", shm_size="8g",
                                       security_opt=["seccomp=unconfined"])

        self.assertIn("--gpus all", command)
        self.assertIn("--shm-size=8g", command)
        self.assertIn("--security-opt seccomp=unconfined", command)
        self.assertNotIn("--ipc=host", command)

    def test_explicit_ipc_mode_still_wins_over_shm_size(self):
        """显式设置 ipc_mode 时，即使有 shm_size 也按 ipc_mode 渲染。"""
        command = self._create_command(ipc_mode="host", shm_size="8g")

        self.assertIn("--ipc=host", command)
        self.assertIn("--shm-size=8g", command)

    def test_env_value_with_spaces_is_quoted(self):
        """含空格的环境变量值必须 shell 引号包裹。

        GIT_SSH_COMMAND="ssh -o StrictHostKeyChecking=no ..." 若不加引号，
        docker CLI 会把 -o 解析为自己的 flag，报 "unknown shorthand flag: 'o'"。
        """
        config = ContainerConfig(
            image_home="example/xllm",
            image_name="latest",
            container_name="runtime-env",
            volumes={},
            environment={
                "GIT_SSH_COMMAND": (
                    "ssh -o StrictHostKeyChecking=no"
                    " -o UserKnownHostsFile=/dev/null"
                )
            },
            network_mode="host",
        )
        manager = ContainerManager(config)
        manager.image_exists = mock.Mock(return_value=True)
        manager.run_command = mock.Mock(
            return_value=SimpleNamespace(success=True, stdout="id", stderr="")
        )

        success, _ = manager.create_container()
        self.assertTrue(success)
        command = manager.run_command.call_args.args[0]

        # 整个 KEY=VALUE 必须被单引号包裹
        self.assertIn(
            "-e 'GIT_SSH_COMMAND=ssh -o StrictHostKeyChecking=no"
            " -o UserKnownHostsFile=/dev/null'",
            command,
        )

    def test_env_value_without_spaces_not_quoted(self):
        """不含空格的环境变量值保持原样（不加引号）。"""
        config = ContainerConfig(
            image_home="example/xllm",
            image_name="latest",
            container_name="runtime-env2",
            volumes={},
            environment={"TERM": "xterm", "WORKING_DIR": "/workspace"},
            network_mode="host",
        )
        manager = ContainerManager(config)
        manager.image_exists = mock.Mock(return_value=True)
        manager.run_command = mock.Mock(
            return_value=SimpleNamespace(success=True, stdout="id", stderr="")
        )

        success, _ = manager.create_container()
        self.assertTrue(success)
        command = manager.run_command.call_args.args[0]

        self.assertIn("-e TERM=xterm", command)
        self.assertIn("-e WORKING_DIR=/workspace", command)
        self.assertNotIn("'TERM=xterm'", command)

    def test_private_ipc_and_shm_size_are_rendered_independently(self):
        command = self._create_command(ipc_mode="private", shm_size="128g")

        self.assertIn("--network=host", command)
        self.assertIn("--ipc=private", command)
        self.assertIn("--shm-size=128g", command)

    def test_npu_devices_mounted_by_default(self):
        """无 gpus 配置时保持 NPU 设备挂载（Ascend 默认行为）。"""
        command = self._create_command()

        self.assertIn("--device ", command)
        self.assertIn("/dev/davinci_manager", command)
        self.assertIn("/dev/devmm_svm", command)
        self.assertIn("/dev/hisi_hdc", command)
        self.assertNotIn("--gpus", command)

    def test_gpus_all_replaces_npu_devices(self):
        """gpus=all 时渲染 --gpus all 并跳过 NPU 设备挂载（对齐 9n-predictor run.sh）。"""
        command = self._create_command(gpus="all", shm_size="8g",
                                       security_opt=["seccomp=unconfined"])

        self.assertIn("--gpus all", command)
        self.assertIn("--shm-size=8g", command)
        self.assertIn("--security-opt seccomp=unconfined", command)
        self.assertNotIn("/dev/davinci_manager", command)
        self.assertNotIn("/dev/devmm_svm", command)
        self.assertNotIn("/dev/hisi_hdc", command)

    def test_gpus_device_spec_is_rendered(self):
        """gpus 支持指定设备列表，如 device=0,1。"""
        command = self._create_command(gpus="device=0,1")

        self.assertIn("--gpus device=0,1", command)
        self.assertNotIn("/dev/davinci_manager", command)

    def test_cpu_hardware_type_skips_npu_devices(self):
        """hardware_type=cpu 时不挂载任何加速设备（多机部署 CPU 主机服务）。"""
        command = self._create_command(hardware_type="cpu")

        self.assertNotIn("--gpus", command)
        self.assertNotIn("/dev/davinci_manager", command)
        self.assertNotIn("/dev/devmm_svm", command)
        self.assertNotIn("/dev/hisi_hdc", command)

    def test_task_ipc_configuration_overrides_engine_defaults(self):
        with mock.patch(
            "xtask.core.scheduler.get_xtask_config_data",
            return_value={"DOCKER_CONFIG": {"volumes": {}}},
        ):
            config = ContainerConfigBuilder.create_container_config(
                {
                    "ipc_mode": "host",
                    "shm_size": "32g",
                    "network_mode": "host",
                },
                {
                    "case_name": "ipc-config",
                    "ipc_mode": "private",
                    "shm_size": "64g",
                },
                "task.yaml",
            )

        self.assertEqual(config.ipc_mode, "private")
        self.assertEqual(config.shm_size, "64g")

    def test_engine_gpus_and_security_opt_flow_to_container_config(self):
        """engine_config 的 gpus/security_opt 透传到 ContainerConfig。"""
        with mock.patch(
            "xtask.core.scheduler.get_xtask_config_data",
            return_value={"DOCKER_CONFIG": {"volumes": {}}},
        ):
            config = ContainerConfigBuilder.create_container_config(
                {
                    "network_mode": "host",
                    "gpus": "all",
                    "shm_size": "8g",
                    "security_opt": ["seccomp=unconfined"],
                },
                {"case_name": "ctr-gpu"},
                "task.yaml",
            )

        self.assertEqual(config.gpus, "all")
        self.assertEqual(config.shm_size, "8g")
        self.assertEqual(config.security_opt, ["seccomp=unconfined"])

    def test_task_config_can_disable_gpus_for_cpu_mode(self):
        """task_config 可将 gpus 置空以支持 CPU 模式（覆盖引擎默认）。"""
        with mock.patch(
            "xtask.core.scheduler.get_xtask_config_data",
            return_value={"DOCKER_CONFIG": {"volumes": {}}},
        ):
            config = ContainerConfigBuilder.create_container_config(
                {
                    "network_mode": "host",
                    "gpus": "all",
                },
                {"case_name": "ctr-cpu", "gpus": ""},
                "task.yaml",
            )

        self.assertIsNone(config.gpus)

    def test_ctr_engine_config_passthrough_gpus_shm_security(self):
        """get_container_config 支持 gpus/shm_size/security_opt 透传（CTR 默认配置顶层不再提供 gpus/shm_size，由服务级定义）。"""
        config_data = {
            "CTR_CONFIG": {
                "image_home": "9n-predictor",
                "gpu_image_name": "openeuler-cuda12.8-torch2.10-dev",
                "cpu_image_name": "openeuler24.03-cpu-dev",
                "npu_image_name": "openeuler24.03-cann-dev",
                "hardware_type": "gpu",
                "gpus": "all",
                "shm_size": "8g",
                "security_opt": ["seccomp=unconfined"],
            }
        }

        engine_config = Json_Reader.get_container_config(config_data, "ctr")

        self.assertEqual(engine_config["engine_type"], "ctr")
        self.assertEqual(engine_config["gpus"], "all")
        self.assertEqual(engine_config["shm_size"], "8g")
        self.assertEqual(engine_config["security_opt"], ["seccomp=unconfined"])

    def test_ctr_engine_selects_image_by_hardware_type(self):
        """CTR 引擎按 hardware_type 从 gpu/cpu/npu_image_name 选择镜像。"""
        base_cfg = {
            "image_home": "9n-predictor",
            "gpu_image_name": "openeuler-cuda12.8-torch2.10-dev",
            "cpu_image_name": "openeuler24.03-cpu-dev",
            "npu_image_name": "openeuler24.03-cann-dev",
        }
        for hw_type, expected in (
            ("gpu", "openeuler-cuda12.8-torch2.10-dev"),
            ("cpu", "openeuler24.03-cpu-dev"),
            ("npu", "openeuler24.03-cann-dev"),
        ):
            config_data = {
                "CTR_CONFIG": dict(base_cfg, hardware_type=hw_type)
            }
            engine_config = Json_Reader.get_container_config(config_data, "ctr")
            self.assertEqual(
                engine_config["container_image"], expected,
                f"hardware_type={hw_type} should select {expected}",
            )

    def test_non_gpu_engine_config_defaults_keep_npu_behavior(self):
        """非 GPU 引擎（如 xllm）缺省 gpus/shm_size/security_opt，保持 NPU 行为。"""
        config_data = {"XLLM_CONFIG": {"image_home": "xllm/xllm-ai"}}

        engine_config = Json_Reader.get_container_config(config_data, "xllm")

        self.assertEqual(engine_config["gpus"], "")
        self.assertEqual(engine_config["shm_size"], "")
        self.assertEqual(engine_config["security_opt"], [])

    def test_gpu_container_filters_npu_volumes(self):
        """GPU 容器（gpus=all）不挂载 Ascend NPU 设备 volumes。

        NPU 路径来自全局 DOCKER_CONFIG.volumes，对 GPU 容器无意义
        （对齐 9n-predictor run.sh，其 docker run 无任何 NPU 挂载）。
        """
        npu_volumes = {
            "/usr/local/dcmi": "/usr/local/dcmi",
            "/usr/local/bin/npu-smi": "/usr/local/bin/npu-smi",
            "/usr/local/Ascend/driver": "/usr/local/Ascend/driver",
            "/usr/local/Ascend/add-ons/": "/usr/local/Ascend/add-ons/",
            "/etc/ascend_install.info": "/etc/ascend_install.info",
        }
        with mock.patch(
            "xtask.core.scheduler.get_xtask_config_data",
            return_value={
                "DOCKER_CONFIG": {
                    "volumes": dict(npu_volumes, **{"/export/home/models/": "/export/home/models"})
                }
            },
        ), mock.patch(
            "xtask.utils.container_manager.os.path.exists", return_value=True,
        ):
            config = ContainerConfigBuilder.create_container_config(
                {"gpus": "all", "shm_size": "8g", "network_mode": "host"},
                {"case_name": "ctr-gpu", "model_path": "/mnt/models"},
                "task.yaml",
            )

        # NPU volumes 被过滤
        for npu_key in npu_volumes:
            self.assertNotIn(npu_key, config.volumes)
        # 非 NPU volumes 保留
        self.assertIn("/export/home/models/", config.volumes)
        self.assertIn("/mnt/models", config.volumes)

    def test_non_gpu_container_keeps_npu_volumes(self):
        """非 GPU 容器（无 gpus）保持 NPU 设备挂载（Ascend 默认行为）。"""
        npu_volumes = {
            "/usr/local/dcmi": "/usr/local/dcmi",
            "/usr/local/Ascend/driver": "/usr/local/Ascend/driver",
        }
        with mock.patch(
            "xtask.core.scheduler.get_xtask_config_data",
            return_value={
                "DOCKER_CONFIG": {"volumes": npu_volumes}
            },
        ), mock.patch(
            "xtask.utils.container_manager.os.path.exists", return_value=True,
        ):
            config = ContainerConfigBuilder.create_container_config(
                {"network_mode": "host"},
                {"case_name": "xllm-task", "model_path": "/mnt/models"},
                "task.yaml",
            )

        for npu_key in npu_volumes:
            self.assertIn(npu_key, config.volumes)

    def test_cpu_container_filters_npu_volumes(self):
        """CPU 容器（hardware_type=cpu）不挂载 Ascend NPU 设备 volumes。

        多机部署中 CPU 主机上的服务（proxy/featureserver/remoteps）
        无 NPU 硬件，挂载 NPU 路径会创建空目录或失败。
        """
        npu_volumes = {
            "/usr/local/dcmi": "/usr/local/dcmi",
            "/usr/local/Ascend/driver": "/usr/local/Ascend/driver",
        }
        with mock.patch(
            "xtask.core.scheduler.get_xtask_config_data",
            return_value={
                "DOCKER_CONFIG": {
                    "volumes": dict(npu_volumes, **{"/data": "/data"})
                }
            },
        ), mock.patch(
            "xtask.utils.container_manager.os.path.exists", return_value=True,
        ):
            config = ContainerConfigBuilder.create_container_config(
                {"hardware_type": "cpu", "network_mode": "host"},
                {"case_name": "ctr-cpu", "model_path": "/mnt/models"},
                "task.yaml",
            )

        for npu_key in npu_volumes:
            self.assertNotIn(npu_key, config.volumes)
        self.assertIn("/data", config.volumes)
        self.assertEqual(config.hardware_type, "cpu")

    def test_ctr_engine_config_includes_term(self):
        """CTR 引擎环境变量包含 TERM=xterm（消除 gcc 警告）。"""
        config_data = {"CTR_CONFIG": {}}

        engine_config = Json_Reader.get_container_config(config_data, "ctr")

        self.assertEqual(engine_config["environment"]["TERM"], "xterm")

    def test_non_ctr_engine_has_no_term(self):
        """非 CTR 引擎不注入 TERM。"""
        config_data = {"XLLM_CONFIG": {}}

        engine_config = Json_Reader.get_container_config(config_data, "xllm")

        self.assertNotIn("TERM", engine_config["environment"])

    def test_ctr_engine_mounts_ssh_only(self):
        """CTR 引擎挂载宿主机 ~/.ssh 供 benchmark 客户端 git clone（无 gitconfig）。"""
        with tempfile.TemporaryDirectory() as fake_home:
            ssh_dir = os.path.join(fake_home, ".ssh")
            os.makedirs(ssh_dir)

            with mock.patch(
                "xtask.core.scheduler.get_xtask_config_data",
                return_value={"DOCKER_CONFIG": {"volumes": {}}},
            ), mock.patch(
                "xtask.utils.container_manager.os.path.exists",
                return_value=True,
            ), mock.patch(
                "os.path.expanduser", return_value=fake_home,
            ):
                config = ContainerConfigBuilder.create_container_config(
                    {"engine_type": "ctr", "gpus": "all", "network_mode": "host"},
                    {"case_name": "ctr-ssh", "model_path": "/mnt/models"},
                    "task.yaml",
                )

        self.assertIn(ssh_dir, config.volumes)
        self.assertEqual(config.volumes[ssh_dir], "/mnt/host-ssh:ro")
        # gitconfig 挂载已随编译流程移除
        gitconfig = os.path.join(fake_home, ".gitconfig")
        self.assertNotIn(gitconfig, config.volumes)

    def test_ctr_engine_skips_ssh_mount_when_absent(self):
        """宿主机无 ~/.ssh 时不挂载（不创建空目录）。"""
        with tempfile.TemporaryDirectory() as fake_home:
            # fake_home 下无 .ssh
            with mock.patch(
                "xtask.core.scheduler.get_xtask_config_data",
                return_value={"DOCKER_CONFIG": {"volumes": {}}},
            ), mock.patch(
                "xtask.utils.container_manager.os.path.exists",
                return_value=True,
            ), mock.patch(
                "os.path.expanduser", return_value=fake_home,
            ):
                config = ContainerConfigBuilder.create_container_config(
                    {"engine_type": "ctr", "gpus": "all", "network_mode": "host"},
                    {"case_name": "ctr-no-ssh", "model_path": "/mnt/models"},
                    "task.yaml",
                )

        ssh_path = os.path.join(fake_home, ".ssh")
        self.assertNotIn(ssh_path, config.volumes)

    def test_non_ctr_engine_does_not_mount_ssh(self):
        """非 CTR 引擎不挂载 SSH 凭据。"""
        with tempfile.TemporaryDirectory() as fake_home:
            ssh_dir = os.path.join(fake_home, ".ssh")
            os.makedirs(ssh_dir)

            with mock.patch(
                "xtask.core.scheduler.get_xtask_config_data",
                return_value={"DOCKER_CONFIG": {"volumes": {}}},
            ), mock.patch(
                "xtask.utils.container_manager.os.path.exists",
                return_value=True,
            ), mock.patch(
                "os.path.expanduser", return_value=fake_home,
            ):
                config = ContainerConfigBuilder.create_container_config(
                    {"engine_type": "xllm", "network_mode": "host"},
                    {"case_name": "xllm-task", "model_path": "/mnt/models"},
                    "task.yaml",
                )

        self.assertNotIn(ssh_dir, config.volumes)

    def test_create_container_config_bind_mounts_unmapped_model_path(self):
        model_path = "/mnt/cfs/9n-das-admin/llm_models/DeepSeek-V4-Flash-0731-w8a8"
        with mock.patch(
            "xtask.core.scheduler.get_xtask_config_data",
            return_value={
                "DOCKER_CONFIG": {
                    "volumes": {"/export/home/models/": "/export/home/models"}
                }
            },
        ), mock.patch(
            "xtask.utils.container_manager.os.path.exists",
            side_effect=lambda path: path == model_path,
        ):
            config = ContainerConfigBuilder.create_container_config(
                {"network_mode": "host"},
                {
                    "case_name": "cfs-model",
                    "model_path": model_path,
                    "serving_extensiable_param": {
                        "draft_model": model_path,
                    },
                },
                "task.yaml",
            )

        self.assertEqual(config.volumes[model_path], model_path)

    def test_create_container_config_uses_yaml_source_for_dependence_mount(self):
        with mock.patch(
            "xtask.core.scheduler.get_xtask_config_data",
            return_value={
                "ENV_CONFIG": {
                    "DEPENDENCE_PACKAGE_PATH": "/export/home/models/xllm_test_060"
                },
                "DOCKER_CONFIG": {
                    "volumes": {
                        "/export/home/models/": "/export/home/models",
                        "/export/home/models/xllm_test_060": "/xllm_test_060",
                    }
                },
            },
        ), mock.patch(
            "xtask.utils.resource_sync.get_dependence_package_path",
            return_value="/export/home/models/xllm_test_060",
        ):
            config = ContainerConfigBuilder.create_container_config(
                {"network_mode": "host"},
                {
                    "case_name": "yaml-source",
                    "deployment": {
                        "resource_sync": {
                            "source": "/local/src",
                            "target": "/remote/dst",
                        }
                    },
                },
                "task.yaml",
            )

        self.assertEqual(config.volumes["/local/src"], "/xllm_test_060")
        self.assertNotIn("/export/home/models/xllm_test_060", config.volumes)
        self.assertNotIn("/remote/dst", config.volumes)


class ExecInContainerDetachTests(unittest.TestCase):
    """exec_in_container detach 参数单元测试。"""

    def _make_manager(self):
        config = ContainerConfig(
            image_home="example/ctr",
            image_name="latest",
            container_name="ctr-container",
        )
        manager = ContainerManager(config)
        manager.container_exists = mock.Mock(return_value=True)
        manager.container_is_running = mock.Mock(return_value=True)
        manager.run_command = mock.Mock(
            return_value=SimpleNamespace(
                success=True, exit_code=0, stdout="", stderr="",
                execution_time=0.1,
            )
        )
        return manager

    def test_detach_adds_d_flag(self):
        """detach=True 时命令包含 docker exec -d。"""
        manager = self._make_manager()
        manager.exec_in_container("ctr-container", "echo hi", detach=True)
        cmd = manager.run_command.call_args.args[0]
        self.assertIn("docker exec -d", cmd)

    def test_detach_skips_interactive_flag(self):
        """detach=True 时不加 -i（输出由命令自身重定向）。"""
        manager = self._make_manager()
        manager.exec_in_container("ctr-container", "echo hi", detach=True)
        cmd = manager.run_command.call_args.args[0]
        self.assertNotIn(" -i", cmd)

    def test_default_keeps_interactive_flag(self):
        """默认（非 detach）capture_output=True 时保留 -i。"""
        manager = self._make_manager()
        manager.exec_in_container("ctr-container", "echo hi")
        cmd = manager.run_command.call_args.args[0]
        self.assertIn(" -i", cmd)
        self.assertNotIn(" -d", cmd)

    def test_detach_command_still_wrapped_in_sh_c(self):
        """detach 模式下命令仍用 sh -c 包裹。"""
        manager = self._make_manager()
        manager.exec_in_container(
            "ctr-container", "echo test > /tmp/log", detach=True
        )
        cmd = manager.run_command.call_args.args[0]
        self.assertIn('sh -c "echo test > /tmp/log"', cmd)


if __name__ == "__main__":
    unittest.main()
