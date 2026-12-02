#!/bin/bash
# CTR (9n_predictor_server) 服务启动脚本
# 由 xtask/serv_fmk/ctr_serv/generate_ctr_serv.py 自动生成
#
# 环境对齐 9n-predictor docker/openeuler24.03-cuda12.8-torch2.10 镜像构建结果:
#   CUDA 12.8       -> /usr/local/cuda-12.8 (symlink: /usr/local/cuda)
#   TensorRT 11.2.1.2 -> /usr/local/TensorRT-11.2.1.2 (symlink: /usr/local/TensorRT)
#   镜像 ENV LD_LIBRARY_PATH 已含 gcc/torch/cudnn 库路径，此处追加保障
#
# conf 配置内容抄自 ctr-regression-test 9n_predictor_bins/gpu_bin/conf，
# 启动时在服务专属运行时子目录 conf/ 下生成

set -e

# 二进制路径：发布包解压到 {CTR_HOME} 下，bin/ 直接在其下
# （predictor_bins_path 默认为空串；用户可显式指定子目录）。
# 结构: {BIN_PATH}/bin/9n_predictor_server
PREDICTOR_BIN="{BIN_PATH}/bin/9n_predictor_server"

if [ ! -f "${PREDICTOR_BIN}" ]; then
    echo "ERROR: predictor binary not found: ${PREDICTOR_BIN}"
    exit 1
fi
# 防御：二进制无执行权限时尝试修复（发布包解压可能丢失 +x 位）
if [ ! -x "${PREDICTOR_BIN}" ]; then
    echo "WARN: predictor binary not executable, chmod +x ${PREDICTOR_BIN}"
    chmod +x "${PREDICTOR_BIN}" || {
        echo "ERROR: failed to chmod +x ${PREDICTOR_BIN}"
        exit 1
    }
fi

# 运行时目录：每个服务使用专属子目录，避免 allinone 多服务共享
# 任务输出目录时 conf/logs 互相覆盖（后启动服务 rm -rf ./conf 会删
# 掉先启动服务的配置）。scheduler startup_cmd 为
# "cd {output_dir}; bash start_ctr_predictor.sh"，本脚本进入
# ./9n_predictor/ 后所有相对路径（./conf ./logs 等）均服务内隔离。
# 对照部署（comparison）时按实例隔离：./9n_predictor-base /
# ./9n_predictor-stage，避免两个实例互相覆盖。
RUNTIME_DIR="{RUNTIME_DIR}"
mkdir -p "${RUNTIME_DIR}"
cd "${RUNTIME_DIR}"

GFLAG_FILE="./conf/9n_predictor_server.gflags"
DICT_CONF_FILE="./conf/dict.conf"
DICT_CONF_STATUS_FILE="./conf/dict.conf.status"

# 1. 清理旧日志和运行时目录（对齐 ctr-regression-test start_server.sh）
elements=("./logs" "./jsf" "./ducc_data")
for element in "${elements[@]}"; do
  if [ -d "$element" ]; then
    rm -rf "$element"
  elif [ -f "$element" ]; then
    rm -rf "$element"
  fi
done
core=./core*
if [ -f $core ]; then
    rm -f core.*
fi
# 确保运行时目录存在（首次运行时 ./logs 等不存在，nohup 日志重定向会失败）
mkdir -p ./logs ./jsf ./ducc_data

# 2. 生成 conf 配置文件（内容抄自 ctr-regression-test conf 目录）
mkdir -p ./conf

# 2.1 9n_predictor_server.gflags（对齐生产 pred-fundscale-unified 典型配置）
cat > "${GFLAG_FILE}" << 'GFLAGS_EOF'
-port={PORT}
-dict_conf=./conf/dict.conf
-processor_conf=./conf/processor_set.conf
-num_threads=16
-log_dir=./logs
-logbufsecs=0
-logtostderr=false
-minloglevel=0
-use_multi_inference=false
# jsf_consumer_file 相对 CWD（RUNTIME_DIR）解析，需带 ./conf/ 前缀；
# 二进制不与 conf_path 拼接（日志证据：报 jsf-consumer.xml: cannot open file）
-jsf_consumer_file=./conf/jsf-consumer.xml
-jsf_support=true
-jsf_iface=com.jd.NineNService.Predictor
-compass_log_ratio=1000
-compass_writer=true
-compass_null_sid=true
-compass_writer_fix=true
# 如需修改jsf别名请删除该分组,并在九数重新部署
# 测试场景别名加 -test 后缀，避免注册到生产别名
# 对照部署（comparison）时按实例区分：base/stage 各自别名
-platform={JSF_ALIAS}
-tf_warmup_data_nums=10
-async_threads=4
-max_slice_num=10
-tf_inter_op_parallelism_threads=12
-tf_intra_op_parallelism_threads=12
# jsf service
-support_jsf_telnet=true
-jsf_protocol_server_iface=com.jd.NineNService.Predictor
-jsf_protocol_server_alias={JSF_ALIAS}
-jsf_protocol_server_port={PORT}
--jsf_alias={JSF_ALIAS}
--server_cluster=ht
--use_cluster_limiter=false
# ducc config（本地 allinone 部署关闭 DUCC，回退本地 conf 文件）
--enable_ucc=false
--conf_path=./conf
--conf_ratelimit_file=ratelimit.json
--permits_percentage=0.4
--default_qps_benchmark=1000
--undef_qps_benchmark=1000
--update_interval=2


-jdbg_enable_flag=false

--jsf_appid=0
--jsf_appname=xtask-ctr-test-predictor

--batch_size=100
--max_concurrency=32
--extend_common_feature_support=true
--model_memory_cost_ratio=1.0
--model_loading_parallel_max=1
--async_threads=8

# batch_bucket表示gpu推理的分桶数，对于proxy分片场景，配置为单个片大小，对于4合1或item本地化部署，配置为最大打分数量和降级打分数量例如：1000,200
--batch_bucket=1
# 大部分模型开启cuda_graph会有性能提升，少部分模型可能无法开启或者开启后性能下降，需要根据预发测试结果配置
--enable_cuda_graph=true
# 机器数量少的情况下可以按照分片数量酌情提高，不建议超过16
--per_device_stream_count=9

# 业务域，会和模型拼接到一起用于 redis 存储的 key，vm 和 ps 里都要设置且保持一致
# @test@0 为测试占位值；启用 remoteps(enable_vvm=true) 时需通过 extensiable_param 覆盖
--business_domain=pred-fundscale-unified@test@0

# 这个默认可以配置false，现在没有ragged tensor需要复制的
--extend_common_ragged_tensor=false
# 必须是整图common优化的才能配置fasle
--extend_common_feature_support=true

# jimdb 配置（默认预发 space，与生产物理隔离）：
# enable_vvm=false 时 predictor 不使用 jimdb（模型从本地路径加载），
# 但 SDK 后台拓扑同步线程仍会连接 cfs.jim.jd.local，属正常行为。
# 启用 remoteps(enable_vvm=true) 时，predictor 从 jimdb 读取模型版本指针，
# 需连生产 space 时通过 9n_predictor_extensiable_param 覆盖。
# jimdb SDK 在 jimdb_unix_socket_root_path 为空时按 CWD 相对路径
# ./bin/ 拼接 socket 绝对路径，容器内部署目录过深会超出 unix socket
# sun_path 108 字节上限，SDK 直接拒绝创建 client
# （"manager unix sock path is too length"）→ init vvm failed。
# 故显式指定短路径 /tmp/jimdb，并在启动前 mkdir + 复制发布包 bin/
# （SDK 依赖 bin/ 内二进制，见 6.1 节）。
--jimdb_space_id=28531
--jimdb_token=3451446873081173308
--jimdb_cfs_url=cfs.jim.jd.local
--jimdb_unix_socket_root_path=/tmp/jimdb
--ps_multi_model=true
# enable_vvm 生产多机 PS+VM 架构开启；单机测试场景关闭。
# allinone 部署 remoteps 时可通过 9n_predictor_extensiable_param 覆盖为 true
--enable_vvm=false

--model_loading_parallel_max=1

# 查询ps进行key去重
--ps_unique_key=true
# 查询ps超时时间，单位:毫秒
--ps_timeout_ms=200
# 查询ps并发线程数
--ps_sub_threads_num=3

# 异常值检测监控，开启后耗时会增长1ms
--enable_check_abnormal_output=false

--bvar_max_dump_multi_dimension_metric_number=102400
--bvar_max_multi_dimension_metric_number=102400

--gpu_model={GPU_MODEL_GFLAG}

# NPU推理需要打开（hardware_type=npu 时自动启用）
--enable_replace_xla_infer_engine_to_ge_infer_engine={ENABLE_GE_INFER_ENGINE}
--op_precision_mode_ini_file=./conf/implmode.ini
--fusion_switch_file=./conf/fusionSwitch.cfg

--enable_onnx=true
--enable_warmup=false
--enable_flatten_batch_size=true
--ge_onnx_use_batch_dim_as_sequence_dim=true
--xla_warmup_nums=10
--stream_execute_timeout_ms=5000
--ai_core_num=12|24
--max_seq_len=4000
--onnx_instance_num=4
--onnx_intra_op_num_threads=16
#--ps_enable_cache=true
#--ps_max_cache_size=100000000

--release_backup_resource=true
--npu_mem_alloc_policy=3
--ps_inverse_index_capacity=131072

GFLAGS_EOF

# 2.2 processor_set.conf
cat > ./conf/processor_set.conf << 'PSET_EOF'
{
  "inference_class_name": "GeneralInference",
  "conf": {
    "general_inference": "./conf/processor.conf",
  }
}
PSET_EOF

# 2.3 processor.conf
cat > ./conf/processor.conf << 'PROC_EOF'
{
  "inference_class_name": "GeneralInference",
  "model_processor": {
    "class_name": "TFModelProcessor",
  }
}
PROC_EOF

# 2.4 jsf-consumer.xml
# predictor 作为 PS consumer 需从 JSF 注册中心发现 remoteps
# （alias 格式 {ps_jsf_prefix}-{i}-{n}，由 dict.conf ps_jsf_prefix 拼接）
cat > ./conf/jsf-consumer.xml << 'JSF_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:jsf="http://jsf.jd.com/schema/jsf">
    <!-- level: 0-5对应trace,debug,info,warning,fatal -->
    <!-- type: console or file  file: 路径+日志文件前缀-->
    <logger level="2" type="file" file="./logs/" file_max_size="1024000" rotation_number="10" autoflush="1"/>
    <!-- 注册到 JSF 注册中心：predictor 别名带 -test 后缀不与生产冲突，
         同时作为 consumer 从注册中心发现 remoteps 服务 -->
    <jsf:registry index="i.jsf.jd.com" timeout="5000" connectTimeout="20000" file="./"/>
</configuration>
JSF_EOF

# 2.5 ratelimit.json（enable_ucc=false 时本地限流配置，对齐 9n-proxy conf/ratelimit.json 格式）
cat > ./conf/ratelimit.json << 'RL_EOF'
{
    "rate_limit_conf_map": {
        "default": {
            "undef_limit_qps": 1000,
            "model_qps_list": []
        }
    }
}
RL_EOF

# 2.6 implmode.ini（算子精度配置，ge.exec.op_precision_mode）
# gflags --op_precision_mode_ini_file=./conf/implmode.ini 无条件引用；
# NPU 场景 GEInitialize 加载本文件设置算子精度模式，缺失会导致
# GEInitialize 返回 -1 → GE 未初始化 → 后续 AddGraph 全部失败。
# GPU/CPU 场景下 GE 引擎未启用，文件存在但不被加载，无副作用。
cat > ./conf/implmode.ini << 'IMPLMODE_EOF'
Conv2D=enable_float_32_execution
GatherV2=high_performance
IMPLMODE_EOF

# 2.7 fusionSwitch.cfg（融合开关配置，ge.fusionSwitchFile）
# gflags --fusion_switch_file=./conf/fusionSwitch.cfg 无条件引用；
# NPU 场景 GEInitialize 加载本文件控制图融合/UB 融合开关，缺失会导致
# GEInitialize 返回 -1。关闭部分融合 pass 对齐生产环境配置，
# 避免特定融合 pass 导致精度或性能问题。
cat > ./conf/fusionSwitch.cfg << 'FUSION_EOF'
{
    "Switch": {
        "GraphFusion": {
            "SubMulConcatFusionPass": "off",
            "softmaxTransFusionPass": "off",
            "ConcatTileFusionPass": "off",
            "InplaceAddRmsNormFusionPass": "off",
            "BatchMatMulV2ReshapeFusionPass": "off"
        },
        "UBFusion": {
            "TbeEltwiseFusionPass": "off",
            "TbeMultiOutputFusionPass": "off",
            "ATbeMatmulElemwiseFusionPass": "off",
            "TbeCommonRules0FusionPass": "off"
        }
    }
}
FUSION_EOF

# 3. 扩展参数（9n_predictor_extensiable_param 透传到 gflags 文件）
# 已存在的参数用 sed 原地更新（避免与上方 heredoc 基础配置重复），
# 不存在的参数追加到末尾
$CTR_EXTENSIABLE_GFLAGS

# 4. 更新模型注册 dict.conf
# 直接写入 {MODEL_PATH}，LocalVersionManager 自行扫描其下数字版本号子目录加载模型。
# DICT_CONF_EXTENSIBLE 占位符（下方 update_interval 行末）非空时渲染为
# dict.conf 扩展字段（JSON 片段），配置入口 9n_predictor_extensiable_param.dict_conf
# 子字典；ps_jsf_prefix 由 9n_remoteps_extensiable_param 反向读取注入
# （remoteps 定义自己的别名，predictor dict.conf 从 remoteps 配置获取），
# remoteps 部署时强制 test 标识（不含 -test/_test 自动追加 -test，与
# remoteps 注册别名同源同规范化）；localps 模式（连生产 PS）
# 保留 predictor 侧原值不强制。
# 为空时替换为空串，dict.conf 保持基础三字段结构。
cat > "${DICT_CONF_FILE}" << EOF
[
  {
    "id": "{MODEL_ID}",
    "path": "{MODEL_PATH}",
    "update_interval": -1{DICT_CONF_EXTENSIBLE}
  }
]
EOF

# 5. 生成 dict.conf 的 md5 校验文件
md5sum ./conf/dict.conf > "${DICT_CONF_STATUS_FILE}"

# 5.1 设置动态库搜索路径：发布包 lib/ 含二进制依赖的共享库，
# cd 到 RUNTIME_DIR 后需显式导出，否则报 cannot open shared object file；
# 先于硬件分支设置，GPU 分支的 ${LD_LIBRARY_PATH} 会保留此路径
export LD_LIBRARY_PATH="{BIN_PATH}/lib:${LD_LIBRARY_PATH}"

# 6. 设置运行环境（按硬件类型 hardware_type）
# GPU: LD_LIBRARY_PATH 对齐 cuda12.8 镜像:
#   /usr/local/cuda/lib64      -> CUDA 12.8 运行时库
#   /usr/local/TensorRT/lib    -> TensorRT 11.2.1.2 运行时库
#   ${LD_LIBRARY_PATH}         -> 保留镜像 ENV 已设置的 gcc/torch/cudnn 路径
# NPU: source Ascend toolkit 环境变量（CANN 运行时库）
# CPU: 无设备相关环境变量
if [ "{HARDWARE_TYPE}" = "gpu" ]; then
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/TensorRT/lib:/usr/lib64:${LD_LIBRARY_PATH}"
    export CUDA_VISIBLE_DEVICES="{VISIBLE_DEVICES}"
elif [ "{HARDWARE_TYPE}" = "npu" ]; then
    if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    else
        echo "WARNING: Ascend toolkit not found at /usr/local/Ascend/ascend-toolkit/set_env.sh"
    fi
    export ASCEND_RT_VISIBLE_DEVICES="{VISIBLE_DEVICES}"
    # CANN TBE (Tensor Boost Engine) 内置 tvm 依赖 Python 包 decorator/sympy 等；
    # 镜像若未预装，import tvm 失败 → TBE 初始化失败 → GEInitialize 报 4294967295。
    # 依赖清单对齐 9n-deploy-tools ctr-predictor NPU Dockerfile，仅缺失时安装。
    if ! python3 -c "import decorator" 2>/dev/null; then
        echo "Installing CANN TBE Python dependencies (decorator missing)..."
        pip3 install --no-cache-dir -i http://mirrors.jd.com/pypi/web/simple \
            --trusted-host mirrors.jd.com \
            decorator sympy scipy attrs psutil absl-py \
            || echo "WARNING: TBE dependency install failed; GEInitialize may fail (4294967295)"
    fi
fi

# 6.1 jimdb SDK socket 前置条件：复制发布包 bin/ 到短路径 /tmp/jimdb
# jimdb C SDK 依赖 bin/ 内二进制生成 jimdb_unix_socket；对照实例
# RUNTIME_DIR 与发布包解压目录分离，且绝对路径可能超出 sun_path
# 108 字节限制，故统一复制到 /tmp/jimdb（gflags 已显式指定该路径）。
rm -rf /tmp/jimdb
mkdir -p /tmp/jimdb
cp -a "{BIN_PATH}/bin" /tmp/jimdb/bin

# 7. 启动 9n_predictor_server（后台运行，对齐 xllm 模板启动模式）
# scheduler 的 exec_in_container 同步执行本脚本，若二进制前台运行，
# 服务进程永不退出，exec 将阻塞至 startup_timeout。后台启动 + 日志重定向
# 后脚本立即退出，scheduler 通过 /brpc_metrics 轮询检测就绪。
echo "Starting 9n_predictor_server on port {PORT}..."
nohup "${PREDICTOR_BIN}" --flagfile=./conf/9n_predictor_server.gflags \
    > ./logs/9n_predictor_server.log 2>&1 &
PREDICTOR_PID=$!
echo "${PREDICTOR_PID}" > ./logs/9n_predictor_server.pid
echo "9n_predictor_server started in background (PID: ${PREDICTOR_PID})"
echo "Log: ./logs/9n_predictor_server.log"

# 短暂等待后检查进程是否立即退出（配置错误/端口占用等）
sleep 2
if ! kill -0 "${PREDICTOR_PID}" 2>/dev/null; then
    echo "ERROR: 9n_predictor_server exited immediately (PID ${PREDICTOR_PID})."
    echo "=== Last 50 lines of log ==="
    tail -n 50 ./logs/9n_predictor_server.log 2>/dev/null || echo "(no log output)"
    exit 1
fi
echo "Startup script completed, waiting for /brpc_metrics readiness..."