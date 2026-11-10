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
# 启动时在当前目录（xTask outputs 任务目录）conf/ 下生成

set -e

# 二进制路径：9n-predictor 仓库编译产物（bazel build 输出），
# 在容器内 /workspace/9n-predictor/ 下（对齐 run.sh 的 REPO_DIR 布局）。
# 结构: {CTR_HOME}/{PREDICTOR_BINS_PATH}/bin/9n_predictor_server
# 无 gpu_bin/cpu_bin 子目录，GPU/CPU 由编译参数 -g 决定
BIN_PATH="{CTR_HOME}/{PREDICTOR_BINS_PATH}"
PREDICTOR_BIN="${BIN_PATH}/bin/9n_predictor_server"

if [ ! -f "${PREDICTOR_BIN}" ]; then
    echo "ERROR: predictor binary not found: ${PREDICTOR_BIN}"
    exit 1
fi

# 运行时目录即脚本当前目录（xTask outputs 任务目录，如
# /workspace/outputs/ctr_model_acc_perf），由 scheduler 的
# "cd {output_dir}; bash start_ctr_serv.sh" 保证。
# conf/logs 等运行时文件在此生成，不污染 bazel 编译产物目录。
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

# 2.1 9n_predictor_server.gflags
cat > "${GFLAG_FILE}" << 'GFLAGS_EOF'
-port={PORT}
-dict_conf=./conf/dict.conf
-processor_conf=./conf/processor_set.conf
-num_threads=32
-log_dir=./logs
-logbufsecs=0
-use_multi_inference=false
-jsf_consumer_file=./conf/jsf-consumer.xml
-jsf_support=true
-jsf_iface=com.jd.NineNService.Predictor
-compass_log_ratio=1000
-compass_writer=true
-compass_null_sid=true
-compass_writer_fix=true
-platform=predictor-shipin-test
-tf_warmup_data_nums=10
-batch_size=100
-async_threads=4
-max_slice_num=10
-extend_common_feature_support=false
-tf_inter_op_parallelism_threads=20
-tf_intra_op_parallelism_threads=20
# jsf service
-support_jsf_telnet=true
-jsf_protocol_server_iface=com.jd.NineNService.Predictor
-jsf_protocol_server_alias=predictor-shipin-test
-jsf_protocol_server_port=8010
# ducc config
--enable_ucc=false
--ducc_application=_DUCC_JDOS_APP_
--conf_ucc_readtoken=_DUCC_TOKEN_
--ducc_name_space=_DUCC_NAMESPACE_
--conf_ucc_config=_DUCC_CONFIG_
--ducc_profile=_DUCC_ENV_
--ducc_protocol=http
--ducc_refresh_ms=50000
--conf_ucc_model_key=predictor_model_list

# rate limiter config
--max_concurrency=16
--conf_ucc_limiter_key=predictor_rate_limit_qps
--default_ratelimit_qps=5000
--default_max_qps=1000
--default_permits_percentage=0.8

-jdbg_enable_flag=false

--jsf_appid=1452321
--jsf_appname=jdos_predictor-gp-pay-page

--ducc_application=jdos_predictor-gp-pay-page
--conf_ucc_readtoken=0783d2a5ba324e33a4da5aa732b7d40c
--ducc_name_space=gp_pay_page_9n_ctr
--conf_ucc_config=predictor_pay_page
--ducc_profile=prod
--batch_size=128
--batch_bucket=128
--num_threads=20
--async_threads=8
--tf_inter_op_parallelism_threads=20
--tf_intra_op_parallelism_threads=20
--max_concurrency=32
--tf_warmup_batchsize=20
--tf_warmup_data_nums=20
--extend_common_ragged_tensor=false
--model_memory_cost_ratio=1.5
--conf_ucc_ratelimit_key=predictor_rate_limit

-enable_multi_context=false
-enable_cuda_graph=true
-per_device_context_count=2
--per_device_stream_count=6
--trt_instance_num=16

--gpu_model={GPU_MODEL_GFLAG}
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
cat > ./conf/jsf-consumer.xml << 'JSF_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <!-- level: 0-5对应trace,debug,info,warning,fatal -->
    <!-- type: console or file  file: 路径+日志文件前缀-->
    <logger level="2" type="file" file="./logs/" file_max_size="1024000" rotation_number="10" autoflush="1"/>
    <!-- timeout: 方法超时 bak: 本地备份路径 -->
    <!-- 配置注册中心直连连 address="192.168.150.119:40660,192.168.150.121:40660" -->
    <jsf:registry index="i.jsf.jd.com" timeout="5000" connectTimeout="20000" file="./" />
</configuration>
JSF_EOF

# 3. 扩展参数（serving_extensiable_param 透传到 gflags 文件）
# 已存在的参数用 sed 原地更新（避免与上方 heredoc 基础配置重复），
# 不存在的参数追加到末尾
$CTR_EXTENSIABLE_GFLAGS

# 4. 更新模型注册 dict.conf
# 模型数据目录自动探测：优先 {MODEL_PATH}/{MODEL_ID}（模型在子目录），
# 不存在则回退 {MODEL_PATH}（模型数据直接在 model_path 下）
MODEL_DATA_PATH="{MODEL_PATH}/{MODEL_ID}"
if [ ! -d "${MODEL_DATA_PATH}" ]; then
    MODEL_DATA_PATH="{MODEL_PATH}"
fi

cat > "${DICT_CONF_FILE}" << EOF
[
  {
    "id": "{MODEL_ID}",
    "path": "${MODEL_DATA_PATH}"
  }
]
EOF

# 5. 生成 dict.conf 的 md5 校验文件
md5sum ./conf/dict.conf > "${DICT_CONF_STATUS_FILE}"

# 6. 设置运行环境（GPU 模式）
# LD_LIBRARY_PATH 对齐 cuda12.8 镜像:
#   /usr/local/cuda/lib64      -> CUDA 12.8 运行时库
#   /usr/local/TensorRT/lib    -> TensorRT 11.2.1.2 运行时库
#   ${LD_LIBRARY_PATH}         -> 保留镜像 ENV 已设置的 gcc/torch/cudnn 路径
if [ "{GPU_MODE}" = "true" ]; then
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/TensorRT/lib:/usr/lib64:${LD_LIBRARY_PATH}"
    export CUDA_VISIBLE_DEVICES="{VISIBLE_DEVICES}"
fi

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