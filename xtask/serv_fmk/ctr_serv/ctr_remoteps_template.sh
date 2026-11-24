#!/bin/bash
# 9n_remoteps 服务启动脚本
# 由 xtask/serv_fmk/ctr_serv/generate_ctr_serv.py 自动生成
#
# gflags 配置对齐生产 ps-fundscale-unified 典型配置。
# 分片参数：-ps_id={SHARD_INDEX}、-ps_count={SHARD_COUNT}，
# 由分片展开机制自动替换（shard_count>1 时每分片独立容器）。
# 测试场景 platform 默认加 -test 后缀，避免注册到生产别名；
# 可通过 9n_remoteps_extensiable_param 覆盖任意 gflags 参数。
#
# 就绪检测：HTTP GET /brpc_metrics 返回 200（brpc 内置端点）

set -e

# 二进制路径：remoteps 镜像内安装路径，通过 REMOTEPS_HOME 配置
REMOTEPS_HOME="{REMOTEPS_HOME}"
REMOTEPS_BIN="${REMOTEPS_HOME}/bin/9n_predictor_ps"

if [ ! -f "${REMOTEPS_BIN}" ]; then
    echo "ERROR: remoteps binary not found: ${REMOTEPS_BIN}"
    exit 1
fi

# 运行时目录：服务专属子目录，避免 allinone 多服务共享任务输出目录时
# conf/logs 互相覆盖；带 {SHARD_INDEX} 确保多分片部署时各分片 gflags 隔离
# （各分片 ps_id 不同，不能共用同一 gflags 文件）。
RUNTIME_DIR="./9n_remoteps-{SHARD_INDEX}"
mkdir -p "${RUNTIME_DIR}"
cd "${RUNTIME_DIR}"
GFLAG_FILE="./conf/9n_remoteps.gflags"

# 1. 清理旧运行时目录（对齐 predictor/proxy/featureserver 模板）
elements=("./logs" "./jsf" "./conf")
for element in "${elements[@]}"; do
  if [ -d "$element" ]; then
    rm -rf "$element"
  fi
done
mkdir -p ./logs ./jsf ./conf

# 2. 生成 9n_remoteps.gflags（对齐生产 ps-fundscale-unified 典型配置）
# 分片参数 ps_id/ps_count 由模板占位符替换：
#   shard_count=1 时 ps_id=0, ps_count=1（单分片即完整 PS）
#   shard_count=N 时每分片 ps_id=idx, ps_count=N
cat > "${GFLAG_FILE}" << 'GFLAGS_EOF'
-port={PORT}
-num_threads=32
-log_dir=./logs
-logbufsecs=0
-logtostderr=false
-use_multi_inference=false
# jsf_consumer_file 相对 CWD（RUNTIME_DIR）解析，需带 ./conf/ 前缀；
# 二进制不与 conf_path 拼接（同 predictor，日志证据：报文件名原样 cannot open file）
-jsf_consumer_file=./conf/jsf-consumer.xml
-jsf_support=true

-jsf_iface=com.jd.NineNService.Predictor
# 测试场景别名加 -test 后缀，避免注册到生产别名
-platform=pred-gp-g36281m115486-ht-test

-compass_log_ratio=1000
-compass_writer=true
-compass_null_sid=true
-compass_writer_fix=true
-compass_file_suffix=ps_compass
-version_manager_conf_path=./conf/version_manager.conf
-normal_guard=false
-version_placeholder=VER

-ps_id={SHARD_INDEX}
-ps_count={SHARD_COUNT}

-append_file_name=false
# jimdb 配置（强依赖）：remoteps 是 jimdb 存储后端的参数服务器，启动时必须连接
# jimdb 添加 storage space，连接失败会导致 "Init Version Manager Singleton fail!" 进程退出。
# 复用生产 jimdb space（space_id=15181），测试数据通过 business_domain=@test@0 与生产
# @pro@1786198555 隔离（jimdb key 按 business_domain:model_name 拼接），不会污染生产数据。
-jimdb_space_id=15181
-jimdb_token=2855592146199021307
-jimdb_cfs_url=cfs.jim.jd.local
-parallel_control=16
-signal_api_user=9n_model
-signal_api_token=288f4eb1
-build_model_version=202203251352

--jsf_appid=0
--jsf_appname=xtask-ctr-test-remoteps

# 业务域名，用于拼接 redis 存储的 key，格式： business_domain:model_name
# @test@0 为测试占位值；需与 predictor 的 business_domain 保持一致
--business_domain=pred-fundscale-unified@test@0
--server_cluster=ht
--ps_multi_model=true

--ps_unique_key=true
--ps_timeout_ms=20
--ps_sub_threads_num=3
GFLAGS_EOF

# 2.1 jsf-consumer.xml（对齐 predictor/proxy/featureserver 模板）
cat > ./conf/jsf-consumer.xml << 'JSF_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <logger level="2" type="file" file="./logs/" file_max_size="1024000" rotation_number="10" autoflush="1"/>
    <!-- allinone 本地部署不注册 JSF 注册中心，避免测试服务污染生产环境 -->
    <!-- 需要跨机服务发现时，通过 extensiable_param 注入测试注册中心地址 -->
</configuration>
JSF_EOF

# 2.2 version_manager.conf（remoteps 模型注册配置，强依赖）
# ps_multi_model=true 时二进制按 JSON 数组解析本文件，遍历元素注册模型；
# 空对象 {} 会导致 document.Size()=0 → 零模型注册 → Init() 无限重试（10s 间隔）。
# 字段名用 camelCase（protobuf JSON 映射），对齐源码 conf/version_manager.conf 示例：
#   id: 模型 ID，必须与 predictor 写入 jimdb 的 model_id 一致（key 格式 business_domain:model_id）
#   updateInterval: 版本更新间隔（秒），-1 表示不自动更新（测试场景静态模型）
#   path: 模型数据根目录
#   cfsPath: 模型数据目录，LocalVersionManager 扫描其下数字版本号子目录加载模型
#   dataClassName: 数据管理器类名，SparseTable 对应稀疏参数表
# 模型数据目录自动探测（remoteps 的 LocalVersionManager 扫描 cfsPath 下
# 纯数字命名的子目录作为版本号，从中加载模型文件）：
# 第一阶段——定位版本目录（含 tf_models/ 的目录），每步验证目录存在：
# 1. {MODEL_PATH}/tf_models 存在 → {MODEL_PATH} 即版本目录
# 2. {MODEL_PATH} basename 为 tf_models 且自身存在 → 父目录为版本目录
# 3. {MODEL_PATH}/{MODEL_ID}/tf_models 存在 → {MODEL_PATH}/{MODEL_ID} 为版本目录
# 4. {MODEL_PATH}/{MODEL_ID} 存在 → 取该目录
# 5. {MODEL_PATH} 本身存在 → 取该目录
# 6. 回退：{MODEL_PATH} 形如 <root>/<version>/tf_models 且该路径不存在时，
#    尝试 <root>/tf_models（YAML 按生产结构填写但测试机为扁平结构）
# 第二阶段——确保 path/cfsPath 下存在数字版本号子目录：
# - 版本目录名纯数字（如 20261025123225299）→ 取父目录（模型根目录），
#   LocalVersionManager 从中扫描到该版本号子目录
# - 版本目录名非数字（扁平结构）→ 在运行时目录下创建真实目录伪造数字
#   版本号子目录，内部对模型文件/子目录逐个建符号链接（LocalVersionManager
#   只认真实目录，符号链接会被拒绝）
VERSION_DIR=""
if [ -d "{MODEL_PATH}/tf_models" ]; then
    VERSION_DIR="{MODEL_PATH}"
elif [ "$(basename "{MODEL_PATH}")" = "tf_models" ] && [ -d "{MODEL_PATH}" ]; then
    VERSION_DIR="$(dirname "{MODEL_PATH}")"
elif [ -d "{MODEL_PATH}/{MODEL_ID}/tf_models" ]; then
    VERSION_DIR="{MODEL_PATH}/{MODEL_ID}"
elif [ -d "{MODEL_PATH}/{MODEL_ID}" ]; then
    VERSION_DIR="{MODEL_PATH}/{MODEL_ID}"
elif [ -d "{MODEL_PATH}" ]; then
    VERSION_DIR="{MODEL_PATH}"
elif [ "$(basename "{MODEL_PATH}")" = "tf_models" ]; then
    _MODEL_ROOT_GUESS="$(dirname "$(dirname "{MODEL_PATH}")")"
    if [ -d "${_MODEL_ROOT_GUESS}/tf_models" ]; then
        VERSION_DIR="${_MODEL_ROOT_GUESS}"
    fi
fi

if [ -z "${VERSION_DIR}" ]; then
    echo "ERROR: model_path not found or no model files: {MODEL_PATH}" >&2
    exit 1
fi

if [[ "$(basename "${VERSION_DIR}")" =~ ^[0-9]+$ ]]; then
    MODEL_DATA_PATH="$(dirname "${VERSION_DIR}")"
else
    # 扁平结构：创建真实目录伪造数字版本号子目录供 LocalVersionManager 扫描。
    # LocalVersionManager 只认真实目录（readdir d_type=DT_DIR），符号链接
    # （DT_LNK）会被拒绝并报 "update_version dir is not version_number"，
    # 故版本号目录必须是真实目录，内部对模型文件/子目录逐个建符号链接。
    MODEL_LINK_ROOT="$(pwd)/model_versions"
    rm -rf "${MODEL_LINK_ROOT}"
    mkdir -p "${MODEL_LINK_ROOT}/00000000000000000"
    for _item in "${VERSION_DIR}"/*; do
        [ -e "${_item}" ] || continue
        ln -sfn "${_item}" "${MODEL_LINK_ROOT}/00000000000000000/$(basename "${_item}")"
    done
    MODEL_DATA_PATH="${MODEL_LINK_ROOT}"
fi
echo "INFO: model detection: VERSION_DIR=${VERSION_DIR} MODEL_DATA_PATH=${MODEL_DATA_PATH}"

cat > ./conf/version_manager.conf << EOF
[
  {
    "id": "{MODEL_ID}",
    "updateInterval": -1,
    "path": "${MODEL_DATA_PATH}",
    "cfsPath": "${MODEL_DATA_PATH}",
    "dataClassName": "SparseTable"
  }
]
EOF

# 3. 扩展参数注入（9n_remoteps_extensiable_param 覆盖 gflags）
# 已存在的参数用 sed 原地更新，不存在的追加到末尾
$CTR_EXTENSIABLE_GFLAGS

# 3.1 设置动态库搜索路径：发布包 lib/ 含二进制依赖的共享库，
# cd 到 RUNTIME_DIR 后需显式导出，否则报 cannot open shared object file
export LD_LIBRARY_PATH="${REMOTEPS_HOME}/lib:${LD_LIBRARY_PATH}"

# 4. 后台启动 9n_remoteps（对齐 predictor/proxy/featureserver 模板）
# scheduler 同步执行本脚本，二进制前台运行会阻塞 exec；
# 后台启动后脚本立即退出，scheduler 轮询 /brpc_metrics 检测就绪。
echo "Starting 9n_remoteps on port {PORT} (ps_id={SHARD_INDEX}, ps_count={SHARD_COUNT})..."
# 已在 RUNTIME_DIR 中，二进制按相对路径 ./conf ./logs 读取生成的配置；
# 不再 cd REMOTEPS_HOME（否则二进制会读发布包 conf 而非生成的 conf）
nohup "${REMOTEPS_BIN}" --flagfile="${GFLAG_FILE}" \
    > ./logs/9n_remoteps.log 2>&1 &
REMOTEPS_PID=$!
echo "${REMOTEPS_PID}" > ./logs/9n_remoteps.pid
echo "9n_remoteps started in background (PID: ${REMOTEPS_PID})"
echo "Log: ./logs/9n_remoteps.log"

# 短暂等待后检查进程是否立即退出（配置错误/端口占用等）
sleep 2
if ! kill -0 "${REMOTEPS_PID}" 2>/dev/null; then
    echo "ERROR: 9n_remoteps exited immediately (PID ${REMOTEPS_PID})."
    echo "=== Last 50 lines of log ==="
    tail -n 50 ./logs/9n_remoteps.log 2>/dev/null || echo "(no log output)"
    exit 1
fi
echo "Startup script completed, waiting for /brpc_metrics readiness..."