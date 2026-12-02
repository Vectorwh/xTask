#!/bin/bash
# 9n_remoteps 服务启动脚本
# 由 xtask/serv_fmk/ctr_serv/generate_ctr_serv.py 自动生成
#
# gflags 配置对齐生产 ps-fundscale-unified 典型配置。
# 分片参数：-ps_id={SHARD_INDEX}、-ps_count={SHARD_COUNT}，
# 由分片展开机制自动替换（shard_count>1 时每分片独立容器）。
# platform 别名格式 {PS_JSF_PREFIX}（二进制自动追加 -{ps_id}-{ps_count}），
# 最终注册别名 {PS_JSF_PREFIX}-{SHARD_INDEX}-{SHARD_COUNT}，
# 与 predictor dict.conf 中 ps_jsf_prefix 拼接的发现别名一致；
# PS_JSF_PREFIX 强制 test 标识（不含 -test/_test 时自动追加 -test），
# 防止注册别名与生产 PS 冲突（生产流量打到测试机器）；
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
# 防御：二进制无执行权限时尝试修复（发布包解压可能丢失 +x 位）
if [ ! -x "${REMOTEPS_BIN}" ]; then
    echo "WARN: remoteps binary not executable, chmod +x ${REMOTEPS_BIN}"
    chmod +x "${REMOTEPS_BIN}" || {
        echo "ERROR: failed to chmod +x ${REMOTEPS_BIN}"
        exit 1
    }
fi

# 运行时目录：服务专属子目录，避免 allinone 多服务共享任务输出目录时
# conf/logs 互相覆盖；RUNTIME_DIR_NAME 由生成侧计算——
# 非对照实例 9n_remoteps-{SHARD_INDEX}（分片隔离）；
# 对照实例 9n_remoteps-{role}[-{idx}]（role 隔离 + 多分片隔离，
# 如 9n_remoteps-base-0），确保 comparison separate 模式多分片时
# base/stage 各分片运行时目录互不冲突（gflags 各分片 ps_id 不同，
# 不能共用同一 gflags 文件）。
RUNTIME_DIR="./{RUNTIME_DIR_NAME}"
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
# JSF 别名：二进制自动在 -platform 后追加 -{ps_id}-{ps_count}，
# 最终注册别名 {PS_JSF_PREFIX}-{SHARD_INDEX}-{SHARD_COUNT}（如 pred-gp-g36281m115486-ht-test-0-2），
# 与 predictor dict_conf 中 ps_jsf_prefix 拼接的发现别名 {ps_jsf_prefix}-{i}-{n} 一致；
# PS_JSF_PREFIX 由 generate_ctr_serv.py 从 9n_remoteps_extensiable_param 解析注入，
# 强制 test 标识（不含 -test/_test 自动追加 -test，防生产别名冲突）
-platform={PS_JSF_PREFIX}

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
# 默认使用预发 jimdb space（space_id=28531），与生产 space（15181）物理隔离；
# 需连生产 space 时通过 9n_remoteps_extensiable_param 覆盖。
# jimdb SDK 在 jimdb_unix_socket_root_path 为空时按 CWD 相对路径 ./bin/
# 拼接 socket 绝对路径，容器内部署目录过深会超出 unix socket sun_path
# 108 字节上限，SDK 直接拒绝创建 client（"manager unix sock path is too
# length"）→ Init Version Manager Singleton fail。故显式指定短路径。
-jimdb_space_id=28531
-jimdb_token=3451446873081173308
-jimdb_cfs_url=cfs.jim.jd.local
-jimdb_unix_socket_root_path=/tmp/jimdb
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

# 2.1 jsf-consumer.xml（remoteps 作为 PS provider 需注册 JSF 注册中心，
# predictor 通过 ps_jsf_prefix 拼接 alias 从注册中心发现 remoteps）
cat > ./conf/jsf-consumer.xml << 'JSF_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:jsf="http://jsf.jd.com/schema/jsf">
    <logger level="2" type="file" file="./logs/" file_max_size="1024000" rotation_number="10" autoflush="1"/>
    <!-- 注册到 JSF 注册中心：alias 为 {PS_JSF_PREFIX}-{i}-{n} 格式（-test 无关），
         不会与生产别名冲突；predictor 通过同一注册中心发现本服务 -->
    <jsf:registry index="i.jsf.jd.com" timeout="5000" connectTimeout="20000" file="./"/>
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
# 直接写入 {MODEL_PATH}，LocalVersionManager 自行扫描其下数字版本号子目录加载模型。
cat > ./conf/version_manager.conf << EOF
[
  {
    "id": "{MODEL_ID}",
    "updateInterval": -1,
    "path": "{MODEL_PATH}",
    "cfsPath": "{MODEL_PATH}",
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

# 3.2 jimdb SDK socket 前置条件：复制发布包 bin/ 到短路径 /tmp/jimdb
# jimdb C SDK 依赖 bin/ 内二进制生成 jimdb_unix_socket；remoteps 是
# jimdb 存储后端的参数服务器，强依赖 jimdb 连接。分片实例 RUNTIME_DIR
# 与发布包解压目录分离，且绝对路径可能超出 sun_path 108 字节限制，
# 故统一复制到 /tmp/jimdb（gflags 已显式指定该路径，对齐 predictor 6.1 节）。
rm -rf /tmp/jimdb
mkdir -p /tmp/jimdb
cp -a "${REMOTEPS_HOME}/bin" /tmp/jimdb/bin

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