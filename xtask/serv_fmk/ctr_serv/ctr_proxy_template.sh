#!/bin/bash
# 9n_proxy 服务启动脚本
# 由 xtask/serv_fmk/ctr_serv/generate_ctr_serv.py 自动生成
#
# gflags 配置对齐生产 proxy-fundscale-unified 典型配置。
# 测试场景 JSF 别名默认加 -test 后缀，避免注册到生产别名；
# 可通过 9n_proxy_extensiable_param 覆盖任意 gflags 参数。
#
# 就绪检测：HTTP GET /brpc_metrics 返回 200（brpc 内置端点）

set -e

# 二进制路径：proxy 镜像内安装路径，通过 PROXY_HOME 配置
PROXY_HOME="{PROXY_HOME}"
PROXY_BIN="${PROXY_HOME}/bin/9n_proxy_server"

if [ ! -f "${PROXY_BIN}" ]; then
    echo "ERROR: proxy binary not found: ${PROXY_BIN}"
    exit 1
fi
# 防御：二进制无执行权限时尝试修复（发布包解压可能丢失 +x 位）
if [ ! -x "${PROXY_BIN}" ]; then
    echo "WARN: proxy binary not executable, chmod +x ${PROXY_BIN}"
    chmod +x "${PROXY_BIN}" || {
        echo "ERROR: failed to chmod +x ${PROXY_BIN}"
        exit 1
    }
fi

# 运行时目录：服务专属子目录，避免 allinone 多服务共享任务输出目录时
# conf/logs 互相覆盖（后启动服务 rm -rf ./conf 会删掉先启动服务的配置）。
RUNTIME_DIR="./9n_proxy"
mkdir -p "${RUNTIME_DIR}"
cd "${RUNTIME_DIR}"
GFLAG_FILE="./conf/9n_proxy.gflags"

# 1. 清理旧运行时目录（对齐 predictor 模板）
elements=("./logs" "./jsf" "./conf")
for element in "${elements[@]}"; do
  if [ -d "$element" ]; then
    rm -rf "$element"
  fi
done
mkdir -p ./logs ./jsf ./conf

# 2. 生成 9n_proxy.gflags（对齐生产 proxy-fundscale-unified 典型配置）
cat > "${GFLAG_FILE}" << 'GFLAGS_EOF'
################################################################################
# env
--server_cluster=ht
--server_env=test

################################################################################
# server
--port={PORT}
--num_threads_proxy=8
--max_concurrency_proxy=100
--idle_timeout_sec=-1
--logoff_ms=2000

# object pool
--object_pool_low_capacity=16
--object_pool_medium_capacity=512
--object_pool_high_capacity=2048

# thread pool for jimdb
--num_threadpool=4

################################################################################
# static conf
--conf_path=./conf
--conf_timeout_file=timeout.json
--routing_file=routing.json

# 本地 allinone 部署关闭 DUCC，回退本地 conf（routing.json/timeout.json/ratelimit.json/shard.json）
#
# 已知启动日志 ERROR（enable_ucc=false 时的二进制启动时序问题，不影响功能）：
#   1. shard_module.cc: "shard conf json2pb error: ucc shard conf err: model_shard_conf_list:
#      Cannot find field." — shard module 启动时先尝试 UCC 拉取分片配置，UCC 关闭返回空
#      响应导致 json2pb 解析失败，随后回退加载本地 ./conf/shard.json（见 2.5 节）。
#   2. channel_manager.cc: "ChannelManager::AddChannel name is empty, jsf_service:
#      com.jd.NineNService.Feature" — ChannelManager 启动时先尝试 UCC 获取 channel 名称，
#      UCC 关闭返回空名称，随后回退使用 --jsf_featureserver_alias gflag 创建 channel。
#   3. ucc_client.cc: "ucc disable." — INFO 日志，确认 UCC 已关闭。
# 上述 ERROR 均出现在 "ucc disable." INFO 之前，属 UCC 路径的预期失败。
# 验证回退成功：确认其后无新增同类 ERROR，且测试请求可正常路由到 predictor/featureserver。
--enable_ucc=false

################################################################################
# qps rate limit
--permits_percentage=0.95
--default_qps_benchmark=1000
--undef_qps_benchmark=1000

# timeout ms & retry
--total_timeout_ms=100
--max_retry=1

# jsf common setting
# jsf_consumer_file 由二进制与 --conf_path 拼接解析（日志证据：
# ./conf/ + ./conf/jsf-consumer.xml = ./conf/./conf/jsf-consumer.xml cannot open file），
# 因此只写文件名，由 --conf_path=./conf 提供目录前缀
--jsf_consumer_file=jsf-consumer.xml
--jsf_iface=com.jd.NineNService.Proxy
# 测试场景别名加 -test 后缀，避免注册到生产别名
--jsf_alias=proxy-fundscale-unirank-ht-test
# brpc jsf related
--jsf_protocol_server_iface=com.jd.NineNService.Proxy
--jsf_protocol_server_alias=proxy-fundscale-unirank-ht-test
--jsf_protocol_server_port={PORT}
--support_jsf_telnet=true

# jsf fserving
--jsf_featureserver_service=com.jd.NineNService.Feature
# featureserver JSF 别名（ChannelManager 创建 channel 需要，缺失报 name is empty）
# 对齐 ctr_featureserver_template.sh 的 --platform
--jsf_featureserver_alias=fs-fundscale-unirank-combo-ht-test

# jsf featuredump
--jsf_featuredump_service=com.jd.NineNService.Feature
--jsf_featuredump_alias=fd_feature_default

# jsf predictor
--jsf_predictor_service=com.jd.NineNService.Predictor

--jsf_appid=0
--jsf_appname=xtask-ctr-test-proxy
################################################################################

# logging
--proxy_minloglevel=0
--logtostderr=0
--log_dir=./logs

# dump request
--dump_req_proto=false
--dump_dir_req_proto=./req_proto
--dump_req_json=false
--dump_dir_req_json=./req_json
--dump_resp_proto=false
--dump_dir_resp_proto=./resp_proto
--dump_resp_json=false
--dump_dir_resp_json=./resp_json

--bvar_monitor_window_size=10
--max_retry=0
--use_cluster_limiter=true

# debug 参数，开启后会将请求 dump 在 Logs 目录下
--enable_dbg=false

--bvar_max_dump_multi_dimension_metric_number=100000
--bvar_max_multi_dimension_metric_number=100000
GFLAGS_EOF

# 2.1 jsf-consumer.xml（对齐 predictor 模板）
cat > ./conf/jsf-consumer.xml << 'JSF_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <logger level="2" type="file" file="./logs/" file_max_size="1024000" rotation_number="10" autoflush="1"/>
    <!-- allinone 本地部署不注册 JSF 注册中心，避免测试服务污染生产环境 -->
    <!-- 需要跨机服务发现时，通过 extensiable_param 注入测试注册中心地址 -->
</configuration>
JSF_EOF

# 2.2 本地路由配置（enable_ucc=false 时 proxy 从 --conf_path 加载）
# routing.json：模型路由到本地 predictor/featureserver 的 JSF 别名
# predictor 别名对齐 ctr_predictor_template.sh 的 --jsf_alias
# featureserver 别名对齐 ctr_featureserver_template.sh 的 --platform
cat > ./conf/routing.json << ROUTING_EOF
{
    "model_routing_conf": [
        {
            "model_name": "{MODEL_ID}",
            "predictor": [
                "pred-fundscale-unirank-ht-8layer-v6-2-test"
            ],
            "fserving": "fs-fundscale-unirank-combo-ht-test"
        }
    ]
}
ROUTING_EOF

# 2.3 本地超时配置（对齐 9n-proxy conf/timeout.json 格式）
cat > ./conf/timeout.json << 'TIMEOUT_EOF'
{
    "model_timeout_conf": [
        {
            "total_timeout_ms": 100,
            "model_list": [
                "{MODEL_ID}"
            ]
        }
    ]
}
TIMEOUT_EOF

# 2.4 本地限流配置（对齐 9n-proxy conf/ratelimit.json 格式）
cat > ./conf/ratelimit.json << 'RATELIMIT_EOF'
{
    "rate_limit_conf_map": {
        "default": {
            "undef_limit_qps": 1000,
            "model_qps_list": []
        },
        "ht": {
            "undef_limit_qps": 1000,
            "model_qps_list": []
        }
    }
}
RATELIMIT_EOF

# 2.5 本地分片配置（shard module 从 --conf_path 加载 shard.json）
# 定义模型分片拓扑：每个模型的分片数及各分片对应的 predictor 别名列表。
# 单分片场景：shard_count=1，predictor 别名对齐 routing.json / predictor 模板。
# 缺失时 proxy 回退 flags settings（日志告警），生成后消除 open file failed。
cat > ./conf/shard.json << SHARD_EOF
{
    "model_shard_conf_list": [
        {
            "model_name": "{MODEL_ID}",
            "shard_count": 1,
            "shard_predictor_alias_list": [
                ["pred-fundscale-unirank-ht-8layer-v6-2-test"]
            ]
        }
    ]
}
SHARD_EOF

# 3. 扩展参数注入（9n_proxy_extensiable_param 覆盖 gflags）
# 已存在的参数用 sed 原地更新，不存在的追加到末尾
$CTR_EXTENSIABLE_GFLAGS

# 3.1 设置动态库搜索路径：发布包 lib/ 含二进制依赖的共享库，
# cd 到 RUNTIME_DIR 后需显式导出，否则报 cannot open shared object file
export LD_LIBRARY_PATH="${PROXY_HOME}/lib:${LD_LIBRARY_PATH}"

# 4. 后台启动 9n_proxy（对齐 predictor 模板：nohup + PID + 立即退出检查）
# scheduler 同步执行本脚本，二进制前台运行会阻塞 exec；
# 后台启动后脚本立即退出，scheduler 轮询 /brpc_metrics 检测就绪。
echo "Starting 9n_proxy on port {PORT}..."
# 已在 RUNTIME_DIR 中，二进制按相对路径 ./conf ./logs 读取生成的配置；
# 不再 cd PROXY_HOME（否则二进制会读发布包 conf 而非生成的 conf）
nohup "${PROXY_BIN}" --flagfile="${GFLAG_FILE}" \
    > ./logs/9n_proxy.log 2>&1 &
PROXY_PID=$!
echo "${PROXY_PID}" > ./logs/9n_proxy.pid
echo "9n_proxy started in background (PID: ${PROXY_PID})"
echo "Log: ./logs/9n_proxy.log"

# 短暂等待后检查进程是否立即退出（配置错误/端口占用等）
sleep 2
if ! kill -0 "${PROXY_PID}" 2>/dev/null; then
    echo "ERROR: 9n_proxy exited immediately (PID ${PROXY_PID})."
    echo "=== Last 50 lines of log ==="
    tail -n 50 ./logs/9n_proxy.log 2>/dev/null || echo "(no log output)"
    exit 1
fi
echo "Startup script completed, waiting for /brpc_metrics readiness..."