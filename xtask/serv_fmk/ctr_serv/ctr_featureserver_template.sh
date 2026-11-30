#!/bin/bash
# 9n_feature_server 服务启动脚本
# 由 xtask/serv_fmk/ctr_serv/generate_ctr_serv.py 自动生成
#
# gflags 配置对齐生产 fs-fundscale-unified 典型配置。
# 测试场景 JSF 别名（platform）默认加 -test 后缀，避免注册到生产别名；
# 可通过 9n_featureserver_extensiable_param 覆盖任意 gflags 参数。
#
# 就绪检测：HTTP GET /brpc_metrics 返回 200（brpc 内置端点）

set -e

# 二进制路径：featureserver 镜像内安装路径，通过 FEATURESERVER_HOME 配置
FEATURESERVER_HOME="{FEATURESERVER_HOME}"
FEATURESERVER_BIN="${FEATURESERVER_HOME}/bin/onefs"

if [ ! -f "${FEATURESERVER_BIN}" ]; then
    echo "ERROR: featureserver binary not found: ${FEATURESERVER_BIN}"
    exit 1
fi
# 防御：二进制无执行权限时尝试修复（发布包解压可能丢失 +x 位）
if [ ! -x "${FEATURESERVER_BIN}" ]; then
    echo "WARN: featureserver binary not executable, chmod +x ${FEATURESERVER_BIN}"
    chmod +x "${FEATURESERVER_BIN}" || {
        echo "ERROR: failed to chmod +x ${FEATURESERVER_BIN}"
        exit 1
    }
fi

# 0. 安装系统依赖：onefs 运行时依赖 libzip，CentOS7 基底镜像可能未预装。
# 幂等：已安装则跳过；容器内通常以 root 运行，sudo 不可用时直接 yum。
if ! rpm -q libzip >/dev/null 2>&1; then
    echo "Installing libzip (onefs runtime dependency)..."
    if command -v sudo >/dev/null 2>&1; then
        sudo yum install -y libzip
    else
        yum install -y libzip
    fi
fi

# 运行时目录：服务专属子目录，避免 allinone 多服务共享任务输出目录时
# conf/logs 互相覆盖（后启动服务 rm -rf ./conf 会删掉先启动服务的配置）。
RUNTIME_DIR="./9n_featureserver"
mkdir -p "${RUNTIME_DIR}"
cd "${RUNTIME_DIR}"
GFLAG_FILE="./conf/9n_feature_server.gflags"

# 1. 清理旧运行时目录（对齐 predictor/proxy 模板）
elements=("./logs" "./jsf" "./conf")
for element in "${elements[@]}"; do
  if [ -d "$element" ]; then
    rm -rf "$element"
  fi
done
mkdir -p ./logs ./jsf ./conf

# 2. 生成 9n_feature_server.gflags（对齐生产 fs-fundscale-unified 典型配置）
cat > "${GFLAG_FILE}" << 'GFLAGS_EOF'
##glog类参数
-log_dir=./logs
-logbuflevel=-1
-logtostderr=false
-logbufsecs=1
-minloglevel=0
-alsologtostderr=true

###服务类参数
#配置类参数
#--feature_defs_path=./conf/feature_def.json
#--onefg_dag_dir=./conf/onefg/dags

#--model_name=tongcheng_test
--fs_config_path=./conf/fs_config.json

--onefg_dynamic_lib_path={FEATURESERVER_HOME}/lib/libfg.so

--data_center_timeout_ms=60
--limit_qps=500
--max_concurrency=32

# jsf参数
--jsf_config_xml_file=./conf/jsf-consumer.xml
--jsf_appid=0
--jsf_appname=xtask-ctr-test-featureserver

--user_service_jsf_interface=com.jd.datacenter.api.UserService
--user_service_jsf_alias=userServiceProvider-golden_process-ht-prod

--item_service_jsf_interface=com.jd.datacenter.api.ItemService
--item_service_jsf_alias=itemServiceProvider-golden_process-ht-prod

--jsf_protocol_server_iface=com.jd.NineNService.Feature
# 测试场景别名加 -test 后缀，避免注册到生产别名
--platform=fs-fundscale-unirank-combo-ht-test

--support_jsf_telnet=true
#--data_service_pos_id=0
--data_service_token_id=10ad6cee968342b6963e5e925ab870c7

--calculator_slice_size=10000
--extractor_slice_size=100
--max_slice_num=100

--port={PORT}
--brpc_use_protobuf_arena_in_processrpcrequest=true

# jdbg
--jdbg_data_dir=./jdbg
--jdbg_enable_flag=false

#ducc（本地 allinone 部署关闭 DUCC，通过 enable_fs_hot_update 读取本地 fs_config.json）
--enable_ucc=false

# ducc特征配置key（enable_ucc=false 时不使用）
#--onefs_conf_ucc_key=onefs_config
# 读取本地fs_config，优先级高于ducc
--enable_fs_hot_update=true
# A_B为item侧交叉实体时，B必须为item侧，A由此参数控制来自common还是item
--combine_key_from_item=false
# 单实体请求时，强制使用raw_feature携带的id替代identity
--use_query_ids_in_request=true
# 分片查询item-service时，允许失败的分片数，设为1可防止偶发的item-service超时（失败片fg填默认值）
--tolerable_item_query_failed_shards=1

--bvar_max_dump_multi_dimension_metric_number=102400
--bvar_max_multi_dimension_metric_number=102400
--trans_var_len_single_value_as_ragged=true
--print_empty_feature_id=false
GFLAGS_EOF

# 2.1 jsf-consumer.xml（对齐 predictor/proxy 模板）
cat > ./conf/jsf-consumer.xml << 'JSF_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <logger level="2" type="file" file="./logs/" file_max_size="1024000" rotation_number="10" autoflush="1"/>
    <!-- allinone 本地部署不注册 JSF 注册中心，避免测试服务污染生产环境 -->
    <!-- 需要跨机服务发现时，通过 extensiable_param 注入测试注册中心地址 -->
</configuration>
JSF_EOF

# 2.2 fs_config.json（featureserver 模型配置，强依赖）
# enable_fs_hot_update=true 时二进制解析本文件注册模型特征提取器；
# 空对象 {} 缺少 modelConfigs 键，导致 "parse json failed: key not found,
# key=model_configs" 启动失败（onefs_resource.cc 解析报错）。
# 字段对齐生产 fs_config.json 结构（camelCase）：
#   modelName: 模型名称，与 predictor/remoteps 的 MODEL_ID 一致
#   extractorConfig.featureDefLocalPath: feature_def.json 路径
#   extractorConfig cache 参数: 对齐生产值（缓存关闭，测试场景无需缓存）
#   fgConfig.dagsLocalPath: FG DAG 目录路径
#   fgConfig.is_tensor_response: false（返回原始特征而非 tensor）
# 模型数据目录自动探测（featureserver 定位版本目录用于 feature_def.json/dags，
# 与 predictor/remoteps 不同：后者的 LocalVersionManager 需要模型根目录）：
# 1. {MODEL_PATH}/tf_models 存在 → model_path 已是版本目录
# 2. {MODEL_PATH} basename 为 tf_models → 取父目录
# 3. {MODEL_PATH}/{MODEL_ID}/tf_models 存在 → 模型在 {MODEL_ID} 子目录下
# 4. 回退 {MODEL_PATH}/{MODEL_ID}，再回退 {MODEL_PATH}
MODEL_DATA_PATH="{MODEL_PATH}"
if [ -d "{MODEL_PATH}/tf_models" ]; then
    MODEL_DATA_PATH="{MODEL_PATH}"
elif [ "$(basename "{MODEL_PATH}")" = "tf_models" ]; then
    MODEL_DATA_PATH="$(dirname "{MODEL_PATH}")"
elif [ -d "{MODEL_PATH}/{MODEL_ID}/tf_models" ]; then
    MODEL_DATA_PATH="{MODEL_PATH}/{MODEL_ID}"
elif [ -d "{MODEL_PATH}/{MODEL_ID}" ]; then
    MODEL_DATA_PATH="{MODEL_PATH}/{MODEL_ID}"
fi

# 探测 feature_def.json 和 dags 目录（模型数据目录优先，发布包 conf/ 回退）
FEATURE_DEF_PATH="${MODEL_DATA_PATH}/feature_def.json"
DAGS_PATH="${MODEL_DATA_PATH}/dags"
if [ ! -f "${FEATURE_DEF_PATH}" ] && [ -f "{FEATURESERVER_HOME}/conf/feature_def.json" ]; then
    FEATURE_DEF_PATH="{FEATURESERVER_HOME}/conf/feature_def.json"
fi
if [ ! -d "${DAGS_PATH}" ] && [ -d "{FEATURESERVER_HOME}/conf/onefg/dags" ]; then
    DAGS_PATH="{FEATURESERVER_HOME}/conf/onefg/dags"
fi

cat > ./conf/fs_config.json << EOF
{
  "modelConfigs": [
    {
      "extractorConfig": {
        "cache_common_capacity_threshold": 1000000,
        "cache_item_capacity_threshold": 1000000,
        "cache_ttl": 60,
        "featureDefLocalPath": "${FEATURE_DEF_PATH}",
        "is_feature_cache_enable": false,
        "is_rt_feature_cache_enable": false
      },
      "fgConfig": {
        "dagsLocalPath": "${DAGS_PATH}",
        "is_tensor_response": false
      },
      "modelName": "{MODEL_ID}"
    }
  ]
}
EOF

# 3. 扩展参数注入（9n_featureserver_extensiable_param 覆盖 gflags）
# 已存在的参数用 sed 原地更新，不存在的追加到末尾
$CTR_EXTENSIABLE_GFLAGS

# 3.1 设置动态库搜索路径：发布包 lib/ 含 libzip.so.2、libfg.so 等依赖库，
# cd 到 RUNTIME_DIR 后需显式导出，否则 onefs 报 cannot open shared object file
export LD_LIBRARY_PATH="${FEATURESERVER_HOME}/lib:${LD_LIBRARY_PATH}"

# 4. 后台启动 9n_feature_server（对齐 predictor/proxy 模板）
# scheduler 同步执行本脚本，二进制前台运行会阻塞 exec；
# 后台启动后脚本立即退出，scheduler 轮询 /brpc_metrics 检测就绪。
echo "Starting 9n_feature_server on port {PORT}..."
# 已在 RUNTIME_DIR 中，二进制按相对路径 ./conf ./logs 读取生成的配置；
# 不再 cd FEATURESERVER_HOME（否则二进制会读发布包 conf 而非生成的 conf）
nohup "${FEATURESERVER_BIN}" --flagfile="${GFLAG_FILE}" \
    > ./logs/9n_feature_server.log 2>&1 &
FEATURESERVER_PID=$!
echo "${FEATURESERVER_PID}" > ./logs/9n_feature_server.pid
echo "9n_feature_server started in background (PID: ${FEATURESERVER_PID})"
echo "Log: ./logs/9n_feature_server.log"

# 短暂等待后检查进程是否立即退出（配置错误/端口占用等）
sleep 2
if ! kill -0 "${FEATURESERVER_PID}" 2>/dev/null; then
    echo "ERROR: 9n_feature_server exited immediately (PID ${FEATURESERVER_PID})."
    echo "=== Last 50 lines of log ==="
    tail -n 50 ./logs/9n_feature_server.log 2>/dev/null || echo "(no log output)"
    exit 1
fi
echo "Startup script completed, waiting for /brpc_metrics readiness..."