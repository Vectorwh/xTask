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
FEATURESERVER_BIN="${FEATURESERVER_HOME}/bin/9n_feature_server"

if [ ! -f "${FEATURESERVER_BIN}" ]; then
    echo "ERROR: featureserver binary not found: ${FEATURESERVER_BIN}"
    exit 1
fi

# 运行时目录即脚本当前目录（xTask outputs 任务目录），
# 由 scheduler 的 "cd {output_dir}; bash start_ctr_featureserver.sh" 保证。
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

--onefg_dynamic_lib_path=./lib/libfg.so

--data_center_timeout_ms=60
--limit_qps=500
--max_concurrency=32

# jsf参数
--jsf_config_xml_file=./conf/jsf-consumer.xml
--jsf_appid=1724387
--jsf_appname=jdos_fs-fundscale-unified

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

#ducc
--enable_ucc=true
--ducc_application=jdos_custom-eaframework-read
--conf_ucc_readtoken=ce562a9708f34a4e9c13b1a3a010c11b
--ducc_name_space=xingyun_deploy_services
--conf_ucc_config=fs-fundscale-unified
--ducc_profile=prod_default
--conf_ducc_key=feature_config

# ducc特征配置key
--onefs_conf_ucc_key=onefs_config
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
    <jsf:registry index="i.jsf.jd.com" timeout="5000" connectTimeout="20000" file="./" />
</configuration>
JSF_EOF

# 2.2 fs_config.json 占位（featureserver 启动需要，内容由 DUCC 或本地热更新填充）
# 若容器内已有 fs_config.json 则跳过（镜像预置或挂载）
if [ ! -f ./conf/fs_config.json ]; then
    echo '{}' > ./conf/fs_config.json
fi

# 3. 扩展参数注入（9n_featureserver_extensiable_param 覆盖 gflags）
# 已存在的参数用 sed 原地更新，不存在的追加到末尾
$CTR_EXTENSIABLE_GFLAGS

# 4. 后台启动 9n_feature_server（对齐 predictor/proxy 模板）
# scheduler 同步执行本脚本，二进制前台运行会阻塞 exec；
# 后台启动后脚本立即退出，scheduler 轮询 /brpc_metrics 检测就绪。
echo "Starting 9n_feature_server on port {PORT}..."
cd "${FEATURESERVER_HOME}"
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