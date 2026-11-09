#!/bin/bash
# CTR (9n_predictor_server) 服务启动脚本
# 由 xtask/serv_fmk/ctr_serv/generate_ctr_serv.py 自动生成

set -e

BIN_PATH="./{PREDICTOR_BINS_PATH}/{BIN_SUBDIR}"
GFLAG_FILE="${BIN_PATH}/conf/9n_predictor_server.gflags"
DICT_CONF_FILE="${BIN_PATH}/conf/dict.conf"
DICT_CONF_STATUS_FILE="${BIN_PATH}/conf/dict.conf.status"

# 1. 清理旧日志和运行时目录
cd "${BIN_PATH}"
elements=("./logs" "./jsf" "./ducc_data")
for element in "${elements[@]}"; do
  if [ -d "$element" ]; then
    rm -rf "$element"
    mkdir "$element"
  elif [ -f "$element" ]; then
    rm -rf "$element"
  fi
done
core=./core*
if [ -f $core ]; then
    rm -f core.*
fi

# 2. 更新 gflags 配置（端口、GPU 模式等）
sed -i "s/^-port=.*/-port={PORT}/" "${GFLAG_FILE}" || true
sed -i "s/^--gpu_model=.*/--gpu_model={GPU_MODE}/" "${GFLAG_FILE}" || true
$CTR_EXTENSIABLE_GFLAGS

# 3. 更新模型注册 dict.conf
cat > "${DICT_CONF_FILE}" << 'EOF'
[
  {
    "id": "{MODEL_ID}",
    "path": "{MODEL_PATH}"
  }
]
EOF

# 4. 生成 dict.conf 的 md5 校验文件
md5sum ./conf/dict.conf > "${DICT_CONF_STATUS_FILE}"

# 5. 设置运行环境（GPU 模式）
if [ "{GPU_MODE}" = "true" ]; then
    export LD_LIBRARY_PATH="/usr/local/cuda-11.4/lib64:/usr/lib64:/usr/local/TensorRT-8.5.1.7/lib:${LD_LIBRARY_PATH}"
    export CUDA_VISIBLE_DEVICES="{VISIBLE_DEVICES}"
fi

# 6. 启动 9n_predictor_server
echo "Starting 9n_predictor_server on port {PORT}..."
./bin/9n_predictor_server --flagfile=./conf/9n_predictor_server.gflags