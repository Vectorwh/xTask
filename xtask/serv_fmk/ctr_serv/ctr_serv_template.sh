#!/bin/bash
# CTR (9n_predictor_server) 服务启动脚本
# 由 xtask/serv_fmk/ctr_serv/generate_ctr_serv.py 自动生成
#
# 环境对齐 9n-predictor docker/openeuler24.03-cuda12.8-torch2.10 镜像构建结果:
#   CUDA 12.8       -> /usr/local/cuda-12.8 (symlink: /usr/local/cuda)
#   TensorRT 11.2.1.2 -> /usr/local/TensorRT-11.2.1.2 (symlink: /usr/local/TensorRT)
#   镜像 ENV LD_LIBRARY_PATH 已含 gcc/torch/cudnn 库路径，此处追加保障

set -e

# 二进制目录：9n-predictor 仓库编译产物（bazel build 输出），
# 在容器内 /workspace/9n-predictor/ 下（对齐 run.sh 的 REPO_DIR 布局）。
# 结构: {CTR_HOME}/{PREDICTOR_BINS_PATH}/bin/9n_predictor_server + conf/
# 无 gpu_bin/cpu_bin 子目录，GPU/CPU 由编译参数 -g 决定
BIN_PATH="{CTR_HOME}/{PREDICTOR_BINS_PATH}"

if [ ! -d "${BIN_PATH}" ]; then
    echo "ERROR: predictor bins directory not found: ${BIN_PATH}"
    exit 1
fi

cd "${BIN_PATH}"

# cd 后所有路径相对于 BIN_PATH（对齐 ctr-regression-test start_server.sh）
GFLAG_FILE="./conf/9n_predictor_server.gflags"
DICT_CONF_FILE="./conf/dict.conf"
DICT_CONF_STATUS_FILE="./conf/dict.conf.status"

# 1. 清理旧日志和运行时目录（对齐 ctr-regression-test start_server.sh）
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
# gpu_model 值对齐 ctr-regression-test 格式: True/False（大写首字母）
sed -i "s/^-port=.*/-port={PORT}/" "${GFLAG_FILE}" || true
sed -i "s/^--gpu_model=.*/--gpu_model={GPU_MODEL_GFLAG}/" "${GFLAG_FILE}" || true
$CTR_EXTENSIABLE_GFLAGS

# 3. 更新模型注册 dict.conf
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

# 4. 生成 dict.conf 的 md5 校验文件
md5sum ./conf/dict.conf > "${DICT_CONF_STATUS_FILE}"

# 5. 设置运行环境（GPU 模式）
# LD_LIBRARY_PATH 对齐 cuda12.8 镜像:
#   /usr/local/cuda/lib64      -> CUDA 12.8 运行时库
#   /usr/local/TensorRT/lib    -> TensorRT 11.2.1.2 运行时库
#   ${LD_LIBRARY_PATH}         -> 保留镜像 ENV 已设置的 gcc/torch/cudnn 路径
if [ "{GPU_MODE}" = "true" ]; then
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/TensorRT/lib:/usr/lib64:${LD_LIBRARY_PATH}"
    export CUDA_VISIBLE_DEVICES="{VISIBLE_DEVICES}"
fi

# 6. 启动 9n_predictor_server
echo "Starting 9n_predictor_server on port {PORT}..."
./bin/9n_predictor_server --flagfile=./conf/9n_predictor_server.gflags