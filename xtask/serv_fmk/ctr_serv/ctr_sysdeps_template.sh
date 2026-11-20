#!/bin/bash
# CTR 服务系统依赖安装脚本
# 确保 libzip.so.2 和 libmsgpack.so.3 在 OpenEuler 系统上可用
#
# 安装策略：dnf 官方源安装 libzip/libzip-devel、msgpack/msgpack-devel，
# 安装后 ldconfig 刷新缓存并验证。
#
# 由 xtask/serv_fmk/ctr_serv/generate_ctr_serv.py 自动生成，
# 在各服务启动脚本之前执行（startup_cmd 前置步骤）。
# 发布包 lib/ 目录可能已含这些库（通过 LD_LIBRARY_PATH 加载），
# 本脚本将它们安装为系统库以增强健壮性。

log() { echo "[ctr-sysdeps] $*"; }

# 检查共享库是否已通过 ldconfig 可见
has_lib() {
    ldconfig -p 2>/dev/null | grep -q "$1"
}

# 快速路径：两个库都已存在则直接退出（幂等）
if has_lib "libzip.so.2" && has_lib "libmsgpack.so.3"; then
    log "All system dependencies already available"
    exit 0
fi

log "Installing system dependencies (libzip.so.2, libmsgpack.so.3)..."

# 1. 更新系统并安装构建工具
dnf update -y || log "WARNING: dnf update failed, continuing..."
dnf groupinstall -y "Development Tools" || log "WARNING: dnf groupinstall failed, continuing..."
dnf install -y cmake gcc gcc-c++ make || log "WARNING: build tools install failed, continuing..."

# 2. 安装 libzip / msgpack
dnf install -y libzip libzip-devel || log "WARNING: libzip install failed, continuing..."
dnf install -y msgpack msgpack-devel || log "WARNING: msgpack install failed, continuing..."

# 3. 刷新动态库缓存
ldconfig

# 4. 验证
log "Verifying system dependencies..."
MISSING=""
has_lib "libzip.so.2" || MISSING="${MISSING} libzip.so.2"
has_lib "libmsgpack.so.3" || MISSING="${MISSING} libmsgpack.so.3"

if [ -n "${MISSING}" ]; then
    log "WARNING: Missing libraries after installation attempt:${MISSING}"
    log "Service may still start if release package lib/ provides them via LD_LIBRARY_PATH"
    # 不 exit 1：发布包 lib/ 可能已包含这些库，仅缺系统级安装
    exit 0
fi

log "All system dependencies installed successfully"