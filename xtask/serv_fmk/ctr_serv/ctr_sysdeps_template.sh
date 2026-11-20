#!/bin/bash
# CTR 服务系统依赖安装脚本
# 确保 libzip.so.2 和 libmsgpack.so.3 在 OpenEuler 系统上可用
#
# 安装策略（优先 dnf 官方源，版本不匹配时源码编译）：
# 1. 检查 ldconfig 缓存，已存在则跳过（幂等）
# 2. dnf 官方源安装 libzip/libzip-devel、msgpack/msgpack-devel
# 3. dnf 安装的 soname 版本不匹配时，源码编译适配版本：
#    - libzip.so.2  → libzip 0.11.2（SOVERSION=2 的最后版本）
#    - libmsgpack.so.3 → msgpack-c 3.3.0（SOVERSION=3）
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

# 下载源码包（curl 优先，wget 回退）
download_source() {
    local url="$1" output="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --connect-timeout 30 -o "${output}" "${url}"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --timeout=30 -O "${output}" "${url}"
    else
        log "ERROR: neither curl nor wget available for source download"
        return 1
    fi
}

# 编译安装 libzip 0.11.2（提供 libzip.so.2）
install_libzip_from_source() {
    local url="${LIBZIP_SOURCE_URL:-https://github.com/nih-at/libzip/archive/refs/tags/rel-0-11-2.tar.gz}"
    local build_dir
    build_dir=$(mktemp -d /tmp/libzip-build.XXXXXX) || return 1

    log "Compiling libzip 0.11.2 from source (target: libzip.so.2)..."
    (
        cd "${build_dir}" || exit 1
        download_source "${url}" "libzip-0.11.2.tar.gz" || exit 1
        tar xzf "libzip-0.11.2.tar.gz" || exit 1
        cd "libzip-rel-0-11-2" || exit 1
        mkdir build && cd build || exit 1
        cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local \
            -DCMAKE_BUILD_TYPE=Release || exit 1
        make -j"$(nproc)" || make || exit 1
        make install || exit 1
    )
    local rc=$?
    rm -rf "${build_dir}"
    ldconfig

    if [ ${rc} -eq 0 ] && has_lib "libzip.so.2"; then
        log "libzip.so.2 installed from source successfully"
        return 0
    fi
    log "WARNING: libzip source compilation did not produce libzip.so.2"
    return 1
}

# 编译安装 msgpack-c 3.3.0（提供 libmsgpack.so.3）
install_msgpack_from_source() {
    local url="${MSGPACK_SOURCE_URL:-https://github.com/msgpack/msgpack-c/releases/download/cpp-3.3.0/msgpack-3.3.0.tar.gz}"
    local build_dir
    build_dir=$(mktemp -d /tmp/msgpack-build.XXXXXX) || return 1

    log "Compiling msgpack-c 3.3.0 from source (target: libmsgpack.so.3)..."
    (
        cd "${build_dir}" || exit 1
        download_source "${url}" "msgpack-3.3.0.tar.gz" || exit 1
        tar xzf "msgpack-3.3.0.tar.gz" || exit 1
        cd "msgpack-3.3.0" || exit 1
        mkdir build && cd build || exit 1
        cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local \
            -DCMAKE_BUILD_TYPE=Release \
            -DMSGPACK_CXX=ON \
            -DMSGPACK_BUILD_EXAMPLES=OFF || exit 1
        make -j"$(nproc)" || make || exit 1
        make install || exit 1
    )
    local rc=$?
    rm -rf "${build_dir}"
    ldconfig

    if [ ${rc} -eq 0 ] && has_lib "libmsgpack.so.3"; then
        log "libmsgpack.so.3 installed from source successfully"
        return 0
    fi
    log "WARNING: msgpack source compilation did not produce libmsgpack.so.3"
    return 1
}

# 确保单个库可用：dnf 优先，源码编译回退
ensure_lib() {
    local soname="$1"       # e.g. libzip.so.2
    local dnf_pkgs="$2"     # e.g. "libzip libzip-devel"
    local install_fn="$3"   # source compilation function name

    if has_lib "${soname}"; then
        log "${soname} already available, skipping"
        return 0
    fi

    log "${soname} not found, attempting dnf install..."
    # shellcheck disable=SC2086
    dnf install -y ${dnf_pkgs} 2>/dev/null || true
    ldconfig

    if has_lib "${soname}"; then
        log "${soname} installed via dnf successfully"
        return 0
    fi

    log "dnf installed wrong soname or failed, falling back to source compilation..."
    "${install_fn}" || true
}

# ============================================================
# 主流程
# ============================================================

# 快速路径：两个库都已存在则直接退出
if has_lib "libzip.so.2" && has_lib "libmsgpack.so.3"; then
    log "All system dependencies already available"
    exit 0
fi

log "Installing system dependencies (libzip.so.2, libmsgpack.so.3)..."

# 1. 更新系统并安装构建工具（源码编译回退需要）
dnf update -y || log "WARNING: dnf update failed, continuing..."
dnf groupinstall -y "Development Tools" || log "WARNING: dnf groupinstall failed, continuing..."
dnf install -y cmake gcc gcc-c++ make zlib-devel || log "WARNING: build tools install failed, continuing..."

# 2. 安装 libzip.so.2（dnf 优先，源码编译回退）
ensure_lib "libzip.so.2" "libzip libzip-devel" install_libzip_from_source

# 3. 安装 libmsgpack.so.3（dnf 优先，源码编译回退）
ensure_lib "libmsgpack.so.3" "msgpack msgpack-devel" install_msgpack_from_source

# 4. 最终验证
log "Verifying system dependencies..."
ldconfig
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