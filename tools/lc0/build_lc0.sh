#!/bin/bash
# Build lc0 v0.32.1 (Linux, CPU OpenBLAS backend) from official sources, plus the
# pinned dependencies (protobuf 21.12, OpenBLAS 0.3.29) it needs. All sources are
# downloaded from GitHub; nothing is installed outside tools/lc0/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p src prefix

# --- build tools via pip (meson, ninja, cmake wheels) ---
python3 -m pip install --quiet meson ninja cmake
export PATH="$HOME/.local/bin:$PATH"
# cmake >= 4 needs this to configure protobuf 21.x (cmake_minimum_required 3.1)
export CMAKE_POLICY_VERSION_MINIMUM=3.5

# --- protoc (official prebuilt binary release) ---
if [ ! -x prefix/bin/protoc ]; then
  curl -sL -o /tmp/protoc.zip \
    https://github.com/protocolbuffers/protobuf/releases/download/v21.12/protoc-21.12-linux-x86_64.zip
  unzip -o -q /tmp/protoc.zip -d prefix
fi

# --- libprotobuf (static, cmake) ---
if [ ! -f prefix/lib/libprotobuf.a ]; then
  [ -d src/protobuf ] || git clone --depth 1 -b v21.12 \
    https://github.com/protocolbuffers/protobuf src/protobuf
  cmake -S src/protobuf -B src/protobuf/build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ROOT/prefix" \
    -Dprotobuf_BUILD_TESTS=OFF -Dprotobuf_BUILD_SHARED_LIBS=OFF \
    -Dprotobuf_INSTALL=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  cmake --build src/protobuf/build -j16
  cmake --install src/protobuf/build
fi

# --- OpenBLAS (pure C build; lc0 only needs cblas) ---
if [ ! -f prefix/lib/libopenblas.a ]; then
  [ -d src/OpenBLAS ] || git clone --depth 1 -b v0.3.29 \
    https://github.com/OpenMathLib/OpenBLAS src/OpenBLAS
  make -C src/OpenBLAS -j16 NOFORTRAN=1 NO_SHARED=1 DYNAMIC_ARCH=1 \
    LIBNAME=libopenblas.a > openblas_build.log 2>&1
  make -C src/OpenBLAS NOFORTRAN=1 NO_SHARED=1 DYNAMIC_ARCH=1 \
    LIBNAME=libopenblas.a PREFIX="$ROOT/prefix" install >> openblas_build.log 2>&1
fi

# --- lc0 ---
[ -d src/lc0 ] || git clone --depth 1 -b v0.32.1 --recurse-submodules --shallow-submodules \
  https://github.com/LeelaChessZero/lc0 src/lc0
cd src/lc0
export PKG_CONFIG_PATH="$ROOT/prefix/lib/pkgconfig"
export CMAKE_PREFIX_PATH="$ROOT/prefix"
if [ ! -f ../../lc0 ]; then
  meson setup build -Dblas=true -Dcudnn=false -Dbuildtype=release \
    --pkg-config-path="$ROOT/prefix/lib/pkgconfig" \
    -Dc_link_args="-L$ROOT/prefix/lib -static" \
    -Dcpp_link_args="-L$ROOT/prefix/lib -static"
  ninja -C build
  cp build/lc0 "$ROOT/../lc0"
fi
cd "$ROOT"
./lc0 --version > lc0_version.txt 2>&1 || true
cat lc0_version.txt
echo LC0_BUILD_OK
