#!/usr/bin/env bash
# Install everything ARGO runs on inside this checkout: the driver environment and its backends.
#
#   scripts/install.sh                 # everything, then a table of what is installed
#   scripts/install.sh --verify        # only the table
#   scripts/install.sh --detect        # the GPU, driver and the builds that will be chosen
#   scripts/install.sh --only colmap,stereo
#   scripts/install.sh --skip isaac,weights
#
# Components, in install order:
#   driver      .venv                      Python 3.12, requirements-driver.txt (torch 2.3.1+cu121, usd-core, anthropic)
#   nvdiffrast  into .venv                 built against .envs/cuda121 (nvcc 12.1 and gcc 12 from conda-forge, micromamba)
#   colmap      .envs/colmap               COLMAP 3.13.0 with CUDA (conda-forge, micromamba)
#   stereo      third_party/FoundationStereo, .envs/foundation_stereo   Python 3.11, requirements-foundation-stereo.txt
#   matpal      third_party/MaterialPalette, .envs/matpal               Python 3.10, requirements-matpal.txt, the patch
#   isaac       .envs/isaac                Python 3.12, isaacsim[all,extscache]==6.0.1 (pip, pypi.nvidia.com). The renders
#                                          accept no other version.
#   weights     FoundationStereo's 23-51-11 (Google Drive), Material Palette's model.ckpt (GitHub) and Stable Diffusion 1.5
#               (Hugging Face, into its cache: HF_HOME or ~/.cache/huggingface)
#
# The backends' dependencies conflict, so each gets its own interpreter at a fixed path that the code uses by default.
# ARGO_COLMAP, ARGO_FS_PYTHON, ARGO_MATPAL_PYTHON and ARGO_ISAAC_PYTHON (or ISAAC_SIM_PATH for a standalone Isaac Sim)
# override the paths. Re-running skips what is already installed. Needs Linux x86_64, an NVIDIA driver for CUDA 12.1 or
# newer, git and curl. No root. uv is installed to ~/.local/bin when missing and micromamba to .tools/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ENVS="$ROOT/.envs"
TP="$ROOT/third_party"
DRIVER="$ROOT/.venv"
CUDAKIT="$ENVS/cuda121"
COLMAP_ENV="$ENVS/colmap"
FS_SRC="$TP/FoundationStereo"
FS_ENV="$ENVS/foundation_stereo"
MP_SRC="$TP/MaterialPalette"
MP_ENV="$ENVS/matpal"
ISAAC_ENV="$ENVS/isaac"

FS_REPO="https://github.com/NVlabs/FoundationStereo"
FS_REV="6e88068"
MP_REPO="https://github.com/astra-vision/MaterialPalette"
MP_REV="0ddd360"
MP_WEIGHTS="https://github.com/astra-vision/MaterialPalette/releases/download/weights/model.tar.gz"
NVDIFFRAST_PKG="git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0"
MICROMAMBA_URL="https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64"
SD15="stable-diffusion-v1-5/stable-diffusion-v1-5"

export PATH="$HOME/.local/bin:$PATH"
export MAMBA_ROOT_PREFIX="$ROOT/.micromamba"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export UV_PYTHON_PREFERENCE=only-managed      # the same interpreters on every machine
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_INDEX_URL || true
export PIP_CONFIG_FILE=/dev/null               # and no pip config file of the machine, where an unreachable index stalls every package

COMPONENTS="driver nvdiffrast colmap stereo matpal isaac weights"
ONLY=""; SKIP=""; MODE="install"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --only) ONLY="$2"; shift 2 ;;
    --skip) SKIP="$2"; shift 2 ;;
    --detect) MODE="detect"; shift ;;
    --verify) MODE="verify"; shift ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

say()  { printf '\n==> %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
want() {
  if [ -n "$ONLY" ]; then case ",$ONLY," in *,"$1",*) ;; *) return 1 ;; esac; fi
  case ",$SKIP," in *,"$1",*) return 1 ;; esac
}

# ---------------------------------------------------------------- the platform
detect_platform() {
  GPU_NAMES=""; GPU_CAPS=""; DRIVER_VER=""; DRIVER_CUDA=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAMES="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sort -u | paste -sd, - || true)"
    GPU_CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u | paste -sd';' - || true)"
    DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
    DRIVER_CUDA="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA[A-Za-z ]*Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1 || true)"
  fi
  # nvdiffrast is compiled for the GPUs present. Compiling it for every architecture torch knows is slow.
  [ -n "${TORCH_CUDA_ARCH_LIST:-}" ] || { [ -n "$GPU_CAPS" ] && export TORCH_CUDA_ARCH_LIST="$GPU_CAPS"; } || true
  GLIBC="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
}

print_platform() {
  cat <<EOF
platform
  GPU            ${GPU_NAMES:-none detected}  (compute capability ${GPU_CAPS:-?})
  driver         ${DRIVER_VER:-none}  (CUDA ${DRIVER_CUDA:-?}; the pins need 12.1 or newer)
  glibc          ${GLIBC:-?}  (Isaac Sim 6.0 needs 2.35 or newer)
builds
  driver         Python 3.12, torch 2.3.1+cu121; nvdiffrast v0.4.0 for arch ${TORCH_CUDA_ARCH_LIST:-all}
  colmap         3.13.0 cuda (conda-forge)
  stereo         Python 3.11, torch 2.4.1+cu121
  matpal         Python 3.10, torch 1.13.1+cu117
  isaac          Python 3.12, isaacsim 6.0.1
EOF
}

# ---------------------------------------------------------------- helpers
ensure_uv() {
  command -v uv >/dev/null 2>&1 && return 0
  say "installing uv to ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  command -v uv >/dev/null 2>&1 || die "uv did not install; see https://docs.astral.sh/uv/"
}

ensure_micromamba() {
  MM="$ROOT/.tools/micromamba"
  if [ ! -x "$MM" ]; then
    say "downloading micromamba to .tools/"
    mkdir -p "$ROOT/.tools"
    curl -fsSL "$MICROMAMBA_URL" -o "$MM"
    chmod +x "$MM"
  fi
}

# make_venv 3.11 /path [--seed]: a uv venv (--seed adds pip for the installs that need pip itself)
make_venv() {
  [ -x "$2/bin/python" ] || uv venv --python "$1" ${3:-} "$2"
}

# uvpip /path/venv args...: pip install into that venv. The PyTorch extra index in the requirements files needs
# unsafe-best-match because torch==x+cu121 exists only there.
uvpip() { local venv="$1"; shift; uv pip install --python "$venv/bin/python" --index-strategy unsafe-best-match "$@"; }

clone_at() {
  if [ ! -d "$3/.git" ]; then
    git clone "$1" "$3"
    git -C "$3" checkout -q "$2"
  fi
}

py_ok() { local py="$1"; shift; [ -x "$py" ] && "$py" -c "$*" >/dev/null 2>&1; }

# ---------------------------------------------------------------- checks
check_driver()     { py_ok "$DRIVER/bin/python" "import numpy, scipy, cv2, PIL, open3d, skimage, torch, anthropic, pxr, mcp; assert torch.__version__ == '2.3.1+cu121'"; }
check_nvdiffrast() { py_ok "$DRIVER/bin/python" "import nvdiffrast.torch as dr; import _nvdiffrast_c"; }
check_colmap()     { [ -x "$COLMAP_ENV/bin/colmap" ] && "$COLMAP_ENV/bin/colmap" -h 2>/dev/null | grep -q "with CUDA"; }
check_stereo()     { [ -f "$FS_SRC/core/foundation_stereo.py" ] && py_ok "$FS_ENV/bin/python" "import torch, pandas, omegaconf, imageio, xformers, timm; assert torch.__version__ == '2.4.1+cu121'"; }
check_matpal()     { [ -f "$MP_SRC/pipeline.py" ] && grep -q "stable-diffusion-v1-5/stable-diffusion-v1-5" "$MP_SRC/concept/infer.py" 2>/dev/null \
                       && PYTHONPATH="$MP_SRC" py_ok "$MP_ENV/bin/python" "import torch, pytorch_lightning, capture, concept; assert torch.__version__ == '1.13.1+cu117'"; }
check_isaac()      { py_ok "$ISAAC_ENV/bin/python" "import importlib.metadata as m; assert m.version('isaacsim').startswith('6.0.1')" \
                       && { ldconfig -p 2>/dev/null | grep -q libGLU.so.1 || [ -e "$ISAAC_ENV/syslib/libGLU.so.1" ]; } \
                       && { ldconfig -p 2>/dev/null | grep -q libOpenGL.so.0 || [ -e "$ISAAC_ENV/syslib/libOpenGL.so.0" ]; }; }
check_fs_weights() { [ -f "$FS_SRC/pretrained_models/23-51-11/model_best_bp2.pth" ] && [ -f "$FS_SRC/pretrained_models/23-51-11/cfg.yaml" ]; }
check_mp_weights() { [ -f "$MP_SRC/model.ckpt" ]; }
check_sd15()       { local snap; for snap in "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--stable-diffusion-v1-5--stable-diffusion-v1-5/snapshots"/*/; do
                       [ -f "$snap/model_index.json" ] && [ -f "$snap/unet/diffusion_pytorch_model.safetensors" ] && [ -f "$snap/vae/diffusion_pytorch_model.safetensors" ] \
                         && [ -f "$snap/text_encoder/model.safetensors" ] && [ -d "$snap/tokenizer" ] && [ -d "$snap/scheduler" ] && return 0; done; return 1; }
check_weights()    { check_fs_weights && check_mp_weights && check_sd15; }

verify_all() {
  local failed=0 status
  row() { printf '  %-12s %-8s %s\n' "$1" "$2" "$3"; }
  printf '\ninstalled\n'
  for name in $COMPONENTS; do
    want "$name" || continue
    if [ "$name" = weights ]; then
      for w in fs_weights mp_weights sd15; do
        if "check_$w"; then row "$w" ok ""; else row "$w" MISSING "scripts/install.sh --only weights"; failed=1; fi
      done
    elif "check_$name"; then row "$name" ok ""; else row "$name" MISSING "scripts/install.sh --only $name"; failed=1; fi
  done
  printf '\nfor the runs\n'
  # The agents' key comes from the environment first, then from .env (argo.vlm.load_key). One free request tells whether Anthropic accepts it.
  local key="${ANTHROPIC_API_KEY:-}" code
  if [ -z "$key" ] && [ -f .env ]; then
    key="$(sed -n "s/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}ANTHROPIC_API_KEY[[:space:]]*=[[:space:]]*//p" .env | head -1 | tr -d "\"'" | sed 's/[[:space:]]*$//' || true)"
  fi
  if [ -z "$key" ]; then row "anthropic key" MISSING "the agents: export ANTHROPIC_API_KEY, or write ANTHROPIC_API_KEY=<key> in .env"; else
    code="$(printf 'x-api-key: %s\n' "$key" | curl -s -o /dev/null -m 20 -w '%{http_code}' -H @- -H 'anthropic-version: 2023-06-01' 'https://api.anthropic.com/v1/models?limit=1' || true)"
    case "$code" in
      200) row "anthropic key" ok "" ;;
      401|403) row "anthropic key" REJECTED "Anthropic does not accept this key: create a new one" ;;
      *) row "anthropic key" found "not checked (no answer from api.anthropic.com)" ;;
    esac
  fi
  local n; n="$(ls -d data/orchard/*/row* 2>/dev/null | wc -l)"
  if [ "$n" -gt 0 ]; then row "images" ok "$n sequences under data/orchard/"; else row "images" MISSING "download them into data/orchard/ (see the README); or your own in inputs.toml"; fi
  return "$failed"
}

# ---------------------------------------------------------------- components
install_driver() {
  say "driver: .venv, Python 3.12, requirements-driver.txt"
  make_venv 3.12 "$DRIVER"
  if check_driver; then echo "already installed"; return 0; fi
  uvpip "$DRIVER" -r requirements-driver.txt
}

install_nvdiffrast() {
  say "nvdiffrast v0.4.0 into .venv, built with CUDA 12.1 and gcc 12 from .envs/cuda121"
  [ -x "$DRIVER/bin/python" ] || die "the driver environment comes first: scripts/install.sh --only driver"
  if check_nvdiffrast; then echo "already installed"; return 0; fi
  ensure_micromamba
  if [ ! -x "$CUDAKIT/bin/nvcc" ]; then
    # nvcc 12.1 (torch 2.3.1 is a CUDA 12.1 build) refuses gcc 13, so the toolkit brings gcc 12 along.
    "$MM" create -y -p "$CUDAKIT" -c conda-forge --override-channels \
      "cuda-version=12.1" "cuda-nvcc=12.1" "cuda-cudart-dev=12.1" "cuda-nvrtc-dev=12.1" "cuda-driver-dev=12.1" "cuda-cccl" \
      "libcublas-dev" "libcusparse-dev" "libcusolver-dev" "libcufft-dev" "gcc=12.4" "gxx=12.4" "ninja"     # torch's headers include the maths libraries
  fi
  [ -e "$CUDAKIT/lib64" ] || ln -s lib "$CUDAKIT/lib64"        # torch's build helper looks in lib64
  for t in gcc cc; do [ -e "$CUDAKIT/bin/$t" ] || ln -s x86_64-conda-linux-gnu-gcc "$CUDAKIT/bin/$t"; done    # nvcc's host compiler, by PATH
  for t in g++ c++; do [ -e "$CUDAKIT/bin/$t" ] || ln -s x86_64-conda-linux-gnu-g++ "$CUDAKIT/bin/$t"; done
  uvpip "$DRIVER" ninja setuptools wheel
  # conda-forge keeps the CUDA headers and libraries under targets/x86_64-linux. CPATH and LIBRARY_PATH point the build there.
  local T="$CUDAKIT/targets/x86_64-linux"
  CUDA_HOME="$CUDAKIT" PATH="$CUDAKIT/bin:$PATH" CC="$CUDAKIT/bin/x86_64-conda-linux-gnu-gcc" CXX="$CUDAKIT/bin/x86_64-conda-linux-gnu-g++" \
    CPATH="$T/include${CPATH:+:$CPATH}" LIBRARY_PATH="$T/lib:$CUDAKIT/lib${LIBRARY_PATH:+:$LIBRARY_PATH}" \
    LDFLAGS="-L$T/lib -L$CUDAKIT/lib -Wl,-rpath,$CUDAKIT/lib" \
    uv pip install --python "$DRIVER/bin/python" --no-build-isolation --no-cache "$NVDIFFRAST_PKG"
  check_nvdiffrast || die "nvdiffrast did not import after the build"
}

install_colmap() {
  say "colmap: .envs/colmap, COLMAP 3.13.0 with CUDA (conda-forge)"
  if check_colmap; then echo "already installed"; return 0; fi
  ensure_micromamba
  "$MM" create -y -p "$COLMAP_ENV" -c conda-forge --override-channels "colmap=3.13.0=cuda*"
  check_colmap || die "colmap did not install with CUDA"
}

install_stereo() {
  say "stereo: third_party/FoundationStereo at $FS_REV, .envs/foundation_stereo, Python 3.11, requirements-foundation-stereo.txt"
  mkdir -p "$TP"
  clone_at "$FS_REPO" "$FS_REV" "$FS_SRC"
  make_venv 3.11 "$FS_ENV"
  if check_stereo; then echo "already installed"; return 0; fi
  uvpip "$FS_ENV" -r requirements-foundation-stereo.txt
  check_stereo || die "the FoundationStereo environment did not import"
}

install_matpal() {
  say "matpal: third_party/MaterialPalette at $MP_REV (patched), .envs/matpal, Python 3.10, requirements-matpal.txt"
  mkdir -p "$TP"
  clone_at "$MP_REPO" "$MP_REV" "$MP_SRC"
  if git -C "$MP_SRC" diff --quiet; then
    git -C "$MP_SRC" apply "$ROOT/ml_tuning/material_palette.patch"    # names the Stable Diffusion 1.5 repository and loads its weights from the local cache
  fi
  make_venv 3.10 "$MP_ENV" --seed
  if check_matpal; then echo "already installed"; return 0; fi
  # Its pins carry metadata that pip 24.1 rejects and they are installed without resolution (--no-deps). See requirements-matpal.txt.
  "$MP_ENV/bin/python" -m pip install -q "pip<24.1"
  "$MP_ENV/bin/python" -m pip install --no-deps -r requirements-matpal.txt
  check_matpal || die "the Material Palette environment did not import"
}

install_isaac() {
  say "isaac: .envs/isaac, Python 3.12, isaacsim[all,extscache]==6.0.1"
  if ! awk -v g="${GLIBC:-0}" 'BEGIN{split(g,a,"."); exit !(a[1]>2 || (a[1]==2 && a[2]>=35))}'; then
    warn "glibc ${GLIBC:-?} is older than 2.35: Isaac Sim 6.0 cannot run here; skipped. Set ISAAC_SIM_PATH to a standalone install instead."
    return 0
  fi
  make_venv 3.12 "$ISAAC_ENV" --seed
  isaac_syslibs                                   # also repairs a library a later run finds missing
  if check_isaac; then echo "already installed"; return 0; fi
  "$ISAAC_ENV/bin/python" -m pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com
  isaac_syslibs
  check_isaac || die "isaacsim did not install"
}

# System libraries Isaac's renderer loads that a server may lack (libGLU and libOpenGL: without them the MDL materials fail to
# load). Without root they come from the distribution's packages into .envs/isaac/syslib, which scripts/run_isaac.sh puts on
# LD_LIBRARY_PATH.
isaac_syslibs() {
  local need="" lib pkg tmp
  for lib in libGLU.so.1:libglu1-mesa libOpenGL.so.0:libopengl0; do
    ldconfig -p 2>/dev/null | grep -q "${lib%%:*}" || [ -e "$ISAAC_ENV/syslib/${lib%%:*}" ] || need="$need ${lib#*:}"
  done
  [ -n "$need" ] || return 0
  if ! command -v apt-get >/dev/null 2>&1 || ! command -v dpkg-deb >/dev/null 2>&1; then
    warn "Isaac needs$need (libGLU.so.1, libOpenGL.so.0); install them with your package manager"; return 0
  fi
  tmp="$(mktemp -d)"
  ( cd "$tmp" && apt-get download $need && for d in *.deb; do dpkg-deb -x "$d" x; done ) || { warn "could not fetch$need"; rm -rf "$tmp"; return 0; }
  mkdir -p "$ISAAC_ENV/syslib"
  cp -a "$tmp"/x/usr/lib/x86_64-linux-gnu/lib*.so.* "$ISAAC_ENV/syslib/"
  rm -rf "$tmp"
  echo "system libraries for Isaac in .envs/isaac/syslib: $(ls "$ISAAC_ENV/syslib" | paste -sd' ' -)"
}

install_weights() {
  say "weights"
  if check_fs_weights; then echo "FoundationStereo weights present"; else
    [ -d "$FS_SRC" ] || die "FoundationStereo is not cloned: scripts/install.sh --only stereo"
    # Its README links a Google Drive folder (23-51-11: cfg.yaml, model_best_bp2.pth) that gdown fetches.
    local link; link="$(grep -o 'https://drive.google.com/drive/folders/[A-Za-z0-9_-]*' "$FS_SRC/readme.md" | head -1)"
    [ -n "$link" ] || die "no Google Drive folder link in $FS_SRC/readme.md"
    mkdir -p "$FS_SRC/pretrained_models"
    uvx gdown --folder "$link" -O "$FS_SRC/pretrained_models" \
      || warn "Google Drive refused the download (quota); fetch the 23-51-11 folder from $link by hand into $FS_SRC/pretrained_models/"
  fi
  if check_mp_weights; then echo "Material Palette weights present"; else
    [ -d "$MP_SRC" ] || die "Material Palette is not cloned: scripts/install.sh --only matpal"
    curl -fL "$MP_WEIGHTS" | tar xz -C "$MP_SRC"
  fi
  if check_sd15; then echo "Stable Diffusion 1.5 present"; else
    [ -x "$MP_ENV/bin/huggingface-cli" ] || die "the matpal environment is not installed: scripts/install.sh --only matpal"
    # The patched pipeline loads the weights from the local Hugging Face cache only (HF_HOME, default ~/.cache/huggingface).
    "$MP_ENV/bin/huggingface-cli" download "$SD15" --include model_index.json 'feature_extractor/*' 'scheduler/*' \
      text_encoder/config.json text_encoder/model.safetensors 'tokenizer/*' unet/config.json unet/diffusion_pytorch_model.safetensors \
      vae/config.json vae/diffusion_pytorch_model.safetensors
  fi
}

# ---------------------------------------------------------------- main
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "Linux x86_64 only"
detect_platform
case "$MODE" in
  detect) print_platform; exit 0 ;;
  verify) verify_all; exit $? ;;
esac
print_platform
ensure_uv
for c in $COMPONENTS; do want "$c" && "install_$c"; done
verify_all || warn "something is missing; rerun scripts/install.sh, or the --only line shown"
cat <<'EOF'

next
  source .venv/bin/activate
  python -m argo.cli all --input o-sunny_row1         # images to the Isaac Sim scene
EOF
