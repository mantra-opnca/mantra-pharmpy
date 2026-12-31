#!/usr/bin/env bash
# Put a `mantra` executable in $2, from a release or from a source checkout.
#
#   get-mantra.sh SOURCE_DIR OUT_DIR [RELEASE_TAG]
#
# With RELEASE_TAG, download that release's asset for this machine and check it against the
# release's SHA256SUMS. Without it, build `mantra-cli` in SOURCE_DIR. MANTRA_ASSET_BASE replaces
# the download address, for trying this script without a release.
set -euo pipefail
source_dir=$1
out_dir=$2
release=${3:-}

case "$(uname -s)" in
  Linux) os=linux exe= ;;
  Darwin) os=darwin exe= ;;
  MINGW* | MSYS* | CYGWIN*) os=win32 exe=.exe ;;
  *) echo "unsupported system $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64 | amd64) arch=x64 ;;
  arm64 | aarch64) arch=arm64 ;;
  *) echo "unsupported machine $(uname -m)" >&2; exit 1 ;;
esac
mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)

if [ -n "$release" ]; then
  asset=mantra-$os-$arch$exe
  base=${MANTRA_ASSET_BASE:-https://github.com/mantra-opnca/mantra/releases/download/$release}
  curl --fail --silent --show-error --location --retry 3 -o "$out_dir/$asset" "$base/$asset"
  curl --fail --silent --show-error --location --retry 3 -o "$out_dir/SHA256SUMS" "$base/SHA256SUMS"
  if command -v sha256sum >/dev/null; then sum=(sha256sum); else sum=(shasum -a 256); fi
  expected=$(awk -v name="$asset" '$2 == name || $2 == "*" name { print $1 }' "$out_dir/SHA256SUMS")
  actual=$("${sum[@]}" "$out_dir/$asset" | awk '{ print $1 }')
  if [ -z "$expected" ] || [ "$expected" != "$actual" ]; then
    echo "$asset does not match SHA256SUMS" >&2
    exit 1
  fi
  mv "$out_dir/$asset" "$out_dir/mantra$exe"
  chmod +x "$out_dir/mantra$exe"
else
  (cd "$source_dir" && rustup show active-toolchain && cargo build --release --locked -p mantra-cli)
  cp "$source_dir/target/release/mantra$exe" "$out_dir/"
fi
"$out_dir/mantra$exe" --version
