#!/usr/bin/env bash
# Install one built package into a fresh environment and use it. Needs MANTRA_ROOT and MANTRA_BIN.
#
#   smoke.sh PACKAGE VERSION
set -euo pipefail
package=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
version=$2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
uv venv --quiet --python 3.12 venv
uv pip install --quiet --python venv "$package"
bin=venv/bin
[ -d "$bin" ] || bin=venv/Scripts
test "$("$bin/python" -c 'import mantra_pharmpy; print(mantra_pharmpy.__version__)')" = "$version"
"$bin/mantra-pharmpy" --help >/dev/null
MANTRA_PHARMPY_UPDATE_URL=http://127.0.0.1:9/ "$bin/mantra-pharmpy" update-check --json | grep -q '"status": "unavailable"'
model=$MANTRA_ROOT/fixtures/one_compartment_oral.model.json
"$bin/mantra-pharmpy" export-model "$model" --output exported.json --certificate export.json
"$bin/mantra-pharmpy" import-model exported.json --output imported.json --certificate import.json
"$MANTRA_BIN" inspect-model imported.json >/dev/null
echo "$(basename "$package"): ok"
