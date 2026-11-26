#!/usr/bin/env bash
# Idempotently overlay the DeepSWE adapter modules onto an AISBench tree.
# Usage: install_aisbench_deepswe.sh [--overlay-dir DIR] <AISBENCH_ROOT>
#   AISBENCH_ROOT: directory containing ais_bench/benchmark/
#   --overlay-dir: override the overlay package location (defaults to the
#     sibling third_party/aisbench_deepswe of this script's repo checkout).
# Safe to run repeatedly: existing content is detected and skipped.
set -euo pipefail

OVERLAY_DIR=""
while [ $# -gt 0 ]; do
    case "$1" in
        --overlay-dir)
            OVERLAY_DIR="$2"; shift 2 ;;
        --overlay-dir=*)
            OVERLAY_DIR="${1#*=}"; shift ;;
        *) break ;;
    esac
done
if [ -z "$OVERLAY_DIR" ]; then
    OVERLAY_DIR="$(cd "$(dirname "$0")/../third_party/aisbench_deepswe" && pwd)"
fi
AISBENCH_ROOT="${1:?usage: install_aisbench_deepswe.sh [--overlay-dir DIR] <AISBENCH_ROOT>}"
BENCH="$AISBENCH_ROOT/ais_bench/benchmark"

[ -d "$BENCH" ] || { echo "Error: $BENCH not found (not an AISBench tree)" >&2; exit 1; }

install -D -m 0644 "$OVERLAY_DIR/datasets/deepswe.py" "$BENCH/datasets/deepswe.py"
mkdir -p "$BENCH/tasks/deepswe" "$BENCH/tools"
install -m 0644 "$OVERLAY_DIR/tasks/__init__.py"      "$BENCH/tasks/deepswe/__init__.py"
install -m 0644 "$OVERLAY_DIR/tasks/deepswe_infer.py" "$BENCH/tasks/deepswe/deepswe_infer.py"
install -m 0644 "$OVERLAY_DIR/tasks/deepswe_eval.py"  "$BENCH/tasks/deepswe/deepswe_eval.py"
install -m 0644 "$OVERLAY_DIR/tasks/utils.py"         "$BENCH/tasks/deepswe/utils.py"
install -D -m 0644 "$OVERLAY_DIR/tools/deepswe_agent_config.yaml" \
    "$BENCH/tools/deepswe_agent_config.yaml"

# Registry rows are inserted inside their literal containers (the
# _TASK_CLASS_MODULES dict / _DATASET_MODULES list / DATASET_MAPPING dict),
# never appended to the file tail: AISBench inits end with PEP 562 functions
# where a trailing string literal is a SyntaxError.
python3 - "$BENCH" <<'PYEOF'
import re
import sys

bench = sys.argv[1]


def insert_line(path, anchor_re, line, needle):
    text = open(path, encoding="utf-8").read()
    if needle in text:
        return
    match = re.search(anchor_re, text, re.M)
    if match is None:
        raise SystemExit(f"anchor not found in {path}: {anchor_re!r}")
    text = text[: match.start()] + line + "\n" + text[match.start() :]
    open(path, "w", encoding="utf-8").write(text)


insert_line(
    f"{bench}/datasets/__init__.py",
    r'^\]\s*$',
    '    "ais_bench.benchmark.datasets.deepswe",',
    "datasets.deepswe",
)
insert_line(
    f"{bench}/tasks/__init__.py",
    r'^\}\s*$',
    '    "DeepSWEInferTask": "ais_bench.benchmark.tasks.deepswe.deepswe_infer",\n'
    '    "DeepSWEEvalTask": "ais_bench.benchmark.tasks.deepswe.deepswe_eval",',
    "DeepSWEInferTask",
)
insert_line(
    f"{bench}/datasets/swebench.py",
    r'^\}\s*$',
    '    "deepswe_verified": "agentica-org/DeepSWE-Verified",',
    "deepswe_verified",
)
PYEOF

echo "DeepSWE overlay applied to $AISBENCH_ROOT"
