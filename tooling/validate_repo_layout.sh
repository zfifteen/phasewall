#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

fail() {
  echo "ERROR: $1" >&2
  exit 1
}

require_dir() {
  local d="$1"
  [[ -d "${d}" ]] || fail "Missing directory: ${d}"
}

require_file() {
  local f="$1"
  [[ -f "${f}" ]] || fail "Missing file: ${f}"
}

require_dir "docs/spec"
require_dir "docs/notes"
require_dir "docs/playbooks"
require_dir "patches/combined"
require_dir "patches/cmaes"
require_dir "patches/optuna"
require_dir "artifacts/benchmarks/canonical-2026-02-28"
require_dir "artifacts/packages"
require_dir "vendor/upstream-snapshots/cmaes"
require_dir "vendor/upstream-snapshots/optuna"
require_dir "tooling"

require_file "README.md"
require_file "docs/index.md"
require_file "docs/spec/phasewall-tech-spec-v2.1.md"
require_file "docs/notes/phasewall-developer-note-v2.1.md"
require_file "docs/playbooks/phasewall-sandbox-playbook-v2.1.md"
require_file "patches/manifest.yaml"
require_file "patches/combined/phasewall-all.patch"
require_file "patches/cmaes/phasewall-cmaes.patch"
require_file "patches/optuna/phasewall-optuna.patch"
require_file "artifacts/benchmarks/canonical-2026-02-28/results.csv"
require_file "artifacts/benchmarks/canonical-2026-02-28/benchmark_bars.png"
require_file "artifacts/benchmarks/canonical-2026-02-28/benchmark_ratios.png"
require_file "artifacts/benchmarks/canonical-2026-02-28/metadata.json"
require_file "artifacts/packages/phasewall-deliverables-2026-02-28.tar.gz"
require_file "vendor/upstream-snapshots/cmaes/SNAPSHOT.md"
require_file "vendor/upstream-snapshots/cmaes/cmaes/__init__.py"
require_file "vendor/upstream-snapshots/cmaes/cmaes/_cma.py"
require_file "vendor/upstream-snapshots/cmaes/examples/phasewall_benchmark.py"
require_file "vendor/upstream-snapshots/cmaes/examples/phasewall_plot.py"
require_file "vendor/upstream-snapshots/cmaes/tests/test_phasewall.py"
require_file "vendor/upstream-snapshots/optuna/SNAPSHOT.md"
require_file "vendor/upstream-snapshots/optuna/optuna/samplers/_phasewall_cmaes.py"

for old_root_path in \
  "PhaseWall_Tech_Spec_v2.1.md" \
  "PhaseWall_Developer_Note_v2.1.md" \
  "PhaseWall_Sandbox_Playbook_v2.1.md" \
  "phasewall.patch" \
  "phasewall_cmaes.patch" \
  "phasewall_optuna.patch" \
  "results.csv" \
  "benchmark_bars.png" \
  "benchmark_ratios.png" \
  "phasewall_deliverables.tar.gz" \
  "phasewall-cmaes" \
  "phasewall-optuna"
do
  [[ ! -e "${old_root_path}" ]] || fail "Legacy root path still present: ${old_root_path}"
done

manifest_entries="$(awk '
  $1 == "path:" {path = $2}
  $1 == "sha256:" {sha = $2; gsub(/"/, "", sha); print path " " sha}
' patches/manifest.yaml)"

[[ -n "${manifest_entries}" ]] || fail "No patch entries found in patches/manifest.yaml"

while read -r patch_path expected_sha; do
  [[ -f "${patch_path}" ]] || fail "Manifest patch path missing: ${patch_path}"
  actual_sha="$(shasum -a 256 "${patch_path}" | awk '{print $1}')"
  [[ "${actual_sha}" == "${expected_sha}" ]] || fail "SHA mismatch for ${patch_path}"
done <<< "${manifest_entries}"

canonical_count="$(find artifacts/benchmarks -mindepth 1 -maxdepth 1 -type d -name 'canonical-*' | wc -l | tr -d ' ')"
[[ "${canonical_count}" == "1" ]] || fail "Expected exactly one canonical benchmark directory, found ${canonical_count}"

[[ "$(find vendor/upstream-snapshots/cmaes -mindepth 1 -maxdepth 1 | wc -l | tr -d ' ')" == "4" ]] \
  || fail "Unexpected top-level contents in vendor/upstream-snapshots/cmaes"
for cmaes_item in SNAPSHOT.md cmaes examples tests; do
  [[ -e "vendor/upstream-snapshots/cmaes/${cmaes_item}" ]] || fail "Missing cmaes snapshot item: ${cmaes_item}"
done

[[ "$(find vendor/upstream-snapshots/cmaes/tests -type f | wc -l | tr -d ' ')" == "1" ]] \
  || fail "Unexpected test files in cmaes snapshot tests/ directory"

[[ "$(find vendor/upstream-snapshots/optuna -mindepth 1 -maxdepth 1 | wc -l | tr -d ' ')" == "2" ]] \
  || fail "Unexpected top-level contents in vendor/upstream-snapshots/optuna"
for optuna_item in SNAPSHOT.md optuna; do
  [[ -e "vendor/upstream-snapshots/optuna/${optuna_item}" ]] || fail "Missing optuna snapshot item: ${optuna_item}"
done

tracked_junk="$(git ls-files | grep -E '(^|/)\.DS_Store$|(^|/)__pycache__/|(^|/)\.pytest_cache/|(^|/)\.benchmarks/' || true)"
[[ -z "${tracked_junk}" ]] || fail "Tracked junk artifacts found:\n${tracked_junk}"

echo "Layout validation passed."
