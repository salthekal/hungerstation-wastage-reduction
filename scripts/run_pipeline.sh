#!/usr/bin/env bash
# ============================================================
# HungerStation Wastage Reduction — pipeline runner
# ============================================================
# Runs the full analytical pipeline end-to-end.
# Usage:   bash scripts/run_pipeline.sh
# ============================================================

set -euo pipefail

# Resolve repo root regardless of where the script is invoked from
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WORKBOOK="data/Wastage_Case_Study-_Salman_Aboud.xlsx"

# Pre-flight: workbook present?
if [[ ! -f "$WORKBOOK" ]]; then
    echo "ERROR: Case-study workbook not found at $WORKBOOK"
    echo ""
    echo "Place the file at the path above before running the pipeline."
    echo "The workbook is not committed to the repo (proprietary)."
    exit 1
fi

# Pre-flight: python available?
if ! command -v python &> /dev/null; then
    echo "ERROR: 'python' not found in PATH"
    exit 1
fi

# Clean previous outputs
echo "==> Cleaning previous outputs..."
rm -rf outputs/charts outputs/tables 2>/dev/null || true
rm -f outputs/*.md outputs/*.json outputs/*.csv 2>/dev/null || true
mkdir -p outputs/charts outputs/tables

# Run pipeline
echo "==> Running pipeline (~3 minutes)..."
python src/main.py

# Summary
echo ""
echo "==> Pipeline complete. Headline outputs:"
echo "    outputs/executive_summary.md"
echo "    outputs/director_qna.md"
echo "    outputs/assumptions_register.md"
echo "    outputs/tables/path_to_50_scenarios.csv"
echo "    outputs/charts/  (13 charts)"
echo ""
echo "==> Inspect path-to-50% scenario summary:"
if [[ -f "outputs/tables/path_to_50_scenarios.csv" ]]; then
    cat outputs/tables/path_to_50_scenarios.csv
fi
