#!/bin/bash
# Grade da revisão R1. Mantém o Mac acordado (caffeinate) enquanto a grade roda.
set -e
cd "$(dirname "$0")"
WORK="${TBFL_WORK:-$HOME/tbfl_work}"
echo "inicio $(date '+%d/%m %H:%M')"
TBFL_CACHE="$WORK/cache" TBFL_WORKERS="${TBFL_WORKERS:-10}" caffeinate -i "$WORK/venv/bin/python" run_r1.py "$@" > "$WORK/run_r1.log" 2>&1
echo "fim $(date '+%d/%m %H:%M'): $(grep -c ': ok' "$WORK/run_r1.log") ok, $(grep -c ERRO "$WORK/run_r1.log" || true) erros"
