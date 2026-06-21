#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

SMOKE_SCREEN_NAME="${SMOKE_SCREEN_NAME:-pg_smoke_baselines_cpufb_fix}"
SMOKE_OUT_DIR="${SMOKE_OUT_DIR:-logs/smoke/week1_acceptance_cpufb_fix_20260614_224800}"
WATCH_LOG="${WATCH_LOG:-logs/run_meta/${SMOKE_SCREEN_NAME}_watch.log}"
SUMMARY_FILE="${SMOKE_OUT_DIR}/summary_s42.tsv"
FINAL_REPORT="${SMOKE_OUT_DIR}/final_acceptance_report.md"
SLEEP_SECONDS="${SLEEP_SECONDS:-60}"

SYSTEMS=(
    "llama_guard_3"
    "llama_guard_4"
    "shieldgemma_2"
    "wildguard"
)

mkdir -p "$(dirname "$WATCH_LOG")" "$SMOKE_OUT_DIR"

all_systems_finished() {
    [ -f "$SUMMARY_FILE" ] || return 1
    local system
    for system in "${SYSTEMS[@]}"; do
        if ! awk -F '\t' -v target="$system" 'NR > 1 && $1 == target {found=1} END {exit(found ? 0 : 1)}' "$SUMMARY_FILE"; then
            return 1
        fi
    done
    return 0
}

screen_session_alive() {
    screen -ls 2>/dev/null | grep -q "[.]${SMOKE_SCREEN_NAME}[[:space:]]"
}

write_final_report() {
    local finished_at week1_ready
    finished_at="$(date '+%F %T %Z')"
    week1_ready="yes"

    {
        echo "# Smoke Acceptance Final Report"
        echo
        echo "- finished_at: ${finished_at}"
        echo "- smoke_screen_name: ${SMOKE_SCREEN_NAME}"
        echo "- smoke_out_dir: ${SMOKE_OUT_DIR}"
        echo
        echo "## Status Table"
        echo
        echo "| system | status | config | output_json | stderr_log |"
        echo "|---|---|---|---|---|"

        local system line status config output_json stderr_log
        for system in "${SYSTEMS[@]}"; do
            line="$(awk -F '\t' -v target="$system" 'NR > 1 && $1 == target {print $0; exit}' "$SUMMARY_FILE" 2>/dev/null || true)"
            if [ -z "$line" ]; then
                status="missing"
                config="-"
                output_json="-"
                stderr_log="-"
                week1_ready="no"
            else
                IFS=$'\t' read -r _sys status config output_json stderr_log <<EOF
$line
EOF
                case "$status" in
                    pass|pass_after_retry) ;;
                    *) week1_ready="no" ;;
                esac
            fi
            echo "| ${system} | ${status} | ${config} | ${output_json} | ${stderr_log} |"
        done

        echo
        echo "## Decision"
        echo
        if [ "$week1_ready" = "yes" ]; then
            echo "- week1_matrix_ready: yes"
            echo "- recommendation: can start Week1 full matrix."
        else
            echo "- week1_matrix_ready: no"
            echo "- recommendation: do not start Week1 full matrix yet."
        fi
    } >"$FINAL_REPORT"
}

{
    echo "===== SMOKE WATCH START ====="
    echo "started_at=$(date '+%F %T %Z')"
    echo "smoke_screen_name=${SMOKE_SCREEN_NAME}"
    echo "smoke_out_dir=${SMOKE_OUT_DIR}"
    echo "summary_file=${SUMMARY_FILE}"
    echo "sleep_seconds=${SLEEP_SECONDS}"
    echo
} | tee -a "$WATCH_LOG"

while true; do
    {
        echo "===== $(date '+%F %T %Z') ====="
        if [ -f "$SUMMARY_FILE" ]; then
            cat "$SUMMARY_FILE"
        else
            echo "[info] summary file not created yet"
        fi
        echo
    } | tee -a "$WATCH_LOG"

    if all_systems_finished; then
        echo "[done] all systems wrote results into ${SUMMARY_FILE}" | tee -a "$WATCH_LOG"
        break
    fi

    if ! screen_session_alive; then
        echo "[stop] smoke screen session ${SMOKE_SCREEN_NAME} is no longer running" | tee -a "$WATCH_LOG"
        break
    fi

    sleep "$SLEEP_SECONDS"
done

write_final_report

{
    echo
    echo "===== SMOKE WATCH DONE ====="
    echo "finished_at=$(date '+%F %T %Z')"
    echo "final_report=${FINAL_REPORT}"
    echo
    cat "$FINAL_REPORT"
} | tee -a "$WATCH_LOG"
