#!/usr/bin/env bash
# Penrose v2.3-zeta 缺口 6 实证：**单次全量**运行器（远端 A100 / CPU 均可）。
# 零轮询：`tail --pid` 在 Linux 内核里零 CPU 阻塞等待，进程退出即返回；
# 若 SSH 会话被切断，`setsid nohup` 保证远端仍在跑，日志留在 run_all.log。
set -u
RUN_DIR="${2:-workspace/experiment_log/v23_zeta}"
DEVICE="${1:-cpu}"
LOG="${RUN_DIR}/run_all.log"

mkdir -p "${RUN_DIR}"
: > "${LOG}"
echo "[zeta] start $(date -u +%Y-%m-%dT%H:%M:%SZ) device=${DEVICE}" | tee -a "${LOG}"

setsid nohup python -u probe_v23_zeta.py --device "${DEVICE}" --out-dir "${RUN_DIR}" \
  >> "${LOG}" 2>&1 < /dev/null &
PID=$!
echo "[zeta] remote pid=${PID} log=${LOG}"

tail --pid="${PID}" -f /dev/null
wait "${PID}"
RC=$?
echo "[zeta] probe exit rc=${RC}"
tail -n 80 "${LOG}"
exit "${RC}"
