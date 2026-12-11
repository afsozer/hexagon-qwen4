#!/bin/zsh
# Manage optional headless qwen4_android HTTP server (127.0.0.1:8765) over ADB.
# Usage:
#   ADB_SERIAL=<serial> ./scripts/hexa-server.sh {start|stop|status|log}
set -e

ADB="${ADB:-adb}"
ADB_ARGS=()
[ -n "${ADB_SERIAL:-}" ] && ADB_ARGS+=(-s "$ADB_SERIAL")
CMD="${1:-start}"

case "$CMD" in
  start)
    "$ADB" "${ADB_ARGS[@]}" shell "killall qwen4_android 2>/dev/null || true; sleep 0.3; setsid env ADSP_LIBRARY_PATH='/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp' /data/local/tmp/qwen4_android --dir /data/local/tmp/qwen4 --dense qwen4_dense_q4.bin --npu --threads 8 --cache-mb 2048 --max-seq 131072 --serve 8765 </dev/null >/data/local/tmp/hexa_srv.log 2>&1 &"
    sleep 1
    "$ADB" "${ADB_ARGS[@]}" shell "cat /data/local/tmp/hexa_srv.log"
    ;;
  stop)
    "$ADB" "${ADB_ARGS[@]}" shell "killall qwen4_android 2>/dev/null || true"
    echo "Hexa server stopped."
    ;;
  status)
    "$ADB" "${ADB_ARGS[@]}" shell "pidof qwen4_android || echo 'NOT_RUNNING'"
    "$ADB" "${ADB_ARGS[@]}" shell "printf 'GET /v1/status HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n' | nc 127.0.0.1 8765 2>/dev/null || true"
    ;;
  log)
    "$ADB" "${ADB_ARGS[@]}" shell "tail -n 40 /data/local/tmp/hexa_srv.log 2>/dev/null || echo 'No log'"
    ;;
  *)
    echo "Usage: $0 {start|stop|status|log}" >&2
    exit 2
    ;;
esac
