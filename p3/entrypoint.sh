#!/bin/sh
set -eu

STAGE="${IOC_STAGE:-p3}"
TARGET_DIR="${IOC_TARGET_DIR:-/workspace}"
CHROMA_DIR="${IOC_CHROMA_DIR:-/data/chroma}"

mkdir -p "${TARGET_DIR}" "${CHROMA_DIR}"

case "${STAGE}" in
    p1)
        if [ -f /app/p1/index.py ]; then
            exec python -m p1.index "${TARGET_DIR}" --watch --serve --host 0.0.0.0 --port 8000
        fi
        ;;
    p2)
        if [ -f /app/p2/app.py ]; then
            exec uvicorn p2.app:create_p2_app --factory --host 0.0.0.0 --port 8000
        fi
        ;;
    p3)
        if [ -f /app/p3/app.py ]; then
            exec uvicorn p3.app:create_p3_app --factory --host 0.0.0.0 --port 8000
        fi
        ;;
    bonus)
        if [ -f /app/bonus/app.py ]; then
            exec uvicorn bonus.app:create_bonus_app --factory --host 0.0.0.0 --port 8000
        fi
        ;;
    *)
        echo "Unknown IOC_STAGE: ${STAGE} (expected p1, p2, p3, or bonus)" >&2
        exit 1
        ;;
esac

echo "Stage '${STAGE}' entrypoint not implemented yet; running bootstrap health server on :8000"
exec python -c '
import json, os
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"status": "bootstrap", "stage": os.getenv("IOC_STAGE", "p3")}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

HTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
'
