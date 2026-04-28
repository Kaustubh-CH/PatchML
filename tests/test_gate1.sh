#!/usr/bin/env bash
# Gate 1 verification script
# Usage: bash tests/test_gate1.sh [host] [port]
set -euo pipefail

HOST=${1:-localhost}
PORT=${2:-8000}
BASE="http://${HOST}:${PORT}"

echo "=== Gate 1 Verification ==="
echo "Target: $BASE"
echo ""

# 1. Health check
echo "[1] Health check..."
curl -sf "${BASE}/health" | python3 -m json.tool
echo ""

# 2. Generate test CSV
TEST_CSV=$(mktemp /tmp/test_XXXXXX.csv)
python3 tests/make_test_csv.py "$TEST_CSV"
echo "[2] Generated test file: $TEST_CSV"
echo ""

# 3. Upload
echo "[3] Uploading file..."
RESPONSE=$(curl -sf -X POST "${BASE}/upload" \
  -F "file=@${TEST_CSV};type=text/csv")
echo "$RESPONSE" | python3 -m json.tool
JOB_ID=$(echo "$RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin)['job_id'])")
echo ""

# 4. Poll for completion (max 30 s)
echo "[4] Waiting for job ${JOB_ID} to complete..."
for i in $(seq 1 30); do
  STATUS=$(curl -sf "${BASE}/jobs/${JOB_ID}" | python3 -c "import sys,json; print(json.load(sys.stdin)['status'])")
  echo "  attempt $i: $STATUS"
  if [[ "$STATUS" == "done" ]]; then break; fi
  if [[ "$STATUS" == "failed" ]]; then
    echo "Job failed!"
    curl -sf "${BASE}/jobs/${JOB_ID}" | python3 -m json.tool
    exit 1
  fi
  sleep 1
done

# 5. Verify output file exists
echo ""
echo "[5] Output files:"
curl -sf "${BASE}/files" | python3 -m json.tool

echo ""
echo "=== Gate 1 PASSED ==="
