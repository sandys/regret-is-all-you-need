#!/bin/bash
set -e

#============================================
# FAIL-FAST VALIDATION
# Check required files BEFORE starting agent
#============================================

echo "========================================"
echo "SWE-RL Agent Pre-flight Checks"
echo "========================================"

# Check GCP Service Account (for Gemini API)
GCP_CREDS="${GOOGLE_APPLICATION_CREDENTIALS:-/app/secrets/gcp-service-account.json}"
if [ ! -f "$GCP_CREDS" ]; then
    echo ""
    echo "ERROR: GCP Service Account JSON not found!"
    echo "Expected: $GCP_CREDS"
    echo ""
    echo "Gemini API requires a GCP service account with Vertex AI access."
    echo "Please place your service account JSON at:"
    echo "  secrets/gcp-service-account.json"
    echo ""
    exit 1
fi

# Validate JSON structure and extract project ID
PROJECT_ID=$(python3 -c "import json; print(json.load(open('$GCP_CREDS')).get('project_id', ''))" 2>/dev/null || echo "")
if [ -z "$PROJECT_ID" ]; then
    echo ""
    echo "ERROR: Invalid GCP Service Account JSON!"
    echo "File exists but missing 'project_id' field."
    echo "Please ensure you have a valid service account JSON."
    echo ""
    exit 1
fi
echo "[OK] GCP credentials found (project: $PROJECT_ID)"

# Verify Vertex AI SDK is installed
if ! python3 -c "import vertexai" 2>/dev/null; then
    echo ""
    echo "ERROR: google-cloud-aiplatform not installed!"
    echo "Run: pip install google-cloud-aiplatform"
    echo ""
    exit 1
fi
echo "[OK] Vertex AI SDK installed"

echo "========================================"
echo "Pre-flight checks passed!"
echo "========================================"
echo ""

# Execute the command passed to the container
exec "$@"
