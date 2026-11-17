#!/usr/bin/env bash
# Deploy the TEMRAY lens designer to Google Cloud Run (see deploy/CLOUDRUN.md first).
#
#   bash deploy/cloudrun.sh                      # uses the gcloud default project
#   PROJECT=my-project REGION=europe-west1 bash deploy/cloudrun.sh
#
# Cloud Build builds the Dockerfile (linux/amd64) from this folder, stores the image in
# Artifact Registry and deploys one public service.  Cost guards: at most 1 instance,
# scale to zero when idle, request-based billing (CPU only while a request runs).
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-europe-west1}"          # Belgium, a Tier-1 (cheapest) region
SERVICE="${SERVICE:-temray}"
if [ -z "$PROJECT" ]; then
  echo "No Google Cloud project set: run 'gcloud config set project <ID>' or PROJECT=<ID> bash $0" >&2
  exit 1
fi
echo "Deploying service '$SERVICE' to project '$PROJECT', region '$REGION' ..."

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  --project "$PROJECT"

gcloud run deploy "$SERVICE" \
  --project "$PROJECT" \
  --region "$REGION" \
  --source . \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --cpu-boost \
  --concurrency 4 \
  --min-instances 0 \
  --max-instances 1 \
  --timeout 300

URL=$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)')
echo
echo "Live at: $URL"
echo "First request after idle takes ~20-30 s (container start + numba compile)."
