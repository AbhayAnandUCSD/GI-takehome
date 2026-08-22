#!/usr/bin/env bash
# Deploy the freeform backend to Cloud Run — the free-tier host behind
# abhayanand.com/bookofworlds.
#
#   scripts/deploy_cloudrun.sh
#
# One-time setup this script assumes is already done (see the README for the commands):
#   * the project exists and has billing linked
#   * run / cloudbuild / artifactregistry / secretmanager APIs are enabled
#   * the OpenAI key is in Secret Manager as `openai-api-key`, and the runtime service
#     account holds roles/secretmanager.secretAccessor on it
#
# Teardown is `gcloud projects delete "$PROJECT"` — the project holds nothing else.
set -euo pipefail

PROJECT="${CERTGYM_GCP_PROJECT:-bookofworlds-abhay}"
REGION="${CERTGYM_GCP_REGION:-us-west1}"
SERVICE="${CERTGYM_GCP_SERVICE:-bookofworlds-api}"

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# --cpu 2 is the whole reason this is not on a free 0.1-CPU box: the gate is CPU-bound
#   search, and on a tenth of a core a complex prompt took 4m15s and timed out upstream.
# --timeout 900 is the ceiling for one generate; the repair loop can legitimately take
#   minutes, and Cloud Run's 300s default would sever a request that was still working.
# --max-instances 1 is a CORRECTNESS constraint, not a cost one. The spend ledger is a
#   file on the instance's own disk, so two instances would keep two ledgers and each
#   would happily spend the full daily cap. One instance, one ledger, one cap.
# --concurrency 8 because generation is CPU-bound; the default 80 would let a crowd
#   thrash two cores into timing every request out.
# --no-cpu-throttling is deliberately NOT set: CPU only while a request is in flight is
#   exactly the free-tier shape, and nothing here runs between requests.
gcloud run deploy "$SERVICE" \
  --project="$PROJECT" \
  --region="$REGION" \
  --source=. \
  --allow-unauthenticated \
  --cpu=2 \
  --memory=2Gi \
  --timeout=900 \
  --max-instances=1 \
  --concurrency=8 \
  --set-secrets=OPENAI_API_KEY=openai-api-key:latest \
  --set-env-vars=CERTGYM_DAILY_USD=15,CERTGYM_MONTHLY_USD=300,CERTGYM_CONCURRENCY=0,OPENAI_MODEL=gpt-5.6-terra

URL="$(gcloud run services describe "$SERVICE" --project="$PROJECT" --region="$REGION" --format='value(status.url)')"
echo
echo "Backend URL: $URL"
echo
curl -sS --max-time 60 "$URL/api/health" && echo
echo
echo "If the URL changed, rewire the two places that hardcode it:"
echo "  * Portfolio/vercel.json  -> /bookofworlds/api/:path* rewrite"
echo "  * gh variable set CERTGYM_BACKEND_URL --body $URL   (keepwarm.yml)"
