#!/usr/bin/env bash
# Tear down the Book of Worlds backend. Run this when the demo no longer needs to be live.
#
# The backend is the ONLY thing in this GCP project, which is why teardown is a single
# project delete rather than a list of resources to chase: it takes the Cloud Run service,
# the built image in Artifact Registry, and the OpenAI key in Secret Manager with it.
#
# Cloud Run scales to zero, so an idle service already bills nothing — this is for
# reclaiming the key and the image, not for stopping a meter that is running.
set -euo pipefail

PROJECT="${CERTGYM_GCP_PROJECT:-bookofworlds-abhay}"

echo "This deletes the ENTIRE project '$PROJECT' (Cloud Run service, image, API key secret)."
read -r -p "Type the project id to confirm: " confirm
[ "$confirm" = "$PROJECT" ] || { echo "aborted."; exit 1; }

gcloud projects delete "$PROJECT"

echo
echo "Done. The site does NOT break: /api/* stops answering, probeBackend sees it,"
echo "llmReady stays false, and the archive + book + play mode all still work."
echo "Optional: drop the /bookofworlds/api rewrite from the portfolio's vercel.json,"
echo "and disable .github/workflows/keepwarm.yml so it stops failing on a dead URL."
