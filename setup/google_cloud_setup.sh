#!/usr/bin/env bash
# One-time Google Cloud setup for this repository's dev-set runs. Run it in Google Cloud Shell, signed in as the
# project's owner:
#   curl -sL https://raw.githubusercontent.com/Coffey333/MC_AI_GOOGLE_PLE/main/setup/google_cloud_setup.sh | bash -s -- PROJECT_ID
#
# What it does, only in PROJECT_ID (safe to run again):
#   1. checks that billing is linked;
#   2. turns on the Vertex AI API and the three sign-in APIs the runs need;
#   3. creates a service account, ple-runner, that may call Vertex AI models in this project;
#   4. lets workflows on the main branch of this one GitHub repository act as ple-runner, with short-lived sign-ins and
#      no key file (Workload Identity Federation);
#   5. creates a $10 monthly budget alert for this project (email only, it does not stop spending).
# It calls no model, creates no key and prints no secret.
set -uo pipefail

PROJECT="${1:-}"
REPO_ID="1491537909"   # Coffey333/MC_AI_GOOGLE_PLE
POOL="ple-github"
PROVIDER="ple-main"
ACCOUNT="ple-runner"
BUDGET='PLE 10 dollar alert'

say() { printf '%s\n' "$*"; }
stop() { say ""; say "STOPPED: $1"; say "Nothing is broken. Send this screen to Claude."; exit 1; }
again() { # retry a command that may need new settings to spread first
  local n
  for n in 1 2 3 4 5 6; do "$@" >/dev/null 2>/tmp/ple_err && return 0; sleep 10; done
  return 1
}
why() { tail -n 3 /tmp/ple_err 2>/dev/null; }

main() {  # one function, so bash has read the whole script before any command runs
[ -n "$PROJECT" ] || stop "no project ID was given"
command -v gcloud >/dev/null || stop "gcloud is missing; run this in Google Cloud Shell"

say "1/5 Checking the project and its billing..."
NUMBER=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)' 2>/tmp/ple_err) || { why; stop "this Google account cannot open project $PROJECT"; }
gcloud services enable cloudbilling.googleapis.com --project="$PROJECT" --quiet >/dev/null 2>&1
BILLING=$(gcloud billing projects describe "$PROJECT" --format='value(billingEnabled)' 2>/tmp/ple_err)
[ "$BILLING" = "True" ] || { why; stop "billing is not on for this project"; }

say "2/5 Turning on the APIs (this can take a minute)..."
gcloud services enable aiplatform.googleapis.com iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com \
  --project="$PROJECT" --quiet >/dev/null 2>/tmp/ple_err || { why; stop "an API did not turn on"; }

say "3/5 Creating the runner account..."
EMAIL="$ACCOUNT@$PROJECT.iam.gserviceaccount.com"
gcloud iam service-accounts describe "$EMAIL" --project="$PROJECT" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$ACCOUNT" --project="$PROJECT" --display-name="PLE dev-set runs" >/dev/null 2>/tmp/ple_err ||
  { why; stop "the runner account was not created"; }
for ROLE in roles/aiplatform.user roles/serviceusage.serviceUsageConsumer; do
  again gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$EMAIL" --role="$ROLE" \
    --condition=None --quiet || { why; stop "the runner account did not get $ROLE"; }
done

say "4/5 Letting this one GitHub repository use it..."
gcloud iam workload-identity-pools describe "$POOL" --project="$PROJECT" --location=global >/dev/null 2>&1 ||
  again gcloud iam workload-identity-pools create "$POOL" --project="$PROJECT" --location=global \
    --display-name="PLE GitHub runs" || { why; stop "the GitHub link (pool) was not created"; }
gcloud iam workload-identity-pools providers describe "$PROVIDER" --project="$PROJECT" --location=global \
  --workload-identity-pool="$POOL" >/dev/null 2>&1 ||
  again gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --project="$PROJECT" --location=global \
    --workload-identity-pool="$POOL" --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository_id=assertion.repository_id" \
    --attribute-condition="assertion.repository_id == '$REPO_ID' && assertion.ref == 'refs/heads/main'" ||
  { why; stop "the GitHub link (provider) was not created"; }
again gcloud iam service-accounts add-iam-policy-binding "$EMAIL" --project="$PROJECT" \
  --role=roles/iam.workloadIdentityUser --condition=None --quiet \
  --member="principalSet://iam.googleapis.com/projects/$NUMBER/locations/global/workloadIdentityPools/$POOL/attribute.repository_id/$REPO_ID" ||
  { why; stop "the GitHub repository was not linked to the runner account"; }

say "5/5 Creating the \$10 budget alert..."
ALERT="not created (set it by hand later)"
BA=$(gcloud billing projects describe "$PROJECT" --format='value(billingAccountName)' 2>/dev/null)
BA="${BA#billingAccounts/}"
if [ -n "$BA" ] && gcloud services enable billingbudgets.googleapis.com --project="$PROJECT" --quiet >/dev/null 2>&1; then
  if gcloud billing budgets list --billing-account="$BA" --billing-project="$PROJECT" --format='value(displayName)' 2>/dev/null | grep -qxF "$BUDGET"; then
    ALERT="on"
  elif again gcloud billing budgets create --billing-account="$BA" --billing-project="$PROJECT" --display-name="$BUDGET" \
      --budget-amount=10 --filter-projects="projects/$PROJECT" --threshold-rule=percent=0.5 --threshold-rule=percent=1.0; then
    ALERT="on"
  fi
fi

say ""
say "=========== ALL DONE ==========="
say "Send Claude a screenshot of this:"
say "project:  $PROJECT"
say "number:   $NUMBER"
say "billing:  on"
say "vertex:   on"
say "github:   linked"
say "budget:   $ALERT"
say "================================"
}

main </dev/null
