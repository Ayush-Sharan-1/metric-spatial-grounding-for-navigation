#!/bin/bash
# Launch one Vast.ai GPU machine that runs one job (scripts/cloud/job.sh), then destroys itself.
# Same jobs and S3 folders as scripts/aws/launch.sh, so a job can move between the two.
#
#   scripts/vast/launch.sh zero-shot 4B                      # or ER
#   scripts/vast/launch.sh train a3_measure A3 train.measure=true
#   scripts/vast/launch.sh eval a3_measure A3 --split test      # predictions of its best.pt
#   DRY_RUN=1 scripts/vast/launch.sh train ...               # show the offer it would rent, rent nothing
#
# Arguments, settings, S3 layout: scripts/cloud/common.sh. Vast settings: MIN_VRAM_GB (24),
# GPU (e.g. RTX_4090, L40S, A100_SXM4; default any), MAX_DPH (most $/hour, 1.5), DISK (GB, 100),
# QUERY (extra `vastai search offers` filters), ALLOW_CN (1: also hosts in China). Prints this month's AWS egress first (free up to
# 100 GB; scripts/cloud/egress.py) and records each launch in it. On-demand, verified hosts, the cheapest offer that
# passes (Ampere or newer: bf16). Machines: `vastai show instances`; ssh: `vastai ssh-url <id>`; remove by hand:
# `vastai destroy instance <id>`.
# Needs: vastai CLI with your API key, the AWS CLI logged in, and the S3 key for Vast machines in
# the AWS CLI profile msg-nav-vast (IAM user msg-nav-vast: read and write in the bucket, nothing else).
source "$(dirname "$0")/../cloud/common.sh"
MIN_VRAM_GB=${MIN_VRAM_GB:-24}
MAX_DPH=${MAX_DPH:-1.5}
DISK=${DISK:-100}
IMAGE=vastai/base-image:cuda-12.8.1-auto
VAST=vastai

KEY_ID=$(aws configure get aws_access_key_id --profile msg-nav-vast 2>/dev/null || true)
KEY_SECRET=$(aws configure get aws_secret_access_key --profile msg-nav-vast 2>/dev/null || true)
[ -n "$KEY_ID" ] && [ -n "$KEY_SECRET" ] || { echo "no AWS profile msg-nav-vast (S3 key for Vast machines)" >&2; exit 1; }

# rent the cheapest matching offer; searched after the upload, which can take minutes
find_offer() {
  Q="num_gpus=1 gpu_ram>=$MIN_VRAM_GB verified=true rentable=true rented=false cuda_vers>=12.8 compute_cap>=800 reliability>=0.98"
  Q="$Q disk_space>=$DISK inet_down>=300 dph<=$MAX_DPH ${GPU:+gpu_name=$GPU} ${QUERY:-}"
  [ "${ALLOW_CN:-0}" = 1 ] || Q="$Q geolocation!=CN"  # GitHub, pip and Hugging Face are often slow or blocked there
  OFFER=$($VAST search offers "$Q" -o dph --limit 5 --raw | python3 -c "
import json, sys
offers = json.load(sys.stdin)
for o in offers:
    print(f\"  {o['id']}: {o['gpu_name']} {o['gpu_ram'] / 1024:.0f} GB, \${o['dph_total']:.3f}/h, \"
          f\"{o['inet_down']:.0f} Mb/s down, {o.get('geolocation')}, reliability {o['reliability2']:.3f}\", file=sys.stderr)
print(offers[0]['id'] if offers else '')")
  [ -n "$OFFER" ] || { echo "no offer matches: $Q" >&2; exit 1; }
  echo "renting offer $OFFER (the cheapest above)"
}

egress_check() {  # this month's AWS egress and what this machine will pull (scripts/cloud/egress.py)
  local resume=""
  [ "$JOB" = train ] && resume=train/$NAME/last.pt
  [ "$JOB" = eval ] && resume=train/$NAME/$CKPT.pt
  LAUNCH_GB=$(python3 "$REPO/scripts/cloud/egress.py" launch-gb --bucket "$BUCKET" --resume "$resume")
  python3 "$REPO/scripts/cloud/egress.py" report --bucket "$BUCKET" --add-gb "$LAUNCH_GB" || true
}

if [ "${DRY_RUN:-0}" = 1 ]; then egress_check; find_offer; exit 0; fi

upload_inputs
egress_check
find_offer

JOBFILE=$(mktemp)
job_script vast > "$JOBFILE"
# onstart: write the job to a file and run it in the background, so the container start does not wait
ONSTART=$(printf "cat > /root/msg-nav-job.sh <<'MSG_NAV_JOB'\n%s\nMSG_NAV_JOB\nsetsid nohup bash /root/msg-nav-job.sh > /dev/null 2>&1 &\n" "$(cat "$JOBFILE")")
rm -f "$JOBFILE"
[ ${#ONSTART} -lt 16000 ] || { echo "onstart script too long (${#ONSTART} bytes; Vast's limit is 16 KB)" >&2; exit 1; }

OUT=$($VAST create instance "$OFFER" --image "$IMAGE" --disk "$DISK" --label "$LABEL" --ssh --direct --cancel-unavail \
  --env "-e AWS_ACCESS_KEY_ID=$KEY_ID -e AWS_SECRET_ACCESS_KEY=$KEY_SECRET -e AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION" \
  --onstart-cmd "$ONSTART" --raw)
INSTANCE=$(printf '%s' "$OUT" | python3 -c "import json, sys; d = json.load(sys.stdin); print(d['new_contract'] if d.get('success') else '')" 2>/dev/null || true)
[ -n "$INSTANCE" ] || { echo "vastai create instance failed: $OUT" >&2; exit 1; }
echo "instance $INSTANCE started (offer $OFFER)"
python3 "$REPO/scripts/cloud/egress.py" record --bucket "$BUCKET" --tag "$TAG" --gb "$LAUNCH_GB"
watch_hint
