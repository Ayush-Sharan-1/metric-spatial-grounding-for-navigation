#!/bin/bash
# The job a rented GPU machine runs, the same on AWS and Vast.ai. The launchers
# (scripts/aws/launch.sh, scripts/vast/launch.sh) put the settings in front of this file:
#   PROVIDER=aws|vast  BUCKET  CODE_KEY  JOB=zero_shot|train  MAX_HOURS
#   zero_shot: MODEL (4B or ER), BATCH        train: NAME, ARM (A3 or A4), CONFIG, OVERRIDES
# AWS runs it as EC2 user-data (root, first boot, S3 access from the instance role); Vast as the
# onstart script (root, every container start, S3 access from the AWS_* keys in its environment).
#
# 1. conda env with the laptop's exact versions (requirements-cloud.txt);
# 2. code, run data (views + the run's current small files) and the occupancy cache from S3;
# 3. the job, resuming from what S3 already has (a replacement machine continues where the
#    last one stopped, on either provider);
# 4. results and the log go to S3 every 5 minutes and at the end;
# 5. the machine removes itself (AWS: power off = terminate; Vast: destroy), so billing stops.
# A watchdog does step 5 after MAX_HOURS whatever happens, and a setup deadline if the job has not
# started after SETUP_MAX_MIN (60) minutes; downloads have timeouts and retries; a failed step
# removes the machine at once. The log goes to S3 at each setup milestone and every 5 minutes after.
set -uo pipefail
RUN=/data/runs/v0
CODE=/data/code
CONDA=/opt/miniforge
PY=$CONDA/envs/msg-nav/bin/python
LOG=/data/msg-nav.log
if [ "$JOB" = train ]; then TAG=train_$NAME; else TAG=zero_shot_$MODEL; fi
mkdir -p /data
exec > >(tee -a $LOG) 2>&1
echo "== start $(date -Is) provider=$PROVIDER job=$TAG"

log_up() { command -v aws >/dev/null && aws s3 cp $LOG s3://$BUCKET/logs/$TAG.log --only-show-errors; true; }
finish() {  # remove this machine
  echo "== removing the machine $(date -Is)"
  log_up
  if [ "$PROVIDER" = aws ]; then
    shutdown -h now
  else  # instance-scoped key that Vast puts in every container
    curl -sS -X DELETE -H "Authorization: Bearer ${CONTAINER_API_KEY:-}" \
      "https://console.vast.ai/api/v0/instances/${CONTAINER_ID:-}/"
  fi
}

# watchdog, counted from the first start (a Vast container restart does not reset it)
[ -f /data/.started ] || date +%s > /data/.started
LEFT=$(( MAX_HOURS * 3600 - ($(date +%s) - $(cat /data/.started)) ))
[ $LEFT -lt 60 ] && LEFT=60
if [ "$PROVIDER" = aws ]; then
  shutdown -h +$(( LEFT / 60 )) "msg-nav watchdog"
else
  [ -n "${CONTAINER_API_KEY:-}" ] && [ -n "${CONTAINER_ID:-}" ] || echo "!! CONTAINER_API_KEY/CONTAINER_ID missing: the machine cannot remove itself"
  (sleep $LEFT; echo "== watchdog after $MAX_HOURS h"; finish) &
fi
fail() { echo "!! $* ($(date -Is))"; finish; exit 1; }
SETUP_MAX_MIN=${SETUP_MAX_MIN:-60}
rm -f /data/.setup_done
(sleep $(( SETUP_MAX_MIN * 60 )); [ -f /data/.setup_done ] || fail "setup not done after $SETUP_MAX_MIN min") &
# downloads from outside AWS: give up on a stalled connection, retry a few times
fetch() { curl -sSfL --connect-timeout 20 --max-time 900 --retry 3 --retry-delay 10 --retry-all-errors "$1" -o "$2"; }

# Miniforge (no conda on the Vast image; a separate install on the AWS image too)
if [ ! -x $CONDA/bin/conda ]; then
  fetch https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh /tmp/mf.sh \
    || fail "Miniforge download failed"
  bash /tmp/mf.sh -b -p $CONDA || fail "Miniforge install failed"
fi
if ! command -v aws >/dev/null; then  # AWS CLI v2 (on the AWS image already)
  fetch https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip /tmp/awscli.zip || fail "AWS CLI download failed"
  $CONDA/bin/python -c "import zipfile; zipfile.ZipFile('/tmp/awscli.zip').extractall('/tmp')"
  chmod +x /tmp/aws/install /tmp/aws/dist/aws && /tmp/aws/install || fail "AWS CLI install failed"
fi
echo "== tools ready $(date -Is)"; log_up

# code, data, occupancy cache
rm -rf $CODE && mkdir -p $CODE
aws s3 cp s3://$BUCKET/code/$CODE_KEY - --only-show-errors | tar -xzf - -C $CODE || fail "code download failed"
if [ ! -f $RUN/.views_ok ]; then
  mkdir -p $RUN && aws s3 cp s3://$BUCKET/runs/v0/v0.tar - --only-show-errors | tar -xf - -C $RUN && touch $RUN/.views_ok \
    || fail "views download failed"
fi
aws s3 cp s3://$BUCKET/runs/v0/meta.tar.gz - --only-show-errors | tar -xzf - -C $RUN || fail "run files download failed"
mkdir -p $CODE/data/cache && aws s3 cp s3://$BUCKET/data/occupancy.tar.gz - --only-show-errors | tar -xzf - -C $CODE/data/cache \
  || fail "occupancy cache download failed"
echo "== data ready $(date -Is): $(ls $RUN/views | wc -l) views, $(ls $CODE/data/cache/occupancy | wc -l) occupancy maps"
log_up

# conda env, rebuilt only when the requirements change
if ! cmp -s $CODE/requirements-cloud.txt /data/.env_requirements; then
  rm -rf $CONDA/envs/msg-nav
  $CONDA/bin/conda create -y -q -p $CONDA/envs/msg-nav python=3.11  # -p: images may set their own envs_dirs
  $PY -m pip install -q --extra-index-url https://download.pytorch.org/whl/cu128 -r $CODE/requirements-cloud.txt \
    && cp $CODE/requirements-cloud.txt /data/.env_requirements
fi
$PY -m pip install -q -e $CODE --no-deps
if ! $PY -c "import torch, msg_model; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"; then
  fail "env setup failed (no python, torch, msg_model or GPU in $CONDA/envs/msg-nav)"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "== env ready $(date -Is)"
touch /data/.setup_done; log_up

# AWS: run as the image's normal user; Vast: the container is root-only
if [ "$PROVIDER" = aws ]; then chown -R ubuntu:ubuntu /data; AS=(sudo -u ubuntu); else AS=(); fi
cd $CODE

if [ "$JOB" = zero_shot ]; then
  sync_up() {
    aws s3 sync $RUN/eval s3://$BUCKET/runs/v0/eval --only-show-errors --exclude "*" --include "zs_${MODEL}_*/predictions_*.jsonl"
    aws s3 cp $LOG s3://$BUCKET/logs/$TAG.log --only-show-errors
  }
  aws s3 sync s3://$BUCKET/runs/v0/eval $RUN/eval --only-show-errors --exclude "*" --include "zs_${MODEL}_*"
  (while true; do sleep 300; sync_up; done) & SYNC_PID=$!
  for split in val test; do
    n_all=$($PY -c "import json; print(sum(1 for l in open('$RUN/instructions.jsonl') if json.loads(l)['split'] == '$split'))")
    for variant in bare format; do
      for bs in $BATCH 4 2; do  # smaller batches if a batch runs out of memory
        "${AS[@]}" env HF_HOME=/data/hf $PY scripts/run_zero_shot.py --run $RUN --split $split --model $MODEL \
          --variant $variant --batch-size $bs 2>&1 | grep --line-buffered -v -i "warn\|slow image\|Loading checkpoint"
        n_done=$(wc -l < $RUN/eval/zs_${MODEL}_${variant}/predictions_${split}.jsonl 2>/dev/null || echo 0)
        echo "== $split/$variant: $n_done / $n_all after batch $bs"
        [ "$n_done" -ge "$n_all" ] && break
      done
      sync_up
    done
  done
else
  OUT=/data/train/$NAME
  sync_up() {
    aws s3 sync $OUT s3://$BUCKET/train/$NAME --only-show-errors --exclude "*.tmp"
    aws s3 cp $LOG s3://$BUCKET/logs/$TAG.log --only-show-errors
  }
  mkdir -p $OUT && aws s3 sync s3://$BUCKET/train/$NAME $OUT --only-show-errors
  [ "$PROVIDER" = aws ] && chown -R ubuntu:ubuntu $OUT
  if [ -f $OUT/done.json ]; then
    echo "== $NAME already finished (done.json in S3)"
  else
    (while true; do sleep 300; sync_up; done) & SYNC_PID=$!
    # shellcheck disable=SC2086  # OVERRIDES is a list of key=value words
    "${AS[@]}" env HF_HOME=/data/hf $PY scripts/train.py --run $RUN --arm $ARM --out $OUT --config $CONFIG --resume \
      $OVERRIDES 2>&1 | grep --line-buffered -v -i "slow image\|Loading checkpoint"
    echo "== train.py exited $(date -Is): $([ -f $OUT/done.json ] && echo finished || echo 'NOT finished')"
  fi
fi

[ -n "${SYNC_PID:-}" ] && kill $SYNC_PID
sync_up
echo "== done $(date -Is)"
finish
