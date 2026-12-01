#!/bin/bash
# The job a rented GPU machine runs, the same on AWS and Vast.ai. The launchers
# (scripts/aws/launch.sh, scripts/vast/launch.sh) put the settings in front of this file:
#   PROVIDER=aws|vast  BUCKET  CODE_KEY  JOB=zero_shot|train|eval  MAX_HOURS
#   zero_shot: MODEL (4B or ER), BATCH        train: NAME, ARM (A3 or A4), CONFIG, OVERRIDES
#   eval: NAME, ARM, SPLIT, CKPT (best or last), LIMIT (0 = all), BATCH
#   sam3: SHARD, NSHARDS (its own conda env "sam3", requirements-sam3.txt, instead of msg-nav)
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
LOG=/data/msg-nav.log
case "$JOB" in
  train) TAG=train_$NAME ;;
  eval) TAG=eval_${NAME}_${SPLIT}_$CKPT ;;
  sam3) TAG=sam3_${SHARD}_of_$NSHARDS ;;
  *) TAG=zero_shot_$MODEL ;;
esac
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
if [ "$JOB" = sam3 ]; then  # the scenes' labels.json and the SAM 3 weights (gated on Hugging Face)
  mkdir -p /data/interiorgs && aws s3 cp s3://$BUCKET/data/interiorgs_labels.tar.gz - --only-show-errors \
    | tar -xzf - -C /data/interiorgs || fail "InteriorGS labels download failed"
  if [ ! -f /data/hf/.sam3_ok ]; then
    mkdir -p /data/hf/hub && aws s3 cp s3://$BUCKET/data/sam3_model.tar - --only-show-errors | tar -xf - -C /data/hf/hub \
      && touch /data/hf/.sam3_ok || fail "SAM 3 weights download failed"
  fi
fi
echo "== data ready $(date -Is): $(ls $RUN/views | wc -l) views, $(ls $CODE/data/cache/occupancy | wc -l) occupancy maps"
log_up

# conda env, rebuilt only when the requirements change
if [ "$JOB" = sam3 ]; then ENV=sam3; REQ=requirements-sam3.txt; else ENV=msg-nav; REQ=requirements-cloud.txt; fi
PY=$CONDA/envs/$ENV/bin/python
if ! cmp -s $CODE/$REQ /data/.env_$ENV; then
  rm -rf $CONDA/envs/$ENV
  $CONDA/bin/conda create -y -q -p $CONDA/envs/$ENV python=3.11  # -p: images may set their own envs_dirs
  $PY -m pip install -q --extra-index-url https://download.pytorch.org/whl/cu128 -r $CODE/$REQ \
    && cp $CODE/$REQ /data/.env_$ENV
fi
if [ "$ENV" = msg-nav ]; then
  $PY -m pip install -q -e $CODE --no-deps
  CHECK="import torch, msg_model"
else
  CHECK="import torch, transformers; from transformers import Sam3Model"
fi
if ! $PY -c "$CHECK; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"; then
  fail "env setup failed (no python, torch, the code or GPU in $CONDA/envs/$ENV)"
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
elif [ "$JOB" = eval ]; then
  OUT=/data/train/$NAME
  PRED=$OUT/eval/predictions_$SPLIT$([ "$CKPT" = last ] && echo _last).jsonl
  sync_up() {
    aws s3 sync $OUT/eval s3://$BUCKET/train/$NAME/eval --only-show-errors
    aws s3 cp $LOG s3://$BUCKET/logs/$TAG.log --only-show-errors
  }
  mkdir -p $OUT/eval
  aws s3 cp s3://$BUCKET/train/$NAME/$CKPT.pt $OUT/$CKPT.pt --only-show-errors || fail "no train/$NAME/$CKPT.pt in S3"
  aws s3 sync s3://$BUCKET/train/$NAME/eval $OUT/eval --only-show-errors  # resume a stopped eval
  [ "$PROVIDER" = aws ] && chown -R ubuntu:ubuntu $OUT
  n_all=$($PY -c "import json; print(sum(1 for l in open('$RUN/instructions.jsonl') if (r := json.loads(l))['split'] == '$SPLIT' and r.get('kind') == 'waypoint'))")
  [ "$LIMIT" -gt 0 ] && [ "$LIMIT" -lt "$n_all" ] && n_all=$LIMIT
  (while true; do sleep 300; sync_up; done) & SYNC_PID=$!
  for bs in $BATCH 4 2; do  # smaller batches if a batch runs out of memory
    "${AS[@]}" env HF_HOME=/data/hf $PY scripts/predict.py --run $RUN --ckpt $OUT/$CKPT.pt --arm $ARM --split $SPLIT \
      --out $PRED --label $NAME --batch-size $bs --limit $LIMIT 2>&1 | grep --line-buffered -v -i "warn\|slow image\|Loading checkpoint"
    n_done=$(wc -l < $PRED 2>/dev/null || echo 0)
    echo "== $NAME $CKPT.pt on $SPLIT: $n_done / $n_all after batch $bs"
    [ "$n_done" -ge "$n_all" ] && break
  done
elif [ "$JOB" = sam3 ]; then
  HITS=sam3_hits_$SHARD.jsonl
  sync_up() {
    [ -f $RUN/$HITS ] && aws s3 cp $RUN/$HITS s3://$BUCKET/runs/v0/sam3/$HITS --only-show-errors
    aws s3 cp $LOG s3://$BUCKET/logs/$TAG.log --only-show-errors
  }
  aws s3 cp s3://$BUCKET/runs/v0/sam3/$HITS $RUN/$HITS --only-show-errors 2>/dev/null || true  # resume
  [ "$PROVIDER" = aws ] && chown -R ubuntu:ubuntu $RUN /data/hf
  (while true; do sleep 300; sync_up; done) & SYNC_PID=$!
  "${AS[@]}" env HF_HOME=/data/hf HF_HUB_OFFLINE=1 INTERIORGS_ROOT=/data/interiorgs $PY scripts/sam3_detect.py \
    --run $RUN --shard $SHARD/$NSHARDS --out $RUN/$HITS 2>&1 | grep --line-buffered -v -i "warn"
  echo "== sam3_detect.py exited $(date -Is): $(wc -l < $RUN/$HITS 2>/dev/null || echo 0) views in $HITS"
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
