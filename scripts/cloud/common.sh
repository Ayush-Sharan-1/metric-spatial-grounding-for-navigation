# Shared by scripts/aws/launch.sh and scripts/vast/launch.sh (sourced; runs on the laptop).
#
# Arguments (after the provider's launcher name):
#   zero-shot MODEL                    MODEL: 4B or ER
#   train NAME ARM [key=value ...]     NAME: the run's name (its S3 folder train/NAME/; launching the
#                                      same NAME again resumes it); ARM: A3 or A4; overrides as in
#                                      scripts/train.py
#   eval NAME ARM [--split S] [--ckpt best|last] [--limit N]
#                                      predictions of train/NAME/<ckpt>.pt (default best) on split S
#                                      (default test) -> train/NAME/eval/predictions_S.jsonl
#                                      (predictions_S_last.jsonl for last.pt); resumes; scripts/predict.py;
#                                      --limit N: only the first N instructions (tests)
#   sam3 SHARD NSHARDS                 scripts/sam3_detect.py --shard SHARD/NSHARDS (SAM 3 names for the
#                                      reasoning traces' obstacle points; own conda env, requirements-sam3.txt)
#                                      -> runs/v0/sam3/sam3_hits_SHARD.jsonl; resumes. AWS only for now (the
#                                      Vast S3 key cannot write runs/v0/sam3/)
# Settings (environment): MAX_HOURS (watchdog; 10 for zero-shot and eval, 24 for training), BATCH
# (zero-shot and eval batch size, 8), CONFIG (configs/train_v0.toml), LOCAL_RUN (the laptop's run folder).
#
# S3 layout (bucket msg-nav-<account>-use2, region us-east-2):
#   code/<launch>.tar.gz   the code at launch time (tracked and untracked, not git-ignored files)
#   runs/v0/v0.tar         the views (uploaded once by hand)
#   runs/v0/meta.tar.gz    the run's other files the jobs need (config, instructions, measuring
#                          questions, scenes, geometry cache), from LOCAL_RUN
#   data/occupancy.tar.gz  data/cache/occupancy (validation during training needs it)
#                          Both are packed and uploaded at launch only when their files changed
#                          (fingerprint of paths, sizes, times in <name>.fp next to them): syncing
#                          ~15,000 small files one by one from the E: drive took half an hour.
#   runs/v0/eval/zs_*/     zero-shot predictions     train/NAME/   training output
#   runs/v0/sam3/          sam3 job output
#   data/sam3_model.tar    facebook/sam3 (gated) as a Hugging Face cache folder, from the laptop's
#                          cache (uploaded by hand, private copy; the SAM licence allows it)
#   data/interiorgs_labels.tar.gz  every scene's InteriorGS labels.json (sam3 job; packed like meta)
#   train/NAME/eval/       that run's predictions (eval jobs)
#   logs/<job>.log         each job's log, updated every 5 minutes
#   egress/YYYY-MM/...     one empty object per Vast launch: its GB of egress (scripts/cloud/egress.py)
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH
export AWS_DEFAULT_REGION=us-east-2
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
LOCAL_RUN=${LOCAL_RUN:-/mnt/e/metric-spatial-grounding-for-navigation/runs/v0}
ACC=$(aws sts get-caller-identity --query Account --output text)
BUCKET=msg-nav-$ACC-use2

JOB_ARG=${1:?"job: zero-shot MODEL | train NAME ARM [key=value ...] | eval NAME ARM [--split S] [--ckpt best|last] [--limit N] | sam3 SHARD NSHARDS"}
case "$JOB_ARG" in
  zero-shot)
    JOB=zero_shot; MODEL=${2:?model: 4B or ER}; MAX_HOURS=${MAX_HOURS:-10}; BATCH=${BATCH:-8}
    [[ "$MODEL" =~ ^(4B|ER)$ ]] || { echo "model must be 4B or ER" >&2; exit 2; }
    TAG=zero_shot_$MODEL; LABEL=msg-nav-zs-$MODEL
    JOB_VARS=(JOB MODEL BATCH MAX_HOURS) ;;
  train)
    JOB=train; NAME=${2:?run name}; ARM=${3:?arm: A3 or A4}; shift 3
    [[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "name: letters, digits, _ . - only" >&2; exit 2; }
    [[ "$ARM" =~ ^(A3|A4)$ ]] || { echo "arm must be A3 or A4" >&2; exit 2; }
    OVERRIDES="$*"; CONFIG=${CONFIG:-configs/train_v0.toml}; MAX_HOURS=${MAX_HOURS:-24}
    TAG=train_$NAME; LABEL=msg-nav-train-$NAME
    JOB_VARS=(JOB NAME ARM CONFIG OVERRIDES MAX_HOURS) ;;
  eval)
    JOB=eval; NAME=${2:?run name}; ARM=${3:?arm: A3 or A4}; shift 3
    SPLIT=test; CKPT=best; LIMIT=0
    while [ $# -gt 0 ]; do
      case "$1" in
        --split) SPLIT=${2:?--split S}; shift 2 ;;
        --ckpt) CKPT=${2:?--ckpt best or last}; shift 2 ;;
        --limit) LIMIT=${2:?--limit N}; shift 2 ;;
        *) echo "eval: unknown argument $1 (--split S, --ckpt best|last, --limit N)" >&2; exit 2 ;;
      esac
    done
    [[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "name: letters, digits, _ . - only" >&2; exit 2; }
    [[ "$ARM" =~ ^(A3|A4)$ ]] || { echo "arm must be A3 or A4" >&2; exit 2; }
    [[ "$SPLIT" =~ ^(train|val|test)$ ]] || { echo "split must be train, val or test" >&2; exit 2; }
    [[ "$CKPT" =~ ^(best|last)$ ]] || { echo "ckpt must be best or last" >&2; exit 2; }
    [[ "$LIMIT" =~ ^[0-9]+$ ]] || { echo "limit must be a number" >&2; exit 2; }
    aws s3 ls "s3://$BUCKET/train/$NAME/$CKPT.pt" >/dev/null || { echo "no s3://$BUCKET/train/$NAME/$CKPT.pt" >&2; exit 1; }
    MAX_HOURS=${MAX_HOURS:-10}; BATCH=${BATCH:-8}
    TAG=eval_${NAME}_${SPLIT}_$CKPT; LABEL=msg-nav-eval-$NAME-$SPLIT
    JOB_VARS=(JOB NAME ARM SPLIT CKPT LIMIT BATCH MAX_HOURS) ;;
  sam3)
    JOB=sam3; SHARD=${2:?shard (0-based)}; NSHARDS=${3:?number of shards}
    [[ "$SHARD" =~ ^[0-9]+$ && "$NSHARDS" =~ ^[0-9]+$ ]] && [ "$SHARD" -lt "$NSHARDS" ] \
      || { echo "sam3: SHARD NSHARDS, numbers, 0 <= SHARD < NSHARDS" >&2; exit 2; }
    aws s3 ls "s3://$BUCKET/data/sam3_model.tar" >/dev/null || { echo "no s3://$BUCKET/data/sam3_model.tar" >&2; exit 1; }
    MAX_HOURS=${MAX_HOURS:-6}
    TAG=sam3_${SHARD}_of_$NSHARDS; LABEL=msg-nav-sam3-$SHARD-of-$NSHARDS
    JOB_VARS=(JOB SHARD NSHARDS MAX_HOURS) ;;
  *) echo "unknown job $JOB_ARG (zero-shot, train, eval or sam3)" >&2; exit 2 ;;
esac

pack_up() {  # pack_up DIR KEY ITEM...: ITEMs under DIR as s3://BUCKET/KEY.tar.gz, if they changed
  local dir=$1 key=$2 fp old tgz
  shift 2
  fp=$(cd "$dir" && find "$@" -type f -printf '%p %s %T@\n' | sort | sha1sum | cut -c1-40)
  old=$(aws s3 cp "s3://$BUCKET/$key.fp" - 2>/dev/null || true)
  if [ "$fp" = "$old" ]; then echo "$key.tar.gz unchanged"; return; fi
  tgz=$(mktemp --suffix=.tar.gz)
  (cd "$dir" && tar -czf "$tgz" "$@")
  aws s3 cp "$tgz" "s3://$BUCKET/$key.tar.gz" --only-show-errors
  printf '%s' "$fp" | aws s3 cp - "s3://$BUCKET/$key.fp" --only-show-errors
  echo "$key.tar.gz uploaded ($(du -h "$tgz" | cut -f1))"
  rm -f "$tgz"
}

upload_inputs() {  # code bundle, the run's small files, the occupancy cache
  CODE_KEY=$TAG-$(date +%Y%m%d-%H%M%S).tar.gz
  local tgz
  tgz=$(mktemp --suffix=.tar.gz)
  (cd "$REPO" && git ls-files -co --exclude-standard -z | tar --null -czf "$tgz" -T -)
  aws s3 cp "$tgz" "s3://$BUCKET/code/$CODE_KEY" --only-show-errors
  echo "code uploaded: code/$CODE_KEY ($(du -h "$tgz" | cut -f1))"
  rm -f "$tgz"
  local extra=()  # Phase 4 reasoning traces, once they exist
  mapfile -t extra < <(cd "$LOCAL_RUN" && ls reasoning*.jsonl 2>/dev/null)
  pack_up "$LOCAL_RUN" runs/v0/meta config.json instructions.jsonl measure.jsonl "${extra[@]}" scenes cache
  pack_up "$REPO/data/cache" data/occupancy occupancy
  if [ "$JOB" = sam3 ]; then
    local root=${INTERIORGS_ROOT:-$HOME/datasets/interiorgs} labels=()
    mapfile -t labels < <(cd "$root" && ls -d -- */labels.json)
    pack_up "$root" data/interiorgs_labels "${labels[@]}"
  fi
}

job_script() {  # the settings followed by scripts/cloud/job.sh, for the provider $1
  local PROVIDER=$1 v
  echo '#!/bin/bash'
  for v in PROVIDER BUCKET CODE_KEY "${JOB_VARS[@]}"; do printf '%s=%q\n' "$v" "${!v}"; done
  tail -n +2 "$REPO/scripts/cloud/job.sh"
}

watch_hint() {
  echo "log:     aws s3 cp s3://$BUCKET/logs/$TAG.log - | tail"
  [ "$JOB" = train ] && echo "output:  aws s3 ls s3://$BUCKET/train/$NAME/"
  [ "$JOB" = eval ] && echo "output:  aws s3 ls s3://$BUCKET/train/$NAME/eval/"
  [ "$JOB" = sam3 ] && echo "output:  aws s3 ls s3://$BUCKET/runs/v0/sam3/"
  return 0
}
