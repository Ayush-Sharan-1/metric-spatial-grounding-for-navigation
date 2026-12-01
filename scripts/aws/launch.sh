#!/bin/bash
# Launch one AWS GPU machine that runs one job (scripts/cloud/job.sh), then terminates itself.
#
#   scripts/aws/launch.sh zero-shot 4B                       # or ER
#   scripts/aws/launch.sh train a3_measure A3 train.measure=true
#   scripts/aws/launch.sh eval a3_measure A3 --split test        # predictions of its best.pt
#
# Arguments, settings, S3 layout: scripts/cloud/common.sh. AWS settings: TYPE (instance type;
# default g6.xlarge = L4 24 GB, about $0.42/h spot; g6e.xlarge = L40S 48 GB, about $1.67/h), SPOT (1 = spot,
# default; 0 = on-demand). On-demand and spot G quotas are 8 vCPUs each: e.g. two g6.xlarge / g6e.xlarge
# or one g6e.2xlarge; P instances (A100/H100) would need their own quota request. A spot machine that AWS takes back is not replaced: launch the same job
# again (here or on Vast) and it continues from what is in S3.
# Needs: AWS CLI logged in (region us-east-2), the bucket, role/instance profile msg-nav-ec2,
# key pair msg-nav-aws and security group msg-nav-ssh.
source "$(dirname "$0")/../cloud/common.sh"
TYPE=${TYPE:-g6.xlarge}
SPOT=${SPOT:-1}

upload_inputs
AMI=$(aws ssm get-parameter --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id \
      --query Parameter.Value --output text)
SG=$(aws ec2 describe-security-groups --group-names msg-nav-ssh --query "SecurityGroups[0].GroupId" --output text)
USERDATA=$(mktemp)
job_script aws > "$USERDATA"
MARKET=()
[ "$SPOT" = 1 ] && MARKET=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')

aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name msg-nav-aws --security-group-ids "$SG" \
  --iam-instance-profile Name=msg-nav-ec2 "${MARKET[@]}" \
  --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=120,VolumeType=gp3,DeleteOnTermination=true}' \
  --metadata-options HttpTokens=required \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$LABEL},{Key=project,Value=msg-nav}]" \
  --user-data "file://$USERDATA" \
  --query "Instances[0].[InstanceId,InstanceType,Placement.AvailabilityZone]" --output text
rm -f "$USERDATA"
watch_hint
