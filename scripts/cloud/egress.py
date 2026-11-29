"""This month's internet egress from the AWS account: free up to 100 GB a month, then about $0.09/GB.
Data leaves AWS when a Vast machine pulls its inputs from S3 (about 5.6 GB per launch) or when
files are downloaded to the laptop; AWS machines in us-east-2 read the bucket for free.

    python3 scripts/cloud/egress.py report --bucket B [--add-gb 5.6]     # also: make it a warning
    python3 scripts/cloud/egress.py launch-gb --bucket B [--resume train/NAME/last.pt]
    python3 scripts/cloud/egress.py record --bucket B --tag TAG --gb 5.6

Two sources. Cost Explorer: all egress, but up to about a day behind ($0.01 per query). The
launch ledger: one empty object per Vast launch, egress/YYYY-MM/<YYYYMMDD-HHMMSS>__<job>__<GB>GB,
written by scripts/vast/launch.sh. Estimate = Cost Explorer + ledger entries from today and
yesterday (UTC); yesterday may be counted twice, which errs on the high side.
Plain python3 (standard library) and the AWS CLI, on the laptop.
"""

import argparse
import datetime as dt
import json
import subprocess
import sys

FREE_GB = 100.0
PRICE_PER_GB = 0.09
LAUNCH_INPUTS = ["runs/v0/v0.tar", "runs/v0/meta.tar.gz", "data/occupancy.tar.gz"]


def aws(*args) -> str:
    return subprocess.run(["aws", *args], check=True, capture_output=True, text=True).stdout


def cost_explorer_gb(month_start: dt.date, today: dt.date) -> float | None:
    """Internet egress (usage types ending in DataTransfer-Out-Bytes) this month, in GB."""
    try:
        out = aws("ce", "get-cost-and-usage", "--region", "us-east-1", "--granularity", "MONTHLY",
                  "--time-period", f"Start={month_start},End={today + dt.timedelta(days=1)}",
                  "--metrics", "UsageQuantity", "--group-by", "Type=DIMENSION,Key=USAGE_TYPE", "--output", "json")
    except subprocess.CalledProcessError as e:
        print(f"  (Cost Explorer query failed: {e.stderr.strip()[:200]})", file=sys.stderr)
        return None
    return sum(float(g["Metrics"]["UsageQuantity"]["Amount"])
               for r in json.loads(out)["ResultsByTime"] for g in r["Groups"]
               if g["Keys"][0].endswith("DataTransfer-Out-Bytes"))


def ledger(bucket: str, month: str) -> list[tuple[dt.date, str, float]]:
    out = aws("s3api", "list-objects-v2", "--bucket", bucket, "--prefix", f"egress/{month}/",
              "--query", "Contents[].Key", "--output", "json")
    rows = []
    for key in json.loads(out) or []:
        stamp, tag, gb = key.rsplit("/", 1)[1].split("__")
        rows.append((dt.datetime.strptime(stamp, "%Y%m%d-%H%M%S").date(), tag, float(gb.removesuffix("GB"))))
    return rows


def object_gb(bucket: str, key: str) -> float:
    try:
        return int(aws("s3api", "head-object", "--bucket", bucket, "--key", key,
                       "--query", "ContentLength", "--output", "text")) / 1e9
    except subprocess.CalledProcessError:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report", "launch-gb", "record"])
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--add-gb", type=float, default=0.0, help="report: a launch about to add this much")
    ap.add_argument("--resume", default="", help="launch-gb: the checkpoint the machine will pull, if any")
    ap.add_argument("--tag", default="")
    ap.add_argument("--gb", type=float, default=0.0)
    a = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    today, month = now.date(), now.strftime("%Y-%m")

    if a.cmd == "launch-gb":  # what one Vast machine downloads from S3 (the code bundle is ~0.1 MB)
        print(f"{sum(object_gb(a.bucket, k) for k in LAUNCH_INPUTS + ([a.resume] if a.resume else [])):.2f}")
        return
    if a.cmd == "record":
        tag = a.tag.replace("__", "_").replace("/", "_")
        aws("s3api", "put-object", "--bucket", a.bucket, "--key", f"egress/{month}/{now:%Y%m%d-%H%M%S}__{tag}__{a.gb:.2f}GB")
        return

    ce = cost_explorer_gb(today.replace(day=1), today)
    rows = ledger(a.bucket, month)
    recent = sum(gb for d, _, gb in rows if d >= today - dt.timedelta(days=1))
    est = (ce or 0.0) + recent
    after = est + a.add_gb
    ce_txt = "unavailable" if ce is None else f"{ce:.1f} GB"
    print(f"AWS egress in {month}: about {est:.1f} GB of the free {FREE_GB:.0f} GB "
          f"(Cost Explorer {ce_txt}, up to a day behind; + {recent:.1f} GB from Vast launches today/yesterday; "
          f"{len(rows)} Vast launches this month, {sum(gb for *_, gb in rows):.1f} GB)")
    if a.add_gb:
        print(f"  this launch adds about {a.add_gb:.1f} GB -> {after:.1f} GB")
    if after > FREE_GB:
        print(f"  WARNING: past the free {FREE_GB:.0f} GB; the extra {after - FREE_GB:.1f} GB costs about "
              f"${PRICE_PER_GB * (after - FREE_GB):.2f} (Cloudflare R2 for the inputs would make it free)")
    elif after > 0.8 * FREE_GB:
        print(f"  note: above 80% of the free {FREE_GB:.0f} GB")


if __name__ == "__main__":
    main()
