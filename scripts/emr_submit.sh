#!/usr/bin/env bash
# Run the ETL as an EMR step on an existing cluster. Not run as part of this
# repo's results (the published numbers come from a local Spark run of the
# same script); provided so the job can be moved to EMR unchanged.
#
#   BUCKET=my-bucket CLUSTER_ID=j-XXXX ./scripts/emr_submit.sh
set -euo pipefail
: "${BUCKET:?set BUCKET}" "${CLUSTER_ID:?set CLUSTER_ID}"
SEASONS=(2021 2022 2023)

aws s3 cp src/pitchgnn/etl_spark.py "s3://${BUCKET}/code/etl_spark.py"
aws s3 cp src/pitchgnn/config.py   "s3://${BUCKET}/code/config.py"
for y in "${SEASONS[@]}"; do
  aws s3 cp "data/raw/statcast_${y}.csv" "s3://${BUCKET}/raw/statcast_${y}.csv"
done

INPUTS=""
for y in "${SEASONS[@]}"; do INPUTS+="\"s3://${BUCKET}/raw/statcast_${y}.csv\","; done
INPUTS=${INPUTS%,}

aws emr add-steps --cluster-id "$CLUSTER_ID" --steps "[{
  \"Type\": \"Spark\", \"Name\": \"pitchgnn-etl\", \"ActionOnFailure\": \"CONTINUE\",
  \"Args\": [\"--deploy-mode\", \"cluster\", \"--py-files\", \"s3://${BUCKET}/code/config.py\",
             \"s3://${BUCKET}/code/etl_spark.py\", \"--input\", ${INPUTS},
             \"--output\", \"s3://${BUCKET}/processed/pitches\"]
}]"
