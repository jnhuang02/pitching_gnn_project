#!/usr/bin/env bash
# Run the ETL as an EMR step on an existing (classic) EMR cluster. The recorded
# EMR run used EMR Serverless instead: see scripts/emr_serverless_submit.sh.
#
#   BUCKET=my-bucket CLUSTER_ID=j-XXXX ./scripts/emr_submit.sh
set -euo pipefail
: "${BUCKET:?set BUCKET}" "${CLUSTER_ID:?set CLUSTER_ID}"
SEASONS=(2021 2022 2023 2024 2025 2026)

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
