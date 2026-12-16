#!/usr/bin/env bash
# Run both Spark ETLs on Amazon EMR Serverless (the run recorded in
# artifacts/emr_serverless_runs.json used exactly these settings).
#
# One-time setup (see README): a private S3 bucket, an EMR Serverless Spark
# application (emr-7.9.0, capped at 16 vCPU / 64 GB, auto-stop after 5 min idle),
# and a job role that can only read/write that bucket.
#
#   BUCKET=my-bucket APP_ID=00xxxxxxxx ROLE_ARN=arn:aws:iam::123456789012:role/my-job-role \
#     ./scripts/emr_serverless_submit.sh
#
# Cost for the 2021-2026 run: ~1.3 vCPU-hours + ~5 GB-hours memory, about $0.10.
set -euo pipefail
: "${BUCKET:?set BUCKET}" "${APP_ID:?set APP_ID}" "${ROLE_ARN:?set ROLE_ARN}"
SEASONS=(2021 2022 2023 2024 2025 2026)

aws s3 cp src/pitchgnn/etl_spark.py      "s3://${BUCKET}/code/etl_spark.py"
aws s3 cp src/pitchgnn/classify/etl.py   "s3://${BUCKET}/code/classify_etl.py"
aws s3 cp src/pitchgnn/config.py         "s3://${BUCKET}/code/config.py"
for y in "${SEASONS[@]}"; do
  aws s3 cp "data/raw/statcast_${y}.csv" "s3://${BUCKET}/raw/statcast_${y}.csv"
done

INPUTS=""
for y in "${SEASONS[@]}"; do INPUTS+="\"s3://${BUCKET}/raw/statcast_${y}.csv\","; done
INPUTS=${INPUTS%,}
# EMR Serverless defaults to 3 executors; all three settings must agree with maxExecutors.
CONF="--py-files s3://${BUCKET}/code/config.py \
--conf spark.driver.cores=4 --conf spark.driver.memory=14g \
--conf spark.executor.cores=4 --conf spark.executor.memory=14g \
--conf spark.executor.instances=2 --conf spark.dynamicAllocation.initialExecutors=2 \
--conf spark.dynamicAllocation.maxExecutors=2"

for job in pitches:etl_spark classify:classify_etl; do
  name=${job%%:*}; script=${job##*:}
  run=$(aws emr-serverless start-job-run --application-id "$APP_ID" --execution-role-arn "$ROLE_ARN" \
    --name "pitchgnn-${name}" \
    --job-driver "{\"sparkSubmit\":{\"entryPoint\":\"s3://${BUCKET}/code/${script}.py\",
      \"entryPointArguments\":[\"--input\",${INPUTS},\"--output\",\"s3://${BUCKET}/processed/${name}\"],
      \"sparkSubmitParameters\":\"${CONF}\"}}" \
    --configuration-overrides "{\"monitoringConfiguration\":{\"s3MonitoringConfiguration\":{\"logUri\":\"s3://${BUCKET}/logs/\"}}}" \
    --query jobRunId --output text)
  echo "submitted ${name}: ${run}"
  while :; do
    state=$(aws emr-serverless get-job-run --application-id "$APP_ID" --job-run-id "$run" --query jobRun.state --output text)
    case "$state" in SUCCESS) echo "${name}: SUCCESS"; break ;; FAILED|CANCELLED) echo "${name}: ${state}"; exit 1 ;; esac
    sleep 30
  done
done
echo "outputs: s3://${BUCKET}/processed/{pitches,classify}"
