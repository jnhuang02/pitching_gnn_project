#!/usr/bin/env bash
# Turn the API back on after the budget kill switch fired (or after testing it).
# `sam deploy` alone does NOT do this: the template is unchanged, so
# CloudFormation sees nothing to update.
#   STACK=pitchgnn-api RATE=1 BURST=2 ./serving/restore_api.sh
set -euo pipefail
STACK=${STACK:-pitchgnn-api}; RATE=${RATE:-1}; BURST=${BURST:-2}
res() { aws cloudformation describe-stack-resource --stack-name "$STACK" --logical-resource-id "$1" \
          --query StackResourceDetail.PhysicalResourceId --output text; }
API=$(res PitchApi); FN=$(res PredictFunction)
aws apigatewayv2 update-stage --api-id "$API" --stage-name '$default' \
  --default-route-settings "ThrottlingRateLimit=${RATE},ThrottlingBurstLimit=${BURST}" >/dev/null
aws lambda delete-function-concurrency --function-name "$FN"
echo "restored: ${RATE} req/s (burst ${BURST}), predictor concurrency unreserved"
