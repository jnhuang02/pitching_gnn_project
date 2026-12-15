# Lambda container image: numpy + onnxruntime + the exported model. No torch.
# Build from the repo root:  docker build -f serving/Dockerfile -t pitchgnn-api .
FROM public.ecr.aws/lambda/python:3.12
COPY serving/requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt
COPY src/pitchgnn/__init__.py src/pitchgnn/config.py src/pitchgnn/features.py ${LAMBDA_TASK_ROOT}/pitchgnn/
COPY serving/lambda_handler.py ${LAMBDA_TASK_ROOT}/
COPY serving/model/ ${LAMBDA_TASK_ROOT}/model/
CMD ["lambda_handler.handler"]
