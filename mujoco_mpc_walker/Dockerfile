# Trains the Phase-2 behavioural-cloning policy (openai_walker/train.py) on the MPC dataset.
#
# Build from the repository ROOT, because the trainer lives in openai_walker/:
#   docker build -f mujoco_mpc_walker/Dockerfile -t mujoco-walker-phase2 .
#
# dataset.csv is not versioned and is written by the C++ collector on the host, so mount the folder;
# scaler.pkl and teacher_model.pt are written back into it (an existing teacher_model.pt is resumed):
#   docker run --rm -v "${PWD}/mujoco_mpc_walker:/app/mujoco_mpc_walker" mujoco-walker-phase2
#
# STATUS: not built here - this machine has no Docker daemon.
FROM python:3.10-slim

WORKDIR /app

COPY mujoco_mpc_walker/requirements.txt mujoco_mpc_walker/
RUN pip install --no-cache-dir -r mujoco_mpc_walker/requirements.txt

COPY openai_walker/train.py openai_walker/

# --no-mlflow: the tracking database stays on the host and the image does not install mlflow.
CMD ["python", "openai_walker/train.py", "--no-mlflow"]
