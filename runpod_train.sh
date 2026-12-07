#!/usr/bin/env bash
# Start a Runpod GPU, train, download the checkpoint, and terminate the pod.
#
# The photo zip lives on the global volume. It is uploaded only when the
# checksum changed. The pod unzips it onto container disk and trains from
# there. The volume is a poor place to read thousands of JPEGs.
#
#   ./runpod_train.sh --resume --unfreeze layer4 --epochs 4
#   ./runpod_train.sh --gpu 4090 --keep -- --resume --unfreeze layer4
#   ./runpod_train.sh --stop
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

NAME="${RUNPOD_POD_NAME:-replastics-train}"
CLOUD="${RUNPOD_CLOUD:-COMMUNITY}"
GPU="${RUNPOD_GPU:-}"
VOLUME="${RUNPOD_VOLUME_ID:-}"
IMAGE="${RUNPOD_IMAGE:-runpod/pytorch:2.2.0-cu1281-torch280-ubuntu2404}"
CUDA="${RUNPOD_CUDA:-12.8}"
DISK="${RUNPOD_DISK:-20}"
DATA_ZIP="${RUNPOD_DATA_ZIP:-$HOME/Downloads/belt_stage1_224.zip}"
KEEP=0
STOP=0
POD_ID_FLAG=""
OUT_PATH=""
TRAIN_ARGS=()
PHASE=start
ENV_FILE="$ROOT/.runpod_env.sh"
SSH_CONFIG="$ROOT/.runpod_ssh_config"
ARGS_FILE="$ROOT/.runpod_train_args.json"
TRAIN_LOG="$ROOT/.runpod_train.log"

usage() {
    cat <<'EOF'
Usage: ./runpod_train.sh [helper flags] [train.py flags...]

Helper flags:
  --gpu GPU          Catalog id or a short name (4090, A5000). Default:
                     cheapest Community Cloud card in stock with 16 GB.
  --cloud TIER       COMMUNITY (default) or SECURE
  --name NAME        Pod name (default: replastics-train)
  --volume ID        Global volume id or name. Required only when the
                     account has more than one.
  --data-zip PATH    Photo zip (default: ~/Downloads/belt_stage1_224.zip)
  --image IMAGE      Docker image. Default is a Runpod PyTorch image.
  --cuda VERSION     Host CUDA floor, matched to that image (default: 12.8).
                     Pass --cuda any to skip the floor.
  --disk GB          Container disk (default: 20). Wiped when the pod stops.
  --keep             Leave the pod running after a finished run
  --stop             Terminate the pod and do not train
  --pod ID           With --stop, terminate this pod id
  --out PATH         Save the trained file at this models/*.pt path.
                     It has to be the same path as --model.
  -h, --help         Show this help

All other flags are forwarded to train.py.
The GPU bills until the checkpoint is downloaded, or until --stop.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --gpu)
            GPU="$2"
            shift 2
            ;;
        --cloud)
            CLOUD="$2"
            shift 2
            ;;
        --name)
            NAME="$2"
            shift 2
            ;;
        --volume)
            VOLUME="$2"
            shift 2
            ;;
        --data-zip)
            DATA_ZIP="$2"
            shift 2
            ;;
        --image)
            IMAGE="$2"
            shift 2
            ;;
        --cuda)
            CUDA="$2"
            shift 2
            ;;
        --disk)
            DISK="$2"
            shift 2
            ;;
        --keep)
            KEEP=1
            shift
            ;;
        --stop)
            STOP=1
            shift
            ;;
        --pod)
            POD_ID_FLAG="$2"
            shift 2
            ;;
        --out)
            OUT_PATH="$2"
            shift 2
            ;;
        --)
            shift
            TRAIN_ARGS+=("$@")
            break
            ;;
        *)
            TRAIN_ARGS+=("$1")
            shift
            ;;
    esac
done

ssh_run() {
    ssh -F "$SSH_CONFIG" runpod "$@"
}

cleanup() {
    if [[ "$PHASE" == "stop" ]]; then
        return
    fi
    if [[ -f "$ENV_FILE" ]]; then
        # shellcheck disable=SC1090
        source "$ENV_FILE"
    fi
    if [[ "$KEEP" -eq 1 && "$PHASE" == "done" ]]; then
        echo "Leaving pod ${POD_ID:-$NAME} running (--keep)."
        echo "Stop it with: ./runpod_train.sh --stop --name $NAME"
        return
    fi
    if [[ "$PHASE" == "done" && -n "${POD_ID:-}" ]]; then
        echo "Terminating pod $POD_ID. The zip stays on the global volume."
        python3 "$ROOT/runpod_pod.py" stop --id "$POD_ID"
        return
    fi
    if [[ "$PHASE" != "start" || -f "$ENV_FILE" ]]; then
        echo "The pod is still running and billing."
        echo "Stop it with: ./runpod_train.sh --stop --name $NAME"
    fi
}

trap cleanup EXIT

if [[ "$STOP" -eq 1 ]]; then
    PHASE=stop
    if [[ -n "$POD_ID_FLAG" ]]; then
        python3 "$ROOT/runpod_pod.py" stop --id "$POD_ID_FLAG"
    else
        python3 "$ROOT/runpod_pod.py" stop --name "$NAME"
    fi
    exit 0
fi

if [[ ! -f "$DATA_ZIP" ]]; then
    echo "Cannot train. This computer has no photo zip at $DATA_ZIP" >&2
    exit 1
fi

CLOUD="$(printf '%s' "$CLOUD" | tr '[:lower:]' '[:upper:]')"
if [[ "$CLOUD" != "COMMUNITY" && "$CLOUD" != "SECURE" ]]; then
    echo "--cloud must be COMMUNITY or SECURE" >&2
    exit 1
fi

FILTERED=()
SKIP_VALUE=0
if [[ ${#TRAIN_ARGS[@]} -gt 0 ]]; then
    for arg in "${TRAIN_ARGS[@]}"; do
        if [[ "$SKIP_VALUE" -eq 1 ]]; then
            SKIP_VALUE=0
            continue
        fi
        if [[ "$arg" == "--data-dir" ]]; then
            SKIP_VALUE=1
            continue
        fi
        FILTERED+=("$arg")
    done
fi
TRAIN_ARGS=()
if [[ ${#FILTERED[@]} -gt 0 ]]; then
    TRAIN_ARGS=("${FILTERED[@]}")
fi
TRAIN_ARGS+=(--data-dir /content/data_real)

RESUME=0
EVAL=0
MODEL_PATH="models/resnext50_metal_plastic.pt"
LOCAL_ANCHOR=""
REMOTE_ANCHOR=""
for i in "${!TRAIN_ARGS[@]}"; do
    case "${TRAIN_ARGS[$i]}" in
        --resume)
            RESUME=1
            ;;
        --eval)
            EVAL=1
            RESUME=1
            ;;
        --model)
            MODEL_PATH="${TRAIN_ARGS[$((i + 1))]}"
            ;;
        --anchor)
            LOCAL_ANCHOR="${TRAIN_ARGS[$((i + 1))]}"
            ;;
    esac
done

if [[ "$RESUME" -eq 1 && ! -f "$MODEL_PATH" ]]; then
    echo "Cannot resume. This computer has no file at $MODEL_PATH" >&2
    exit 1
fi
if [[ -n "$LOCAL_ANCHOR" && ! -f "$LOCAL_ANCHOR" ]]; then
    echo "Anchor checkpoint not found: $LOCAL_ANCHOR" >&2
    exit 1
fi

REMOTE_MODEL="models/$(basename "$MODEL_PATH")"
if [[ -n "$LOCAL_ANCHOR" ]]; then
    REMOTE_ANCHOR="models/$(basename "$LOCAL_ANCHOR")"
    if [[ "$REMOTE_ANCHOR" == "$REMOTE_MODEL" && "$LOCAL_ANCHOR" != "$MODEL_PATH" ]]; then
        echo "The anchor and the model have the same filename." >&2
        exit 1
    fi
fi

for i in "${!TRAIN_ARGS[@]}"; do
    if [[ "${TRAIN_ARGS[$i]}" == "--model" ]]; then
        TRAIN_ARGS[$((i + 1))]="$REMOTE_MODEL"
    fi
    if [[ "${TRAIN_ARGS[$i]}" == "--anchor" ]]; then
        TRAIN_ARGS[$((i + 1))]="$REMOTE_ANCHOR"
    fi
done

STAMP="$(date +%Y%m%d-%H%M%S)"
if [[ -n "$OUT_PATH" ]]; then
    if [[ "$OUT_PATH" == *..* || "$OUT_PATH" == */*/* || "$OUT_PATH" != models/*.pt ]]; then
        echo "--out has to look like models/name.pt" >&2
        exit 1
    fi
    RESULT_PATH="$OUT_PATH"
else
    RESULT_NAME="$(basename "${MODEL_PATH%.pt}")_${STAMP}.pt"
    RESULT_PATH="models/${RESULT_NAME}"
fi
if [[ -n "$OUT_PATH" && "$OUT_PATH" != "$MODEL_PATH" ]]; then
    echo "Refusing to train $MODEL_PATH and also save $OUT_PATH." >&2
    echo "That writes two checkpoints. Pass the copy as both --model and --out." >&2
    exit 1
fi
if [[ "$EVAL" -eq 0 && -z "$OUT_PATH" && -e "$RESULT_PATH" ]]; then
    echo "Refusing to overwrite $RESULT_PATH" >&2
    exit 1
fi

if [[ "$RESUME" -eq 1 ]]; then
    echo "Starting weights on this computer: $MODEL_PATH"
    if [[ "$EVAL" -eq 1 ]]; then
        echo "Eval only. That file stays."
    elif [[ -n "$OUT_PATH" ]]; then
        echo "Trained weights will replace that copy: $RESULT_PATH"
    else
        echo "Trained weights will be saved as one new file: $RESULT_PATH"
        echo "Left the starting file in place: $MODEL_PATH"
    fi
fi
echo "Photos from this computer: $DATA_ZIP"

CODE_FILES=(
    train.py
    trashnet.py
    split_data.py
    prepare_drive_data.py
    preprocess.py
    checkpoints.py
    requirements-colab.txt
    stage1_locked_test_stems.txt
)
if [[ -f stage1_locked_val_stems.txt ]]; then
    CODE_FILES+=(stage1_locked_val_stems.txt)
fi
for name in "${CODE_FILES[@]}"; do
    if [[ ! -f "$ROOT/$name" ]]; then
        echo "Missing $name" >&2
        exit 1
    fi
done

for tool in ssh scp rsync shasum python3; do
    if ! command -v "$tool" >/dev/null; then
        echo "This computer needs $tool." >&2
        exit 1
    fi
done

python3 - "$ARGS_FILE" "${TRAIN_ARGS[@]}" <<'PY'
import json
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps(sys.argv[2:]), encoding="utf-8")
PY

rm -f "$ENV_FILE" "$SSH_CONFIG"
set +e
python3 "$ROOT/runpod_pod.py" ensure \
    --name "$NAME" \
    --cloud "$CLOUD" \
    --gpu "$GPU" \
    --volume "$VOLUME" \
    --image "$IMAGE" \
    --disk "$DISK" \
    --cuda "$CUDA"
status=$?
set -e
if [[ -f "$ENV_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    PHASE=pod
fi
if [[ "$status" -ne 0 ]]; then
    exit "$status"
fi

echo "Waiting for SSH on ${SSH_USER}@${SSH_HOST}:${SSH_PORT}"
ready=0
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36; do
    if ssh_run true; then
        ready=1
        break
    fi
    sleep 5
done
if [[ "$ready" -ne 1 ]]; then
    echo "SSH did not accept a connection. Pod $POD_ID is still running." >&2
    exit 1
fi
if ! ssh_run "test -d $(printf '%q' "$VOLUME_PATH")"; then
    echo "Global volume is not mounted at $VOLUME_PATH" >&2
    exit 1
fi

ZIP_NAME="$(basename "$DATA_ZIP")"
ZIP_REMOTE="${VOLUME_PATH}/${ZIP_NAME}"
LOCAL_SHA="$(shasum -a 256 "$DATA_ZIP" | awk '{print $1}')"
REMOTE_SHA="$(ssh_run "cat $(printf '%q' "$ZIP_REMOTE.sha256") 2>/dev/null" || true)"
REMOTE_SHA="${REMOTE_SHA//$'\r'/}"
REMOTE_SHA="${REMOTE_SHA%%$'\n'*}"

if [[ "$REMOTE_SHA" == "$LOCAL_SHA" ]]; then
    echo "Zip already on the volume ($LOCAL_SHA). Skipping the upload."
else
    if ! ssh_run "command -v rsync >/dev/null"; then
        echo "Installing rsync on the pod"
        ssh_run "DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y rsync"
    fi
    echo "Uploading $DATA_ZIP to $ZIP_REMOTE"
    rsync -a --partial --progress \
        -e "ssh -F $(printf '%q' "$SSH_CONFIG")" \
        "$DATA_ZIP" "runpod:${ZIP_REMOTE}"
    printf '%s\n' "$LOCAL_SHA" | ssh_run "cat > $(printf '%q' "$ZIP_REMOTE.sha256")"
fi

echo "Uploading training scripts"
tar -cf - -C "$ROOT" "${CODE_FILES[@]}" .runpod_train_args.json \
    | ssh_run "mkdir -p /train/models /content && tar -xf - -C /train"

if [[ "$RESUME" -eq 1 ]]; then
    echo "Uploading $MODEL_PATH"
    scp -F "$SSH_CONFIG" "$MODEL_PATH" "runpod:/train/${REMOTE_MODEL}"
fi
if [[ -n "$LOCAL_ANCHOR" ]]; then
    echo "Uploading anchor $LOCAL_ANCHOR"
    scp -F "$SSH_CONFIG" "$LOCAL_ANCHOR" "runpod:/train/${REMOTE_ANCHOR}"
fi

VOLUME_CKPT=""
if [[ "$EVAL" -eq 0 ]]; then
    VOLUME_CKPT="${VOLUME_PATH}/checkpoints/$(basename "$RESULT_PATH")"
fi

echo "Running train.py"
PHASE=training
set +e
ssh_run bash -s -- "$ZIP_REMOTE" /content/data_real "$REMOTE_MODEL" "$VOLUME_CKPT" <<'EOS' | tee "$TRAIN_LOG"
set -euo pipefail
zip_path="$1"
dest="$2"
model_rel="$3"
volume_ckpt="$4"
cd /train
python3 -m pip install --disable-pip-version-check -r requirements-colab.txt
python3 prepare_drive_data.py --zip "$zip_path" --dest "$dest"
export MPLBACKEND=Agg
python3 -c 'import json,runpy,sys; from pathlib import Path; args=json.loads(Path("/train/.runpod_train_args.json").read_text()); sys.argv=["train.py",*args]; runpy.run_path("/train/train.py", run_name="__main__")'
if [[ -n "$volume_ckpt" ]]; then
    if mkdir -p "$(dirname "$volume_ckpt")" && cp -f "/train/$model_rel" "$volume_ckpt"; then
        echo "Volume copy: $volume_ckpt"
    else
        echo "Volume copy failed. The checkpoint is still on the pod disk."
    fi
fi
echo RUNPOD_STEP_OK
EOS
train_status=$?
set -e
if [[ "$train_status" -ne 0 ]] || ! grep -q 'RUNPOD_STEP_OK' "$TRAIN_LOG"; then
    echo "Training did not finish. Pod $POD_ID is still running." >&2
    exit 1
fi

mkdir -p models
if [[ "$EVAL" -eq 0 ]]; then
    echo "Downloading checkpoint to $RESULT_PATH"
    scp -F "$SSH_CONFIG" "runpod:/train/${REMOTE_MODEL}" "$RESULT_PATH"
    echo "Trained checkpoint saved to $RESULT_PATH"
    if [[ -z "$OUT_PATH" ]]; then
        echo "Left the starting file in place: $MODEL_PATH"
    fi
fi

download_if() {
    local remote="$1"
    local local_path="$2"
    if ssh_run "test -f $(printf '%q' "$remote")"; then
        scp -F "$SSH_CONFIG" "runpod:${remote}" "$local_path"
        echo "Downloaded $remote -> $local_path"
    fi
}

download_if /train/confusion_matrix.png confusion_matrix.png
download_if /train/misclassified_validation.png misclassified_validation.png
download_if /train/misclassified_validation.txt misclassified_validation.txt

PHASE=done
echo "Training finished"
