#!/usr/bin/env bash

set -euo pipefail

BASE_DIR="${HOME}/bot-server"
PERSISTENT_STORAGE_ROOT="${PERSISTENT_STORAGE_ROOT:-/persistent-storage}"
OLLAMA_MODELS="${OLLAMA_MODELS:-$PERSISTENT_STORAGE_ROOT/ollama-models}"
OLLAMA_LOG_PATH="${OLLAMA_LOG_PATH:-/tmp/ollama.log}"
OLLAMA_PID_PATH="${OLLAMA_PID_PATH:-/tmp/ollama.pid}"
OLLAMA_MODELS_ENV_PATH="${OLLAMA_MODELS_ENV_PATH:-/tmp/ollama-models.env}"
PRIMARY_MODEL="qwen3.5:2b"
VISION_MODEL="hf.co/ggml-org/SmolVLM2-2.2B-Instruct-GGUF:Q4_K_M"

if [ -d "$PERSISTENT_STORAGE_ROOT" ] && [ -w "$PERSISTENT_STORAGE_ROOT" ]; then
    PERSISTENT_AVAILABLE=true
else
    PERSISTENT_AVAILABLE=false
    FALLBACK_MODELS="$BASE_DIR/ollama-models"
    mkdir -p "$FALLBACK_MODELS"
    chmod 700 "$FALLBACK_MODELS"
    OLLAMA_MODELS="$FALLBACK_MODELS"
    echo "WARNING: Persistent storage '$PERSISTENT_STORAGE_ROOT' is unavailable; Ollama is using runner-local storage '$OLLAMA_MODELS'."
fi

mkdir -p "$OLLAMA_MODELS"
chmod 700 "$OLLAMA_MODELS"
export OLLAMA_MODELS
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-2}"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:--1}"

if ! command -v ollama >/dev/null 2>&1; then
    echo "ERROR: Ollama is not installed."
    exit 1
fi

if command -v systemctl >/dev/null 2>&1 \
    && systemctl is-active --quiet ollama.service >/dev/null 2>&1; then
    echo "Stopping installer-managed Ollama service to apply OLLAMA_MODELS=$OLLAMA_MODELS"
    if [ "$(id -u)" -eq 0 ]; then
        systemctl stop ollama.service
    elif command -v sudo >/dev/null 2>&1; then
        sudo -n systemctl stop ollama.service
    else
        echo "ERROR: Cannot stop the installer-managed Ollama service."
        exit 1
    fi
fi

if curl -fsS --max-time 2 "http://${OLLAMA_HOST}/api/version" >/dev/null 2>&1; then
    echo "ERROR: Ollama is already running outside the managed service; refusing to use an unknown model directory."
    exit 1
fi

nohup ollama serve > "$OLLAMA_LOG_PATH" 2>&1 &
echo "$!" > "$OLLAMA_PID_PATH"

OLLAMA_READY=false
for _ in $(seq 1 30); do
    if curl -fsS --max-time 2 "http://${OLLAMA_HOST}/api/version" >/dev/null 2>&1; then
        OLLAMA_READY=true
        break
    fi
    sleep 1
done

if [ "$OLLAMA_READY" != "true" ]; then
    echo "ERROR: Ollama did not become ready within 30 seconds."
    tail -n 40 "$OLLAMA_LOG_PATH" 2>/dev/null || true
    exit 1
fi

model_names="$(ollama list 2>/dev/null || true)"
for model in "$PRIMARY_MODEL" "$VISION_MODEL"; do
    if printf '%s\n' "$model_names" | awk 'NR > 1 {print $1}' | grep -Fxq "$model"; then
        echo "Ollama model already available: $model"
        continue
    fi
    echo "Pulling missing Ollama model: $model"
    if ! ollama pull "$model"; then
        echo "ERROR: Could not pull Ollama model '$model'. Check Ollama logs and model availability."
        exit 1
    fi
done

for model in "$PRIMARY_MODEL" "$VISION_MODEL"; do
    if ! ollama show "$model" >/dev/null 2>&1; then
        echo "ERROR: Ollama model verification failed for '$model'."
        exit 1
    fi
    model_paths="$(ollama show --modelfile "$model" | awk '$1 == "FROM" {print $2}')"
    if [ -z "$model_paths" ]; then
        echo "ERROR: Could not determine the storage path for Ollama model '$model'."
        exit 1
    fi
    while IFS= read -r model_path; do
        case "$model_path" in
            "$OLLAMA_MODELS"/blobs/*) ;;
            *)
                echo "ERROR: Ollama model '$model' is stored outside OLLAMA_MODELS: $model_path"
                exit 1
                ;;
        esac
    done <<< "$model_paths"
done

printf 'OLLAMA_MODELS=%s\n' "$OLLAMA_MODELS" > "$OLLAMA_MODELS_ENV_PATH"
printf 'PERSISTENT_STORAGE_AVAILABLE=%s\n' "$PERSISTENT_AVAILABLE" >> "$OLLAMA_MODELS_ENV_PATH"
echo "Ollama ready with primary=$PRIMARY_MODEL vision=$VISION_MODEL storage=$OLLAMA_MODELS"
