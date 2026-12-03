#!/usr/bin/env bash

set -euo pipefail

BASE_DIR="${HOME}/bot-server"
PERSISTENT_STORAGE_ROOT="${PERSISTENT_STORAGE_ROOT:-/persistent-storage}"
OLLAMA_MODELS="${OLLAMA_MODELS:-$PERSISTENT_STORAGE_ROOT/ollama-models}"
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

if ! curl -fsS --max-time 2 "http://${OLLAMA_HOST}/api/version" >/dev/null 2>&1; then
    nohup ollama serve > /tmp/ollama.log 2>&1 &
    echo "$!" > /tmp/ollama.pid
fi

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
    tail -n 40 /tmp/ollama.log 2>/dev/null || true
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

if ! ollama show "$PRIMARY_MODEL" >/dev/null 2>&1; then
    echo "ERROR: Ollama model verification failed for '$PRIMARY_MODEL'."
    exit 1
fi
if ! ollama show "$VISION_MODEL" >/dev/null 2>&1; then
    echo "ERROR: Ollama model verification failed for '$VISION_MODEL'."
    exit 1
fi

printf 'OLLAMA_MODELS=%s\n' "$OLLAMA_MODELS" > /tmp/ollama-models.env
printf 'PERSISTENT_STORAGE_AVAILABLE=%s\n' "$PERSISTENT_AVAILABLE" >> /tmp/ollama-models.env
echo "Ollama ready with primary=$PRIMARY_MODEL vision=$VISION_MODEL"
