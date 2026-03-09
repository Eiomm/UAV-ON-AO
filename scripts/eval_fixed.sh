cd "$(dirname "$0")/.."
root_dir=.
echo $PWD

AIRSIM_STARTUP_WAIT_SEC=${AIRSIM_STARTUP_WAIT_SEC:-15}
AIRSIM_CONFIRM_RETRY=${AIRSIM_CONFIRM_RETRY:-60}
AIRSIM_CONFIRM_SLEEP_SEC=${AIRSIM_CONFIRM_SLEEP_SEC:-1.5}
AIRSIM_PORT_READY_TIMEOUT_SEC=${AIRSIM_PORT_READY_TIMEOUT_SEC:-120}
AIRSIM_PORT_READY_INTERVAL_SEC=${AIRSIM_PORT_READY_INTERVAL_SEC:-1}
AIRSIM_SERVER_PORT_READY_TIMEOUT_SEC=${AIRSIM_SERVER_PORT_READY_TIMEOUT_SEC:-90}
AIRSIM_SERVER_PORT_READY_INTERVAL_SEC=${AIRSIM_SERVER_PORT_READY_INTERVAL_SEC:-1}

export AIRSIM_STARTUP_WAIT_SEC
export AIRSIM_CONFIRM_RETRY
export AIRSIM_CONFIRM_SLEEP_SEC
export AIRSIM_PORT_READY_TIMEOUT_SEC
export AIRSIM_PORT_READY_INTERVAL_SEC
export AIRSIM_SERVER_PORT_READY_TIMEOUT_SEC
export AIRSIM_SERVER_PORT_READY_INTERVAL_SEC

export SILICONFLOW_VL_API_KEY="sk-bjlnvdonkrqbntdxundoaxdjfyqmynjxwzmmvhwztwngguln"  # 视觉模型API密钥
export SILICONFLOW_TEXT_API_KEY="sk-guuejboscbyteqiehtivheyrylijxzwdfdocorcofruomgzt"  # 文本模型API密钥
export SILICONFLOW_BASE_URL="https://api.siliconflow.cn/v1"
export SILICONFLOW_VL_MODEL="Qwen/Qwen3-VL-32B-Instruct"  # 或 "zai-org/GLM-4.6V"
export SILICONFLOW_TEXT_MODEL="deepseek-ai/DeepSeek-V3.2"  # 或 "Qwen/Qwen2.5-72B-Instruct"

# Backward-compatible aliases for modules expecting OpenAI-style env names.
export OPENAI_API_KEY="${OPENAI_API_KEY:-$SILICONFLOW_TEXT_API_KEY}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-$SILICONFLOW_BASE_URL}"
export OPENAI_TEXT_MODEL="${OPENAI_TEXT_MODEL:-$SILICONFLOW_TEXT_MODEL}"

DATASET_PATH=${DATASET_PATH:-"/hpc2hdd/home/jwang544/jhspoolers/UAVON/DATASET/valset/CabinLake.json"}
BATCH_SIZE=${BATCH_SIZE:-2 }




CUDA_VISIBLE_DEVICES=0 python -u "$root_dir/src/eval_2.py" \
    --maxActions 150 \
    --eval_save_path "$root_dir/logs/scene" \
    --dataset_path "$DATASET_PATH" \
    --is_fixed true \
    --gpu_id 0 \
    --batchSize "$BATCH_SIZE" \
    --simulator_tool_port 30000
