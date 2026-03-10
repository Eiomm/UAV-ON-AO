cd "$(dirname "$0")/.."
root_dir=.
echo $PWD

CUDA_VISIBLE_DEVICES=0 python -u "$root_dir/src/rl/eval_ppo.py" \
    --model_path "$root_dir/checkpoints/ppo/ppo_uavon_final.zip" \
    --dataset_path /path/to/eval_dataset.json \
    --batch_size 2 \
    --eval_save_path "$root_dir/ppo_eval_logs" \
    --simulator_tool_port 30000 \
    --gpu_id 0 \
    --deterministic
