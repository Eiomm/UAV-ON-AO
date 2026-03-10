cd "$(dirname "$0")/.."
root_dir=.
echo $PWD

CUDA_VISIBLE_DEVICES=0 python -u "$root_dir/src/rl/train_ppo.py" \
    --train_dataset /path/to/train_dataset.json \
    --val_dataset /path/to/val_dataset.json \
    --batch_size 2 \
    --total_timesteps 200000 \
    --checkpoint_dir "$root_dir/checkpoints/ppo" \
    --simulator_tool_port 30000 \
    --gpu_id 0
