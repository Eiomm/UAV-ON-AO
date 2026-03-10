# 该脚本用于离线评估训练好的 PPO 模型。
# 流程是：
# 1. 加载模型与环境；
# 2. 从数据集中逐批取任务；
# 3. 编码观测并调用策略预测动作；
# 4. 直到 episode 结束后保存轨迹结果。

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

import sys
sys.path.append(str(Path(str(os.getcwd())).resolve()))

from src.closeloop_util import save_to_dataset_eval
from src.env_uav import AirVLNENV
from src.rl.encoder import UAVOnObsEncoder
from utils.logger import logger


def parse_args():
    # 定义评估所需参数，包括模型路径、数据集路径和设备配置。
    parser = argparse.ArgumentParser(description="Evaluate PPO on UAV-ON-AO")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--eval_save_path", type=str, default="./ppo_eval_logs")
    parser.add_argument("--simulator_tool_port", type=int, default=30000)
    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--clip_model_name", type=str, default="openai/clip-vit-base-patch16")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    # 固定各随机源，减小评估结果波动。
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_episode(env: AirVLNENV, slot_index: int, save_root: str):
    # 取出某个 batch 槽位对应的模拟状态与任务信息。
    sim_state = env.sim_states[slot_index]
    task = env.batch[slot_index]
    # 轨迹最后一个状态中包含终点到目标的距离。
    final_distance = sim_state.trajectory[-1]["distance_to_target"]
    # 把离散动作 id 转成人类可读的动作名。
    action_history = [env.RL_ACTIONS[action_id] for action_id in env.rl_action_history[slot_index]]
    # 最后一个动作常用于判断是否是主动 stop。
    final_action = action_history[-1] if action_history else None
    # 成功定义：最后动作为 stop、距离足够近、且没有碰撞。
    success = final_action == "stop" and final_distance <= sim_state.SUCCESS_DISTANCE and not sim_state.is_collisioned
    # 根据结果给输出目录增加前缀，便于后续区分成功/oracle 成功案例。
    prefix = "success_" if success else "oracle_" if sim_state.oracle_success else ""
    # 结果保存目录按原轨迹名和 task_id 组织。
    task_root = os.path.join(save_root, prefix + str(task["trajectory_dir"]).split("/")[-1], f"task_{task['task_id']}")

    # 把动作名映射为步长，便于重建离散轨迹控制信息。
    step_sizes = [env._action_to_step_size(action) for action in action_history]
    # 这里统一标记 prompt 来源为 PPO 策略。
    prompts = ["ppo_policy"] * len(action_history)
    # 默认每一步都无碰撞，只在最后一步补写环境记录的碰撞标记。
    collisions = [False] * len(sim_state.trajectory)
    if len(collisions) > 0:
        collisions[-1] = bool(sim_state.is_collisioned)

    # 按项目已有评估格式把 episode 写回磁盘。
    save_to_dataset_eval(
        episodes=sim_state.trajectory,
        path=task_root,
        ori_traj_dir=task["trajectory_dir"],
        task_id=task["task_id"],
        collision=collisions,
        prompts=prompts,
        action_list=[None] + action_history,
        steps_size=[0] + step_sizes,
    )


def main():
    # 读取配置并固定随机种子。
    args = parse_args()
    set_seed(args.seed)
    # 通过环境变量选择可见 GPU。
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    # 确保评估输出目录存在。
    os.makedirs(args.eval_save_path, exist_ok=True)

    logger.info('[eval_ppo] start eval model_path=%s dataset=%s batch_size=%d device=%s', args.model_path, args.dataset_path, args.batch_size, args.device)

    # 编码器负责把原始观测转为模型训练时一致的输入格式。
    logger.info('[eval_ppo] building observation encoder...')
    encoder = UAVOnObsEncoder(
        model_name=args.clip_model_name,
        device=None if args.device == "auto" else args.device,
    )
    logger.info('[eval_ppo] observation encoder ready')

    # 构建底层环境；评估时直接使用 AirVLNENV，而不是 VecEnv 包装。
    logger.info('[eval_ppo] creating AirVLNENV...')
    env = AirVLNENV(batch_size=args.batch_size, dataset_path=args.dataset_path, save_path=args.eval_save_path)
    logger.info('[eval_ppo] AirVLNENV ready')

    # 从磁盘加载训练好的 PPO 策略。
    logger.info('[eval_ppo] loading PPO model...')
    model = PPO.load(args.model_path, device=args.device)
    logger.info('[eval_ppo] PPO model loaded')

    batch_index = 0
    # 持续从数据集中拉取小批量任务，直到数据耗尽。
    while True:
        logger.info('[eval_ppo] requesting minibatch #%d...', batch_index)
        env_batch = env.next_minibatch(skip_scenes=[])
        if env_batch is None:
            logger.info('[eval_ppo] no more minibatches, evaluation finished')
            break

        logger.info('[eval_ppo] minibatch #%d ready with %d task(s), first_task_id=%s', batch_index, len(env_batch), env_batch[0].get('task_id') if len(env_batch) > 0 else 'NA')

        # 用当前批次任务重置环境，拿到初始原始观测。
        logger.info('[eval_ppo] resetting minibatch #%d...', batch_index)
        raw_obs = env.reset_batch(env_batch)
        logger.info('[eval_ppo] reset finished for minibatch #%d', batch_index)
        # `done_mask` 记录每个槽位是否已经完成。
        done_mask = np.zeros(args.batch_size, dtype=bool)
        # `saved_mask` 防止同一个 episode 被重复保存。
        saved_mask = np.zeros(args.batch_size, dtype=bool)

        step_index = 0
        # 只要还有未完成槽位，就继续 rollout。
        while not np.all(done_mask):
            logger.info('[eval_ppo] minibatch #%d step #%d encoding observations...', batch_index, step_index)
            # 把原始观测编码成训练时同构的多输入字典。
            encoded_obs = encoder.encode_observations(raw_obs)
            logger.info('[eval_ppo] minibatch #%d step #%d encoding done', batch_index, step_index)
            # 调用 PPO 策略预测动作。
            logger.info('[eval_ppo] minibatch #%d step #%d running policy...', batch_index, step_index)
            actions, _ = model.predict(encoded_obs, deterministic=args.deterministic)
            logger.info('[eval_ppo] minibatch #%d step #%d policy done actions=%s', batch_index, step_index, np.asarray(actions).tolist())
            # 强制转成 int64，和环境动作接口保持一致。
            actions = np.asarray(actions, dtype=np.int64)
            # 对已结束槽位填充占位动作，避免继续推进已完成 episode。
            actions[done_mask] = 0
            # 执行动作，获取下一时刻观测和结束标记。
            logger.info('[eval_ppo] minibatch #%d step #%d stepping env...', batch_index, step_index)
            raw_obs, _, dones, infos = env.step_batch(actions.tolist())
            logger.info('[eval_ppo] minibatch #%d step #%d step done dones=%s', batch_index, step_index, np.asarray(dones).tolist())
            # 累积 done 状态，确保一旦结束就保持为 True。
            done_mask = np.logical_or(done_mask, dones)

            # 新结束的槽位立即落盘保存其 episode。
            for index, done in enumerate(done_mask):
                if done and not saved_mask[index]:
                    logger.info('[eval_ppo] saving finished episode batch=%d slot=%d task_id=%s', batch_index, index, env.batch[index].get('task_id'))
                    save_episode(env, index, args.eval_save_path)
                    saved_mask[index] = True

            step_index += 1

        logger.info('[eval_ppo] minibatch #%d completed in %d step(s)', batch_index, step_index)
        batch_index += 1

    # 释放底层向量化模拟资源。
    logger.info('[eval_ppo] closing environment')
    env.delete_VectorEnvUtil()
    logger.info('[eval_ppo] evaluation done')


if __name__ == "__main__":
    main()
