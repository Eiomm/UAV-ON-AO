# 该脚本用于训练 PPO 导航策略，并提供较强的调试可观测性。
# 主要能力：
# 1. 创建训练/验证环境；
# 2. 配置 PPO 与多模态特征提取器；
# 3. 输出中文训练摘要；
# 4. 把每一步 rollout 明细保存为 CSV / TXT，方便排查策略行为。

import argparse
import csv
import logging
import os
import random
import sys
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback

sys.path.append(str(Path(str(os.getcwd())).resolve()))


class RolloutDebugCallback(BaseCallback):
    """在 rollout 期间输出中文摘要，并将明细保存到 CSV/TXT。"""

    def __init__(
        self,
        role: str = 'train_env',
        debug_interval: int = 20,
        enabled: bool = False,
        logger_obj=None,
        debug_log_dir: str = '',
        save_csv: bool = False,
        save_txt: bool = False,
    ):
        super().__init__()
        self.role = role
        self.debug_interval = max(1, int(debug_interval))
        self.enabled = bool(enabled)
        self.py_logger = logger_obj or logging.getLogger(__name__)
        self.debug_log_dir = debug_log_dir
        self.save_csv = bool(save_csv)
        self.save_txt = bool(save_txt)

        self.next_log_step = self.debug_interval
        self.reward_window = deque(maxlen=self.debug_interval * 4)
        self.distance_window = deque(maxlen=self.debug_interval * 4)
        self.action_counter = Counter()
        self.done_reason_counter = Counter()
        self.invalid_action_count = 0
        self.stop_action_count = 0
        self.done_count = 0
        self.stationary_count = 0
        self.info_count = 0

        self.csv_file = None
        self.csv_writer = None
        self.txt_file = None
        self.csv_path = ''
        self.txt_path = ''

    def _on_training_start(self) -> None:
        if not self.enabled:
            return

        if self.save_csv or self.save_txt:
            os.makedirs(self.debug_log_dir, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            if self.save_csv:
                self.csv_path = os.path.join(self.debug_log_dir, f'{self.role}_steps_{timestamp}.csv')
                self.csv_file = open(self.csv_path, 'w', encoding='utf-8', newline='')
                self.csv_writer = csv.writer(self.csv_file)
                self.csv_writer.writerow([
                    'wall_time', 'num_timesteps', 'role', 'slot', 'reward', 'done', 'action_name',
                    'prev_distance', 'distance_to_target', 'distance_delta', 'invalid_action',
                    'invalid_action_reason', 'done_reason', 'step', 'task_id', 'map_name',
                    'move_distance', 'collision', 'is_success', 'oracle_success',
                    'current_position', 'target_position', 'object_name', 'object_size',
                ])
                self.csv_file.flush()

            if self.save_txt:
                self.txt_path = os.path.join(self.debug_log_dir, f'{self.role}_steps_{timestamp}.txt')
                self.txt_file = open(self.txt_path, 'w', encoding='utf-8')
                self.txt_file.write(f'[{self.role}] 调试日志开始\n')
                self.txt_file.flush()

            self.py_logger.info('[%s][调试文件] CSV=%s TXT=%s', self.role, self.csv_path or '未启用', self.txt_path or '未启用')

    def _on_training_end(self) -> None:
        if self.csv_file is not None:
            self.csv_file.close()
        if self.txt_file is not None:
            self.txt_file.close()

    def _reset_window(self) -> None:
        self.reward_window.clear()
        self.distance_window.clear()
        self.action_counter.clear()
        self.done_reason_counter.clear()
        self.invalid_action_count = 0
        self.stop_action_count = 0
        self.done_count = 0
        self.stationary_count = 0
        self.info_count = 0

    def _build_detail_line(self, slot_index: int, reward: float, done: bool, info: Dict) -> str:
        return (
            f"[{self.role}][逐步明细] 时间步={self.num_timesteps} 槽位={slot_index} "
            f"动作={info.get('action_name', 'unknown')} 奖励={reward:.3f} 结束={done} "
            f"结束原因={info.get('done_reason', 'ongoing')} 距离={float(info.get('distance_to_target', 0.0)):.2f} "
            f"距离变化={float(info.get('distance_delta', 0.0)):.2f} 无效动作={bool(info.get('invalid_action', False))} "
            f"无效原因={info.get('invalid_action_reason', '无')} 步数={info.get('step', 'NA')} "
            f"task_id={info.get('task_id', 'NA')} 地图={info.get('map_name', 'NA')}"
        )

    def _write_detail_record(self, slot_index: int, reward: float, done: bool, info: Dict) -> None:
        if self.csv_writer is not None:
            self.csv_writer.writerow([
                datetime.now().isoformat(timespec='seconds'),
                self.num_timesteps,
                self.role,
                slot_index,
                round(reward, 6),
                bool(done),
                info.get('action_name', 'unknown'),
                info.get('prev_distance'),
                info.get('distance_to_target'),
                info.get('distance_delta'),
                bool(info.get('invalid_action', False)),
                info.get('invalid_action_reason', ''),
                info.get('done_reason', 'ongoing'),
                info.get('step', 'NA'),
                info.get('task_id', 'NA'),
                info.get('map_name', 'NA'),
                info.get('move_distance', 0.0),
                bool(info.get('collision', False)),
                bool(info.get('is_success', False)),
                bool(info.get('oracle_success', False)),
                info.get('current_position', []),
                info.get('target_position', []),
                info.get('object_name', ''),
                info.get('object_size', ''),
            ])
            self.csv_file.flush()

        if self.txt_file is not None:
            self.txt_file.write(self._build_detail_line(slot_index, reward, done, info) + '\n')
            self.txt_file.flush()

    def _build_summary_hint(self) -> str:
        hints: List[str] = []
        if self.stop_action_count > 0:
            hints.append('出现 stop 动作，请关注是否过早停止')
        if self.invalid_action_count > 0:
            hints.append('存在无效动作，请关注越界或动作约束')
        if self.stationary_count > 0:
            hints.append('存在距离几乎不变的 step，请关注旋转/原地动作比例')
        if len(hints) == 0:
            return '策略在正常探索，可继续观察奖励和距离变化'
        return '；'.join(hints)

    def _on_step(self) -> bool:
        if not self.enabled:
            return True

        infos = self.locals.get('infos', [])
        rewards = np.asarray(self.locals.get('rewards', []), dtype=np.float32)
        dones = np.asarray(self.locals.get('dones', []), dtype=bool)
        if rewards.size > 0:
            self.reward_window.extend(rewards.tolist())

        for slot_index, info in enumerate(infos):
            reward = float(rewards[slot_index]) if slot_index < len(rewards) else 0.0
            done = bool(dones[slot_index]) if slot_index < len(dones) else False
            self.info_count += 1
            self.distance_window.append(float(info.get('distance_to_target', 0.0)))
            action_name = info.get('action_name', 'unknown')
            self.action_counter[action_name] += 1
            if action_name == 'stop':
                self.stop_action_count += 1
            if info.get('invalid_action'):
                self.invalid_action_count += 1
            if info.get('done_reason') and info.get('done_reason') != 'ongoing':
                self.done_reason_counter[str(info['done_reason'])] += 1
            prev_distance = info.get('prev_distance')
            curr_distance = info.get('distance_to_target')
            if prev_distance is not None and curr_distance is not None and abs(float(prev_distance) - float(curr_distance)) < 1e-4:
                self.stationary_count += 1
            self._write_detail_record(slot_index, reward, done, info)

        self.done_count += int(dones.sum())
        if self.num_timesteps >= self.next_log_step:
            mean_reward = float(np.mean(self.reward_window)) if len(self.reward_window) > 0 else 0.0
            mean_distance = float(np.mean(self.distance_window)) if len(self.distance_window) > 0 else 0.0
            hint = self._build_summary_hint()
            summary = (
                '[%s][训练摘要] 时间步=%d 平均奖励=%.3f 平均距离=%.2f 结束次数=%d '
                '无效动作=%d stop动作=%d 距离不变次数=%d 动作统计=%s 结束原因=%s 诊断=%s'
            )
            self.py_logger.info(
                summary,
                self.role,
                self.num_timesteps,
                mean_reward,
                mean_distance,
                self.done_count,
                self.invalid_action_count,
                self.stop_action_count,
                self.stationary_count,
                dict(self.action_counter),
                dict(self.done_reason_counter),
                hint,
            )
            if self.txt_file is not None:
                self.txt_file.write(
                    summary % (
                        self.role,
                        self.num_timesteps,
                        mean_reward,
                        mean_distance,
                        self.done_count,
                        self.invalid_action_count,
                        self.stop_action_count,
                        self.stationary_count,
                        dict(self.action_counter),
                        dict(self.done_reason_counter),
                        hint,
                    ) + '\n'
                )
                self.txt_file.flush()
            self.next_log_step += self.debug_interval
            self._reset_window()

        return True


def parse_args():
    parser = argparse.ArgumentParser(description='Train PPO on UAV-ON-AO')
    parser.add_argument('--train_dataset', type=str, required=True)
    parser.add_argument('--val_dataset', type=str, default='')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--total_timesteps', type=int, default=200000)
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints/ppo')
    parser.add_argument('--tensorboard_log', type=str, default='./runs/ppo')
    parser.add_argument('--simulator_tool_port', type=int, default=30000)
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--clip_model_name', type=str, default='openai/clip-vit-base-patch16')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--n_steps', type=int, default=128)
    parser.add_argument('--ppo_batch_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--progress_bar', action='store_true')
    parser.add_argument('--disable_eval', action='store_true')
    parser.add_argument('--debug_env_steps', action='store_true')
    parser.add_argument('--log_resets', action='store_true')
    parser.add_argument('--debug_interval', type=int, default=20)
    parser.add_argument('--smoke_test', action='store_true')
    parser.add_argument('--debug_save_csv', action='store_true')
    parser.add_argument('--debug_save_txt', action='store_true')
    parser.add_argument('--debug_log_dir', type=str, default='')
    parser.add_argument('--debug_detail_limit', type=int, default=4)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()

    from src.rl.feature_extractor import UAVOnFeatureExtractor
    from src.rl.vec_env import UAVOnVecEnv
    from utils.logger import logger

    if args.smoke_test:
        args.batch_size = 1
        args.total_timesteps = min(args.total_timesteps, 256)
        args.n_steps = min(args.n_steps, 64)
        args.ppo_batch_size = min(args.ppo_batch_size, 32)
        args.disable_eval = True
        args.debug_env_steps = True
        args.log_resets = True
        args.debug_interval = 1
        args.debug_save_csv = True
        args.debug_save_txt = True
        logger.info('[train_env][配置] smoke_test 已开启：batch_size=1、timesteps<=256、n_steps<=64、关闭评估')

    set_seed(args.seed)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.tensorboard_log, exist_ok=True)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id

    debug_log_dir = args.debug_log_dir or os.path.join(args.checkpoint_dir, 'debug_logs')

    encoder_cfg = {
        'model_name': args.clip_model_name,
        'device': None if args.device == 'auto' else args.device,
    }
    train_env = UAVOnVecEnv(
        dataset_path=args.train_dataset,
        batch_size=args.batch_size,
        encoder_cfg=encoder_cfg,
        max_steps=150,
        save_dir=args.checkpoint_dir,
        auto_reset=True,
        role='train_env',
        log_resets=args.log_resets,
        debug_env_steps=args.debug_env_steps,
        debug_interval=args.debug_interval,
        debug_detail_limit=args.debug_detail_limit,
    )

    policy_kwargs = {
        'features_extractor_class': UAVOnFeatureExtractor,
        'features_extractor_kwargs': {'features_dim': 256, 'hidden_dim': 256},
        'net_arch': {'pi': [256, 128], 'vf': [256, 128]},
    }

    model = PPO(
        policy='MultiInputPolicy',
        env=train_env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.ppo_batch_size,
        policy_kwargs=policy_kwargs,
        tensorboard_log=args.tensorboard_log,
        verbose=1,
        device=args.device,
        seed=args.seed,
    )

    callbacks = [
        CheckpointCallback(save_freq=max(args.n_steps, 1), save_path=args.checkpoint_dir, name_prefix='ppo_uavon'),
        RolloutDebugCallback(
            role='train_env',
            debug_interval=args.debug_interval,
            enabled=args.debug_env_steps,
            logger_obj=logger,
            debug_log_dir=debug_log_dir,
            save_csv=args.debug_save_csv,
            save_txt=args.debug_save_txt,
        ),
    ]

    eval_env = None
    if args.val_dataset and not args.disable_eval:
        eval_env = UAVOnVecEnv(
            dataset_path=args.val_dataset,
            batch_size=args.batch_size,
            encoder_cfg=encoder_cfg,
            max_steps=150,
            save_dir=os.path.join(args.checkpoint_dir, 'eval'),
            auto_reset=True,
            role='eval_env',
            log_resets=args.log_resets,
            debug_env_steps=False,
            debug_interval=args.debug_interval,
            debug_detail_limit=args.debug_detail_limit,
        )
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path=os.path.join(args.checkpoint_dir, 'best_model'),
                log_path=os.path.join(args.checkpoint_dir, 'eval_logs'),
                eval_freq=max(args.n_steps, 1),
                deterministic=True,
                render=False,
            )
        )
    elif args.disable_eval:
        logger.info('[train_env][配置] 已关闭评估环境，只保留训练环境日志')

    model.learn(total_timesteps=args.total_timesteps, callback=callbacks, progress_bar=args.progress_bar)
    final_path = os.path.join(args.checkpoint_dir, 'ppo_uavon_final')
    model.save(final_path)

    train_env.close()
    if eval_env is not None:
        eval_env.close()


if __name__ == '__main__':
    main()
