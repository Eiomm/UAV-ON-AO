# 该模块把项目自定义环境 `AirVLNENV` 适配成 Stable-Baselines3 的 `VecEnv`。
# 同时补充训练阶段的 step 级调试输出，帮助观察策略是否真的在推进。

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

from gymnasium import spaces
import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices, VecEnvObs

from src.env_uav import AirVLNENV
from src.rl.encoder import UAVOnObsEncoder
from utils.logger import logger


class UAVOnVecEnv(VecEnv):
    def __init__(
        self,
        dataset_path: str,
        batch_size: int,
        encoder_cfg: Optional[Dict[str, Any]] = None,
        max_steps: int = 150,
        save_dir: Optional[str] = None,
        auto_reset: bool = True,
        role: str = 'env',
        log_resets: bool = False,
        debug_env_steps: bool = False,
        debug_interval: int = 20,
        debug_detail_limit: int = 4,
    ) -> None:
        self.dataset_path = dataset_path
        self.batch_size = int(batch_size)
        self.max_steps = int(max_steps)
        self.save_dir = save_dir
        self.auto_reset = bool(auto_reset)
        self.role = role
        self.log_resets = bool(log_resets)
        self.debug_env_steps = bool(debug_env_steps)
        self.debug_interval = max(1, int(debug_interval))
        self.debug_detail_limit = max(1, int(debug_detail_limit))
        self.render_mode = None
        self.pending_actions: Optional[np.ndarray] = None
        self.step_wait_calls = 0

        self.env = AirVLNENV(
            batch_size=self.batch_size,
            dataset_path=dataset_path,
            save_path=save_dir,
            role=role,
            log_resets=log_resets,
        )
        self.encoder = UAVOnObsEncoder(**(encoder_cfg or {}))

        observation_space = spaces.Dict(
            {
                "image_emb": spaces.Box(low=-np.inf, high=np.inf, shape=(self.encoder.image_emb_dim,), dtype=np.float32),
                "goal_emb": spaces.Box(low=-np.inf, high=np.inf, shape=(self.encoder.goal_emb_dim,), dtype=np.float32),
                "depth": spaces.Box(low=0.0, high=100.0, shape=(36,), dtype=np.float32),
                "state": spaces.Box(low=-np.inf, high=np.inf, shape=(self.env.RL_STATE_FEATURE_DIM,), dtype=np.float32),
            }
        )
        action_space = spaces.Discrete(len(self.env.RL_ACTIONS))
        super().__init__(self.batch_size, observation_space, action_space)

    def _encode(self, raw_obs: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        return self.encoder.encode_observations(raw_obs)

    def _replace_indices(self, full_obs: Dict[str, np.ndarray], indices: Sequence[int], partial_obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        for key in full_obs.keys():
            full_obs[key][list(indices)] = partial_obs[key]
        return full_obs

    def reset(self) -> VecEnvObs:
        raw_obs = self.env.reset_batch()
        return self._encode(raw_obs)

    def step_async(self, actions: np.ndarray) -> None:
        self.pending_actions = np.asarray(actions, dtype=np.int64)

    def step_wait(self):
        if self.pending_actions is None:
            raise RuntimeError("step_async() must be called before step_wait().")

        raw_obs, rewards, dones, infos = self.env.step_batch(self.pending_actions.tolist())
        encoded_obs = self._encode(raw_obs)
        self.step_wait_calls += 1

        done_indices = [index for index, done in enumerate(dones) if done]
        for index in done_indices:
            infos[index]["terminal_observation"] = {key: value[index].copy() for key, value in encoded_obs.items()}

        if done_indices and self.auto_reset:
            reset_obs = self.env.reset_slots(done_indices)
            reset_encoded = self._encode(reset_obs)
            encoded_obs = self._replace_indices(encoded_obs, done_indices, reset_encoded)
            for _, env_index in enumerate(done_indices):
                infos[env_index]["reset_task_id"] = int(self.env.batch[env_index]["task_id"])

        self._maybe_log_step_summary(rewards=rewards, dones=dones, infos=infos)
        self.pending_actions = None
        return encoded_obs, rewards.astype(np.float32), dones.astype(bool), infos

    def _maybe_log_step_summary(self, rewards: np.ndarray, dones: np.ndarray, infos: Sequence[Dict[str, Any]]) -> None:
        if not self.debug_env_steps:
            return
        if self.step_wait_calls % self.debug_interval != 0 and not bool(np.any(dones)):
            return

        action_counter = Counter(info.get('action_name', 'unknown') for info in infos)
        mean_reward = float(np.mean(rewards)) if len(rewards) > 0 else 0.0
        distances = [float(info.get('distance_to_target', 0.0)) for info in infos]
        mean_distance = float(np.mean(distances)) if len(distances) > 0 else 0.0
        invalid_count = sum(1 for info in infos if info.get('invalid_action'))
        done_count = int(np.sum(dones))
        logger.info(
            '[%s][步进摘要] 调用=%d 平均奖励=%.3f 平均距离=%.2f 完成=%d/%d 无效动作=%d/%d 动作统计=%s',
            self.role,
            self.step_wait_calls,
            mean_reward,
            mean_distance,
            done_count,
            len(dones),
            invalid_count,
            len(infos),
            dict(action_counter),
        )

        for slot_index, info in enumerate(list(infos)[: self.debug_detail_limit]):
            logger.info(
                '[%s][槽位详情] 槽位=%d 动作=%s 奖励=%.3f 结束=%s 结束原因=%s 距离=%.2f 距离变化=%.2f 步数=%s 无效=%s 原因=%s task_id=%s 地图=%s',
                self.role,
                slot_index,
                info.get('action_name', 'unknown'),
                float(rewards[slot_index]) if slot_index < len(rewards) else 0.0,
                bool(dones[slot_index]) if slot_index < len(dones) else False,
                info.get('done_reason', 'ongoing'),
                float(info.get('distance_to_target', 0.0)),
                float(info.get('distance_delta', 0.0)),
                info.get('step', 'NA'),
                bool(info.get('invalid_action', False)),
                info.get('invalid_action_reason', '无'),
                info.get('task_id', 'NA'),
                info.get('map_name', 'NA'),
            )

    def close(self) -> None:
        self.env.delete_VectorEnvUtil()

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> List[Any]:
        return [getattr(self.env, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        for _ in self._get_indices(indices):
            setattr(self.env, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices: VecEnvIndices = None, **method_kwargs) -> List[Any]:
        method = getattr(self.env, method_name)
        return [method(*method_args, **method_kwargs) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices: VecEnvIndices = None) -> List[bool]:
        return [False for _ in self._get_indices(indices)]

    def _get_indices(self, indices: VecEnvIndices) -> List[int]:
        if indices is None:
            return list(range(self.batch_size))
        if isinstance(indices, int):
            return [indices]
        return list(indices)
