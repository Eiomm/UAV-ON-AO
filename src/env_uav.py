from collections import OrderedDict
import copy
import random
import sys
import time
import numpy as np
import math
import os
import json
from pathlib import Path
import airsim
import random
from typing import Any, Dict, List, Optional, Sequence

import tqdm
from src.common.param import args
from utils.logger import logger
from airsim_plugin.airsim_settings import AirsimActions
sys.path.append(str(Path(str(os.getcwd())).resolve()))
from airsim_plugin.AirVLNSimulatorClientTool import AirVLNSimulatorClientTool
from utils.env_utils_uav import SimState, getNextPosition
from utils.env_vector_uav import VectorEnvUtil



class AirVLNENV:
    RL_STATE_FEATURE_DIM = 7 + 8
    RL_ACTIONS = {
        0: 'stop',
        1: 'forward',
        2: 'left',
        3: 'right',
        4: 'rotl',
        5: 'rotr',
        6: 'ascend',
        7: 'descend',
    }

    def __init__(self, batch_size=8, 
                 dataset_path=None,
                 save_path=None,
                 seed=1,
                 activate_maps=[],
                 role: str = 'env',
                 log_resets: bool = False,
                 ):
        self.batch_size = batch_size
        self.dataset_path = dataset_path
        self.epoch_done = False
        self.seed = seed
        self.collected_keys = set()
        #self.dataset_group_by_scene = dataset_group_by_scene
        self.activate_maps = set(activate_maps)
        self.exist_save_path = save_path
        self.role = role
        self.log_resets = bool(log_resets)
        load_data = self.load_my_datasets()
        self.data = load_data
        logger.info('Loaded dataset {}.'.format(len(self.data)))
        self.index_data = 0
        self.dataset_group_by_scene = True
        self.data = self._group_scenes()
        logger.info('dataset grouped by scene, ')
        
        scenes = [item['map_name'] for item in self.data]
        self.scenes = set(scenes)
        self.sim_states: Optional[List[SimState]] = [None for _ in range(batch_size)]
        self.last_using_map_list = []
        self.one_scene_could_use_num = 5e3
        self.this_scene_used_cnt = 0
        self.scene_task_pools = self._build_scene_task_pools()
        self.scene_task_indices = {scene_name: 0 for scene_name in self.scene_task_pools.keys()}
        self.scene_name_order = list(self.scene_task_pools.keys())
        self.scene_round_robin_index = 0
        self.rl_action_history: List[List[int]] = [[] for _ in range(batch_size)]
        self.init_VectorEnvUtil()

    def load_my_datasets(self):
        """
            load object location json file, reconstruct a json file with every infomation
            
            return: object_info (contains position, rotation, scale, object name, instruction )
        """
        data=[]
        trajectory_path = os.path.join(self.dataset_path)

        data_file= json.load(open(self.dataset_path, 'r'))
        for index, item in enumerate(tqdm.tqdm(data_file, desc="Loading")):
            traj_info={}
            traj_info['map_name'] = item['map_name']
            traj_info['object_name'] = item['true_name']
            traj_info['object_size'] = item['size']
            traj_info['object_position'] = item['pose']
            traj_info['start_pose'] = item['start_pose']
            traj_info['description'] = item['description']
            traj_info['distance_to_target'] = item['info']['euclidean_distance']
            traj_info['trajectory_dir'] = trajectory_path
            traj_info['size'] = item['size']
            traj_info['task_id'] = item['episode_id']
            #traj_info['instruction'] = item['instruction']
            data.append(traj_info)
        return data
    
    def _group_scenes(self):
        """
            group all objects with their scene name, choose objects which
        """
        scene_sort_keys: OrderedDict[str, int] = {}
        for item in self.data:
            if str(item['map_name']) not in scene_sort_keys:
                scene_sort_keys[str(item['map_name'])] = len(scene_sort_keys)
        return sorted(self.data, key=lambda e: (scene_sort_keys[str(e['map_name'])]))

    def _build_scene_task_pools(self):
        scene_task_pools = {}
        for item in self.data:
            scene_name = str(item['map_name'])
            scene_task_pools.setdefault(scene_name, []).append(copy.deepcopy(item))
        return scene_task_pools
        

    def init_VectorEnvUtil(self):
        self.delete_VectorEnvUtil()
        self.VectorEnvUtil = VectorEnvUtil(self.scenes, self.batch_size)

    def delete_VectorEnvUtil(self):
        if hasattr(self, 'VectorEnvUtil'):
            del self.VectorEnvUtil
        import gc
        gc.collect()

    
    def next_minibatch(self, skip_scenes=[], data_it=0):
        batch = []
        
        if self.epoch_done and self.index_data >= len(self.data):
            self.batch = None
            return

        while True:
            if self.index_data >= len(self.data):
                self.epoch_done = True
                random.shuffle(self.data)
                logger.warning('random shuffle data and pad to batch size')
                if self.dataset_group_by_scene:
                    self.data = self._group_scenes()
                    logger.warning('dataset grouped by scene')

                if len(batch) == 0:
                    self.index_data = 0
                    self.batch = None
                    return

                self.index_data = self.batch_size - len(batch)
                batch += self.data[:self.index_data]
                self.index_data = len(self.data)+1
                break

            task = self.data[self.index_data]

            if task['map_name'] in skip_scenes:
                self.index_data += 1
                continue

            batch.append(task)
            self.index_data += 1

            if len(batch) == self.batch_size:
                break 

        self.batch = copy.deepcopy(batch)
        assert len(self.batch) == self.batch_size, 'next_minibatch error'
        self.VectorEnvUtil.set_batch(self.batch)
        return self.batch
    
    def changeToNewTask(self, source: str = 'reset'):
        self._changeEnv(need_change=False)
        self._setDrone()
        self.update_measurements(source=source)

    
    def _setDrone(self, reset_indices: Optional[Sequence[int]] = None):
        reset_index_set = None if reset_indices is None else set(reset_indices)
        drone_position_info = []
        drone_quaternior_info = []
        for batch_index, item in enumerate(self.batch):
            if reset_index_set is None or batch_index in reset_index_set or self.sim_states[batch_index] is None:
                drone_position_info.append(item['start_pose']['start_position'])
                drone_quaternior_info.append(item['start_pose']['start_quaternionr'])
            else:
                current_pose = self.sim_states[batch_index].pose
                drone_position_info.append(current_pose[:3])
                drone_quaternior_info.append(current_pose[3:])

        poses = []
        cnt = 0
        for index_1, item in enumerate(self.machines_info):
            poses.append([])
            for index_2, _ in enumerate(item['open_scenes']):
                pose = airsim.Pose(
                    position_val=airsim.Vector3r(
                        x_val=drone_position_info[cnt][0],
                        y_val=drone_position_info[cnt][1],
                        z_val=drone_position_info[cnt][2],
                    ),
                    orientation_val=airsim.Quaternionr(
                        x_val=drone_quaternior_info[cnt][0],
                        y_val=drone_quaternior_info[cnt][1],
                        z_val=drone_quaternior_info[cnt][2],
                        w_val=drone_quaternior_info[cnt][3],
                    ),
                )
                poses[index_1].append(pose)
                cnt += 1

        self.simulator_tool.setPoses(poses=poses)
        state_info_results = self.simulator_tool.getSensorInfo()

        cnt = 0
        for index_1, item in enumerate(self.machines_info):
            for index_2, _ in enumerate(item['open_scenes']):
                if reset_index_set is None or cnt in reset_index_set or self.sim_states[cnt] is None:
                    self.sim_states[cnt] = SimState(index=cnt, step=0, task_info=self.batch[cnt])
                self.sim_states[cnt].sensorInfo = [state_info_results[index_1][index_2]]
                cnt += 1


    def _changeEnv(self, need_change: bool = True):
        using_map_list = [item['map_name'] for item in self.batch]
        
        assert len(using_map_list) == self.batch_size, '错误'

        machines_info_template = copy.deepcopy(args.machines_info)
        total_max_scene_num = 0
        for item in machines_info_template:
            total_max_scene_num += item['MAX_SCENE_NUM']
        assert self.batch_size <= total_max_scene_num, 'error args param: batch_size'

        machines_info = []
        ix = 0
        for index, item in enumerate(machines_info_template):
            machines_info.append(item)
            delta = min(self.batch_size, item['MAX_SCENE_NUM'], len(using_map_list)-ix)
            machines_info[index]['open_scenes'] = using_map_list[ix : ix + delta]
            
            gpu_ids = [int(g) for g in str(args.gpu_id).split(',') if str(g).strip() != '']
            if len(gpu_ids) == 0:
                gpu_ids = [0]
            n = len(machines_info[index]['open_scenes'])
            machines_info[index]['gpus'] = [gpu_ids[i % len(gpu_ids)] for i in range(n)]
            ix += delta

        cnt = 0
        for item in machines_info:
            cnt += len(item['open_scenes'])
        assert self.batch_size == cnt, 'error create machines_info'

        #
        if self.this_scene_used_cnt < self.one_scene_could_use_num and \
            len(set(using_map_list)) == 1 and len(set(self.last_using_map_list)) == 1 and \
            using_map_list[0] is not None and self.last_using_map_list[0] is not None and \
            using_map_list[0] == self.last_using_map_list[0] and \
            need_change == False:
            self.this_scene_used_cnt += 1
            logger.warning('no need to change env: {}'.format(using_map_list))
            # use the current environments
            return
        else:
            logger.warning('to change env: {}'.format(using_map_list))
 
        #
        while True:
            try:
                self.machines_info = copy.deepcopy(machines_info)
                print('machines_info:', self.machines_info)
                self.simulator_tool = AirVLNSimulatorClientTool(machines_info=self.machines_info)
                self.simulator_tool.run_call()
                
                break
            except Exception as e:
                logger.error("启动场景失败 {}".format(e))
                time.sleep(3)
            except:
                logger.error('启动场景失败')
                time.sleep(3)

        self.last_using_map_list = using_map_list.copy()
        self.this_scene_used_cnt = 1


    def get_obs(self):
        obs_states = self._getStates()
        obs, states = self.VectorEnvUtil.get_obs(obs_states)
        self.sim_states = states
        return obs

    def _getStates(self):
        responses = self.simulator_tool.getImageResponses()
        cnt = 0
        for item in responses:
            cnt += len(item)
        assert len(responses) == len(self.machines_info), 'error'
        assert cnt == self.batch_size, 'error'

        states = [None for _ in range(self.batch_size)]
        cnt = 0
        for index_1, item in enumerate(self.machines_info):
            for index_2 in range(len(item['open_scenes'])):
                rgb_images = responses[index_1][index_2][0]
                depth_images = responses[index_1][index_2][1]
                state = self.sim_states[cnt]
                states[cnt] = (rgb_images, depth_images, state)
                cnt += 1
        return states
    
    def _get_current_state(self) -> list:
        states = []
        cnt = 0
        for index_1, item in enumerate(self.machines_info):
            states.append([])
            for index_2, _ in enumerate(item['open_scenes']):
                s = self.sim_states[cnt].state
                state = airsim.KinematicsState()
                state.position = airsim.Vector3r(*s['position'])
                state.orientation = airsim.Quaternionr(*s['orientation'])
                state.linear_velocity = airsim.Vector3r(*s['linear_velocity'])
                state.angular_velocity = airsim.Vector3r(*s['angular_velocity'])
                states[index_1].append(state)
                cnt += 1
        return states

    def _get_current_pose(self) -> list:
        poses = []
        cnt = 0
        for index_1, item in enumerate(self.machines_info):
            poses.append([])
            for index_2, _ in enumerate(item['open_scenes']):
                poses[index_1].append(
                    self.sim_states[cnt].pose
                )
                cnt += 1
        return poses

    def reset(self):
        self.changeToNewTask(source='legacy_reset')
        return self.get_obs()

    def _resolve_reset_source(self, source: str):
        if str(self.role).startswith('eval') or str(self.role).endswith('eval_env'):
            return 'eval_reset'
        return source

    def _format_target_position_for_log(self, target_position):
        coords = np.asarray(target_position, dtype=np.float32)
        if coords.ndim == 2 and coords.shape[1] == 3:
            return np.round(coords[0], 2).tolist()
        return np.round(coords, 2).tolist()

    def sample_tasks(self, batch_size: Optional[int] = None):
        if batch_size is not None and int(batch_size) != self.batch_size:
            raise ValueError(f'batch_size mismatch: expected {self.batch_size}, got {batch_size}')

        unique_scene_count = len(self.scene_name_order)
        if unique_scene_count >= self.batch_size:
            selected_scenes = []
            for offset in range(self.batch_size):
                scene_index = (self.scene_round_robin_index + offset) % unique_scene_count
                selected_scenes.append(self.scene_name_order[scene_index])
            self.scene_round_robin_index = (self.scene_round_robin_index + self.batch_size) % unique_scene_count
            return [self.sample_task_for_scene(scene_name) for scene_name in selected_scenes]

        if unique_scene_count == 1 and self.batch_size > 1:
            only_scene = self.scene_name_order[0]
            raise RuntimeError(
                f'RL batch_size={self.batch_size} requires at least {self.batch_size} unique scenes, '
                f'but dataset only contains one scene: {only_scene}. '
                'Use batch_size=1 for a single-scene dataset, or build a merged dataset with multiple scenes.'
            )

        batch = self.next_minibatch(skip_scenes=[])
        if batch is not None:
            return batch

        self.epoch_done = False
        self.index_data = 0
        batch = self.next_minibatch(skip_scenes=[])
        if batch is None:
            raise RuntimeError('Failed to sample tasks from dataset.')
        return batch

    def sample_task_for_scene(self, scene_name: str):
        if scene_name not in self.scene_task_pools:
            raise KeyError(f'Unknown scene: {scene_name}')

        task_pool = self.scene_task_pools[scene_name]
        if len(task_pool) == 0:
            raise RuntimeError(f'No tasks available for scene {scene_name}')

        index = self.scene_task_indices[scene_name]
        if index > 0 and index % len(task_pool) == 0:
            random.shuffle(task_pool)
        task = copy.deepcopy(task_pool[index % len(task_pool)])
        self.scene_task_indices[scene_name] = index + 1
        return task

    def load_batch(self, tasks: Sequence[Dict[str, Any]]):
        if len(tasks) != self.batch_size:
            raise ValueError(f'Expected {self.batch_size} tasks, got {len(tasks)}')

        self.batch = copy.deepcopy(list(tasks))
        self.VectorEnvUtil.set_batch(self.batch)
        return self.batch

    def _get_pose_and_yaw(self, sim_state: SimState):
        pose = sim_state.pose
        position = np.asarray(pose[:3], dtype=np.float32)
        quaternion = airsim.Quaternionr(
            x_val=pose[3],
            y_val=pose[4],
            z_val=pose[5],
            w_val=pose[6],
        )
        _, _, yaw = airsim.to_eularian_angles(quaternion)
        return position, float(yaw)

    def _compute_distance_to_target_from_position(self, position: np.ndarray, target_position):
        coords = np.asarray(target_position, dtype=np.float32)
        if coords.ndim == 2 and coords.shape[1] == 3:
            dists = np.linalg.norm(coords - position[None, :], axis=1)
            return float(dists.min())
        return float(np.linalg.norm(position - coords))

    def _compute_distance_to_target(self, sim_state: SimState, task_info: Dict[str, Any]):
        position, _ = self._get_pose_and_yaw(sim_state)
        return self._compute_distance_to_target_from_position(position, task_info['object_position'])

    def compute_success(self, index: int):
        return self._compute_distance_to_target(self.sim_states[index], self.batch[index]) <= self.sim_states[index].SUCCESS_DISTANCE

    def _depth_to_grid(self, depth_images):
        grids = []
        for depth_image in depth_images:
            distance_image = np.asarray(depth_image, dtype=np.float32) / 255.0 * 100.0
            grid = distance_image
            if grid.ndim == 2:
                rows = np.array_split(grid, 3, axis=0)
                pooled_rows = []
                for row in rows:
                    cols = np.array_split(row, 3, axis=1)
                    pooled_rows.append([float(np.min(col)) for col in cols])
                grid = np.asarray(pooled_rows, dtype=np.float32)
            grids.append(grid)
        return np.stack(grids, axis=0).astype(np.float32)

    def _action_histogram(self, index: int, window_size: int = 10):
        history = self.rl_action_history[index][-window_size:]
        histogram = np.zeros(len(self.RL_ACTIONS), dtype=np.float32)
        if len(history) == 0:
            return histogram
        for action_id in history:
            histogram[int(action_id)] += 1.0
        histogram /= float(len(history))
        return histogram

    def _build_state_features(self, index: int):
        sim_state = self.sim_states[index]
        task = self.batch[index]
        position, yaw = self._get_pose_and_yaw(sim_state)
        start_position = np.asarray(task['start_pose']['start_position'], dtype=np.float32)
        rel_position = position - start_position
        step_ratio = float(sim_state.step) / float(max(1, int(args.maxActions)))
        move_distance = float(sim_state.move_distance) / float(max(1, int(args.maxActions) * args.xOy_step_size))
        state_vector = np.concatenate(
            [
                rel_position.astype(np.float32),
                np.asarray([math.sin(yaw), math.cos(yaw), step_ratio, move_distance], dtype=np.float32),
                self._action_histogram(index),
            ],
            axis=0,
        )
        return state_vector.astype(np.float32)

    def build_obs(self, indices: Optional[Sequence[int]] = None):
        return self.get_obs_dict(indices=indices)

    def get_obs_dict(self, indices: Optional[Sequence[int]] = None):
        obs_states = self._getStates()
        observations = []
        for index, obs_state in enumerate(obs_states):
            if indices is not None and index not in set(indices):
                continue

            rgb_images, depth_images, sim_state = obs_state
            depth_grids = self._depth_to_grid(depth_images)
            distance_to_target = self._compute_distance_to_target(sim_state, self.batch[index])
            observations.append({
                'rgb': list(rgb_images),
                'depth': depth_grids,
                'state': self._build_state_features(index),
                'goal_text': self.batch[index]['description'],
                'task_id': self.batch[index]['task_id'],
                'map_name': self.batch[index]['map_name'],
                'distance_to_target': np.float32(distance_to_target),
                'step': np.int32(sim_state.step),
                'move_distance': np.float32(sim_state.move_distance),
                'object_name': self.batch[index]['object_name'],
                'object_size': self.batch[index]['object_size'],
            })
        return observations

    def reset_batch(self, tasks: Optional[Sequence[Dict[str, Any]]] = None):
        if tasks is None:
            tasks = self.sample_tasks()
        self.load_batch(tasks)
        self.changeToNewTask(source='reset_batch')
        self.rl_action_history = [[] for _ in range(self.batch_size)]
        return self.get_obs_dict()

    def reset_slots(self, indices: Sequence[int], tasks: Optional[Sequence[Dict[str, Any]]] = None):
        index_list = [int(index) for index in indices]
        if len(index_list) == 0:
            return []

        if tasks is None:
            tasks = []
            for index in index_list:
                current_scene = self.batch[index]['map_name']
                tasks.append(self.sample_task_for_scene(current_scene))

        if len(tasks) != len(index_list):
            raise ValueError('tasks length must match indices length')

        for index, task in zip(index_list, tasks):
            if task['map_name'] != self.batch[index]['map_name']:
                raise ValueError('reset_slots only supports same-scene task replacement')
            self.batch[index] = copy.deepcopy(task)
            self.rl_action_history[index] = []

        self.VectorEnvUtil.set_batch(self.batch)
        self._setDrone(reset_indices=index_list)
        self.update_measurements(source='reset_slots', indices=index_list)
        return self.get_obs_dict(indices=index_list)

    def _action_to_step_size(self, action_name: str):
        if action_name in ('rotl', 'rotr'):
            return args.rotateAngle
        if action_name in ('ascend', 'descend'):
            return args.z_step_size
        return args.xOy_step_size

    def _would_leave_search_bounds(self, index: int, action_name: str):
        if action_name not in ('forward', 'left', 'right'):
            return False

        current_pose = self.sim_states[index].pose
        airsim_pose = airsim.Pose(
            airsim.Vector3r(*current_pose[:3]),
            airsim.Quaternionr(
                x_val=current_pose[3],
                y_val=current_pose[4],
                z_val=current_pose[5],
                w_val=current_pose[6],
            ),
        )
        new_pose, _ = getNextPosition(airsim_pose, action_name, self._action_to_step_size(action_name), True)
        start_position = np.asarray(self.batch[index]['start_pose']['start_position'], dtype=np.float32)
        x_min, x_max = start_position[0] - 50.0, start_position[0] + 50.0
        y_min, y_max = start_position[1] - 50.0, start_position[1] + 50.0
        return not (x_min <= new_pose.position.x_val <= x_max and y_min <= new_pose.position.y_val <= y_max)

    def _execute_rl_actions(self, action_names: Sequence[str], noop_mask: Sequence[bool]):
        poses = []
        fly_types = []
        action_names = list(action_names)
        noop_mask = list(noop_mask)

        for index, action_name in enumerate(action_names):
            current_pose = self.sim_states[index].pose
            airsim_pose = airsim.Pose(
                airsim.Vector3r(*current_pose[:3]),
                airsim.Quaternionr(
                    x_val=current_pose[3],
                    y_val=current_pose[4],
                    z_val=current_pose[5],
                    w_val=current_pose[6],
                ),
            )

            if self.sim_states[index].is_end or noop_mask[index] or action_name == 'stop':
                new_pose = airsim_pose
                fly_type = 'move'
                delta_yaw = 0.0
            else:
                step_size = self._action_to_step_size(action_name)
                new_pose, fly_type = getNextPosition(airsim_pose, action_name, step_size, True)
                (_, _, prev_yaw) = airsim.to_eularian_angles(airsim_pose.orientation)
                (_, _, curr_yaw) = airsim.to_eularian_angles(new_pose.orientation)
                delta_yaw = abs((math.degrees(curr_yaw - prev_yaw) + 180) % 360 - 180)

            self.sim_states[index].heading_changes.append(delta_yaw)
            next_position = np.asarray([new_pose.position.x_val, new_pose.position.y_val, new_pose.position.z_val], dtype=np.float32)
            target_coords = np.asarray(self.batch[index]['object_position'], dtype=np.float32)
            if target_coords.ndim == 2 and target_coords.shape[1] == 3:
                dists = np.linalg.norm(target_coords - next_position[None, :], axis=1)
                min_dist = float(dists.min())
            else:
                min_dist = float(np.linalg.norm(next_position - target_coords))
            if min_dist < self.sim_states[index].SUCCESS_DISTANCE:
                self.sim_states[index].oracle_success = True

            poses.append(new_pose)
            fly_types.append(fly_type)

        format_pose = []
        format_fly_type = []
        cnt = 0
        for machine_info in self.machines_info:
            format_pose.append([])
            format_fly_type.append([])
            for _ in machine_info['open_scenes']:
                format_pose[-1].append(poses[cnt])
                format_fly_type[-1].append(fly_types[cnt])
                cnt += 1

        result = self.simulator_tool.move_to_next_pose(poses_list=format_pose, fly_types=format_fly_type)
        if not result:
            logger.error('move_to_next_pose error')

        cnt = 0
        for index1, item in enumerate(self.machines_info):
            for index2, _ in enumerate(item['open_scenes']):
                self.sim_states[cnt].is_collisioned = bool(result[index1][index2]['collision'])
                cnt += 1

        for index, action_name in enumerate(action_names):
            if self.sim_states[index].is_end:
                continue

            self.sim_states[index].step += 1
            if action_name == 'stop':
                self.sim_states[index].is_end = True

            trajectory = self.sim_states[index].trajectory
            previous_position = np.asarray(trajectory[-1]['sensors']['state']['position'], dtype=np.float32)
            current_position = np.asarray([poses[index].position.x_val, poses[index].position.y_val, poses[index].position.z_val], dtype=np.float32)
            step_dist = float(np.linalg.norm(current_position - previous_position))
            self.sim_states[index].move_distance += step_dist

            target = np.asarray(self.sim_states[index].target_position, dtype=np.float32)
            distance_to_target = float(np.linalg.norm(current_position - target))

            self.sim_states[index].trajectory.append({
                'sensors': {
                    'state': {
                        'position': [poses[index].position.x_val, poses[index].position.y_val, poses[index].position.z_val],
                        'quaternionr': [poses[index].orientation.x_val, poses[index].orientation.y_val, poses[index].orientation.z_val, poses[index].orientation.w_val],
                    }
                },
                'move_distance': round(self.sim_states[index].move_distance, 2),
                'distance_to_target': round(distance_to_target, 2),
            })

            if self.sim_states[index].is_collisioned:
                self.sim_states[index].is_end = True
            if self.sim_states[index].step >= int(args.maxActions):
                self.sim_states[index].is_end = True

    def step_batch(self, action_ids: Sequence[int]):
        if self.batch is None:
            raise RuntimeError('Environment batch is not initialized. Call reset_batch() first.')

        if len(action_ids) != self.batch_size:
            raise ValueError(f'Expected {self.batch_size} actions, got {len(action_ids)}')

        action_ids = [int(action_id) for action_id in action_ids]
        action_names = [self.RL_ACTIONS[action_id] for action_id in action_ids]
        previous_distances = [self._compute_distance_to_target(self.sim_states[index], self.batch[index]) for index in range(self.batch_size)]
        noop_mask = [self._would_leave_search_bounds(index, action_name) for index, action_name in enumerate(action_names)]
        invalid_action_reasons = ['out_of_bounds' if noop_mask[index] else None for index in range(self.batch_size)]

        for index, action_id in enumerate(action_ids):
            if not self.sim_states[index].is_end:
                self.rl_action_history[index].append(action_id)

        self._execute_rl_actions(action_names=action_names, noop_mask=noop_mask)
        observations = self.get_obs_dict()

        rewards = np.zeros(self.batch_size, dtype=np.float32)
        dones = np.zeros(self.batch_size, dtype=bool)
        infos = []
        for index, observation in enumerate(observations):
            current_distance = float(observation['distance_to_target'])
            previous_distance = float(previous_distances[index])
            distance_delta = previous_distance - current_distance
            progress_reward = 0.2 * float(np.clip((previous_distances[index] - current_distance) / 5.0, -1.0, 1.0))
            reward = progress_reward - 0.01

            if noop_mask[index]:
                reward -= 0.05

            is_success = current_distance <= self.sim_states[index].SUCCESS_DISTANCE
            if action_names[index] == 'stop':
                reward = 5.0 if is_success else -0.5

            if self.sim_states[index].is_collisioned:
                reward = -1.0

            if self.sim_states[index].step >= int(args.maxActions) and action_names[index] != 'stop' and not self.sim_states[index].is_collisioned:
                reward -= 0.2

            done_reason = 'ongoing'
            done = bool(
                self.sim_states[index].is_collisioned or
                action_names[index] == 'stop' or
                self.sim_states[index].step >= int(args.maxActions)
            )
            if self.sim_states[index].is_collisioned:
                done_reason = 'collision'
            elif action_names[index] == 'stop':
                done_reason = 'success_stop' if is_success else 'stop_far'
            elif self.sim_states[index].step >= int(args.maxActions):
                done_reason = 'timeout'
            self.sim_states[index].is_end = done

            rewards[index] = np.float32(reward)
            dones[index] = done
            infos.append({
                'env_role': self.role,
                'action_id': action_ids[index],
                'action_name': action_names[index],
                'invalid_action': bool(noop_mask[index]),
                'invalid_action_reason': invalid_action_reasons[index],
                'prev_distance': previous_distance,
                'distance_to_target': current_distance,
                'distance_delta': float(distance_delta),
                'is_success': bool(is_success and action_names[index] == 'stop'),
                'oracle_success': bool(self.sim_states[index].oracle_success),
                'collision': bool(self.sim_states[index].is_collisioned),
                'done_reason': done_reason,
                'task_id': self.batch[index]['task_id'],
                'map_name': self.batch[index]['map_name'],
                'move_distance': float(self.sim_states[index].move_distance),
                'step': int(self.sim_states[index].step),
                'current_position': [float(value) for value in self.sim_states[index].pose[:3]],
                'target_position': self._format_target_position_for_log(self.batch[index]['object_position']),
                'object_name': self.batch[index]['object_name'],
                'object_size': self.batch[index]['object_size'],
            })

        return observations, rewards, dones, infos
        
    def makeActions(self, action_list, steps_size, is_fixed):
        poses = []
        fly_types = []
        for index, action in enumerate(action_list):
            if self.sim_states[index].is_end == True:
                action = 'stop'
                # continue
            if action == 'stop' or self.sim_states[index].step >= int(args.maxActions):
                self.sim_states[index].is_end = True

            current_pose = self.sim_states[index].pose

            if isinstance(current_pose, list):
                pos = current_pose[:3]
                quat = current_pose[3:]
                airsim_pose = airsim.Pose(airsim.Vector3r(*pos),
                                          airsim.Quaternionr(x_val=quat[0], y_val=quat[1], z_val=quat[2], w_val=quat[3]))
        
            (new_pose, fly_type) = getNextPosition(airsim_pose, action, steps_size[index],is_fixed)

            (prev_pitch,prev_roll, prev_yaw) = airsim.to_eularian_angles(airsim_pose.orientation)
            (curr_pitch,curr_roll, curr_yaw) = airsim.to_eularian_angles(new_pose.orientation)
            delta_yaw = abs((math.degrees(curr_yaw - prev_yaw) + 180) % 360 - 180)
            self.sim_states[index].heading_changes.append(delta_yaw)
            pos = new_pose.position

            curr = np.array([pos.x_val, pos.y_val, pos.z_val])
            coords = np.array(self.batch[index]["object_position"])
            if coords.ndim == 2 and coords.shape[1] == 3:
                dists = np.linalg.norm(coords - curr[None, :], axis=1)
                min_dist = dists.min()
            else:
                min_dist = np.linalg.norm(curr - coords)
            if min_dist < self.sim_states[index].SUCCESS_DISTANCE:
                self.sim_states[index].oracle_success = True

            poses.append(new_pose)
            fly_types.append(fly_type)
            
        format_pose =[]
        format_fly_type =[]
        cnt = 0
        for index1, item in enumerate(self.machines_info):
            format_pose.append([])
            format_fly_type.append([])
            for index2 ,_ in enumerate(item['open_scenes']):
                format_pose[index1].append(poses[cnt])
                format_fly_type[index1].append(fly_types[cnt])
                cnt += 1
        
        result = self.simulator_tool.move_to_next_pose(poses_list=format_pose, fly_types=format_fly_type)
        
        if not result:
            logger.error('move_to_next_pose error')

        cnt=0
        for index1, item in enumerate(self.machines_info):
            for index2 ,_ in enumerate(item['open_scenes']):
                self.sim_states[cnt].is_collisioned = result[index1][index2]['collision']

        for index, action in enumerate(action_list):
            if self.sim_states[index].is_end == True:
                continue

            if action == 'stop' or self.sim_states[index].step >= int(args.maxActions):
                self.sim_states[index].is_end = True

            self.sim_states[index].step += 1
            
            traj = self.sim_states[index].trajectory
            if len(traj) >= 1:
                p_prev = np.array(traj[-1]['sensors']['state']['position'])
            else:
                p_prev = np.array([poses[index].position.x_val,
                                poses[index].position.y_val,
                                poses[index].position.z_val])
            p_curr = np.array([poses[index].position.x_val,
                            poses[index].position.y_val,
                            poses[index].position.z_val])
            step_dist = np.linalg.norm(p_curr - p_prev)
            self.sim_states[index].move_distance += step_dist

            target = np.array(self.sim_states[index].target_position)
            distance_to_target = float(np.linalg.norm(p_curr - target))

            self.sim_states[index].trajectory.append({
                'sensors': {
                    'state':{
                        'position' :[poses[index].position.x_val, poses[index].position.y_val, poses[index].position.z_val],
                        'quaternionr' :[poses[index].orientation.x_val, poses[index].orientation.y_val, poses[index].orientation.z_val, poses[index].orientation.w_val]
                    }
                },
                'move_distance': round(self.sim_states[index].move_distance, 2),
                'distance_to_target': round(distance_to_target, 2),
            })

            

    def update_measurements(self, source: str = 'reset', indices: Optional[Sequence[int]] = None):
        self._update_distance_to_target(source=source, indices=indices)
        
    def _update_distance_to_target(self, source: str = 'reset', indices: Optional[Sequence[int]] = None):
        target_positions = [item['object_position'] for item in self.batch]
        active_indices = list(range(len(target_positions))) if indices is None else [int(index) for index in indices]
        reset_source = self._resolve_reset_source(source)

        for idx in active_indices:
            target_position = target_positions[idx]
            curr = np.array(self.sim_states[idx].pose[0:3])
            coords = np.array(target_position)

            if coords.ndim == 2 and coords.shape[1] == 3:
                dists = np.linalg.norm(coords - curr[None, :], axis=1)
                distance = float(dists.min())
            else:
                distance = float(np.linalg.norm(curr - coords))

            if self.log_resets:
                logger.info(
                    '[%s][%s] 槽位=%d/%d 当前距离=%.2f 当前位置=(%.2f, %.2f, %.2f) 目标位置=%s task_id=%s 地图=%s',
                    self.role,
                    reset_source,
                    idx,
                    len(self.batch),
                    round(distance, 2),
                    curr[0],
                    curr[1],
                    curr[2],
                    self._format_target_position_for_log(target_position),
                    self.batch[idx]['task_id'],
                    self.batch[idx]['map_name'],
                )
     
