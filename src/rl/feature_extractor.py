# 该模块定义 PPO 的多模态特征提取器。
# 输入是一个字典观测：图像 embedding、目标 embedding、深度、状态。
# 输出是一个统一维度的融合特征，供策略网络和价值网络共享使用。

from gymnasium import spaces
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class UAVOnFeatureExtractor(BaseFeaturesExtractor):
    # 继承 SB3 的 BaseFeaturesExtractor，以便接入 MultiInputPolicy。
    def __init__(self, observation_space: spaces.Dict, features_dim: int = 256, hidden_dim: int = 256):
        # 告诉父类最终输出特征维度是多少。
        super().__init__(observation_space, features_dim)

        # 从 observation_space 中读取各模态输入维度。
        image_dim = observation_space.spaces["image_emb"].shape[0]
        goal_dim = observation_space.spaces["goal_emb"].shape[0]
        depth_dim = observation_space.spaces["depth"].shape[0]
        state_dim = observation_space.spaces["state"].shape[0]

        # 图像 embedding 分支：线性投影到隐藏空间，再归一化和激活。
        self.image_net = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        # 目标文本 embedding 分支。
        self.goal_net = nn.Sequential(
            nn.Linear(goal_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        # 深度特征通常信息密度更低，这里用较小维度分支处理。
        self.depth_net = nn.Sequential(
            nn.Linear(depth_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
        )
        # 状态特征分支同样投影到较小隐藏维度。
        self.state_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
        )
        # 四个分支拼接后总维度为 `hidden_dim + hidden_dim + hidden_dim/2 + hidden_dim/2 = 3 * hidden_dim`。
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        # 对图像 embedding 做单独映射。
        image_feat = self.image_net(observations["image_emb"])
        # 对目标 embedding 做单独映射。
        goal_feat = self.goal_net(observations["goal_emb"])
        # 对深度特征做映射。
        depth_feat = self.depth_net(observations["depth"])
        # 对状态特征做映射。
        state_feat = self.state_net(observations["state"])
        # 在特征维上拼接所有模态表示。
        fused = torch.cat([image_feat, goal_feat, depth_feat, state_feat], dim=1)
        # 输出统一的融合特征，供 PPO 后续网络使用。
        return self.fusion(fused)
