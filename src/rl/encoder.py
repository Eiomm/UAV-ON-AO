# 该模块负责把环境返回的原始观测编码成 PPO 可直接消费的数值特征。
# 观测由四部分组成：
# 1. `goal_text`：目标描述文本，经 CLIP 文本编码器得到语义向量；
# 2. `rgb`：多视角 RGB 图像，经 CLIP 图像编码器得到视觉向量；
# 3. `depth`：深度信息，直接整理为浮点数组；
# 4. `state`：无人机状态特征，直接整理为浮点数组。

import io
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class UAVOnObsEncoder:
    # 这个类把环境观测转换成一个字典，供 SB3 的 MultiInputPolicy 使用。
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch16",
        device: Optional[str] = None,
        num_views: int = 4,
    ) -> None:
        # 保存模型名，方便外部排查当前使用的视觉语言模型。
        self.model_name = model_name
        # 若未显式指定设备，则优先使用 CUDA，否则退回 CPU。
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # 每个时刻环境会返回固定数量的视角图像。
        self.num_views = int(num_views)

        # CLIPProcessor 负责文本 tokenization 和图像预处理。
        self.processor = CLIPProcessor.from_pretrained(model_name)
        # 加载 CLIP 主模型并移动到目标设备上。
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        # 编码阶段只做推理，不需要训练模式。
        self.model.eval()
        # 显式冻结参数，避免被误加入训练图。
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        # CLIP 的文本和图像投影后维度一致，这里作为单视角 embedding 维度。
        self.goal_emb_dim = int(self.model.config.projection_dim)
        # 多视角图像 embedding 通过拼接形成最终图像特征维度。
        self.image_emb_dim = int(self.goal_emb_dim * self.num_views)
        # `state` 的维度依赖首次观测，初始化时先未知。
        self.state_dim: Optional[int] = None
        # 对重复目标文本做缓存，减少重复 CLIP 文本编码开销。
        self.goal_cache: Dict[str, np.ndarray] = {}

    def _decode_images(self, rgb_images: Sequence[bytes]) -> List[Image.Image]:
        # 把环境返回的图像字节流逐个解码成 PIL.Image。
        pil_images = []
        for image_bytes in rgb_images:
            # BytesIO 允许把 bytes 当成文件对象交给 PIL 读取。
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            pil_images.append(pil_image)
        return pil_images

    def encode_goal_texts(self, texts: Sequence[str]) -> np.ndarray:
        # `embeddings` 按输入顺序收集最终结果。
        embeddings = []
        # `uncached_texts` 收集当前 batch 中尚未缓存的文本。
        uncached_texts = []
        # 记录未缓存文本出现的位置，便于理解调试；当前实现里不直接使用。
        uncached_indices = []

        # 先扫描一遍文本，找出需要新编码的文本。
        for index, text in enumerate(texts):
            if text not in self.goal_cache:
                uncached_texts.append(text)
                uncached_indices.append(index)

        # 只有在存在未缓存文本时才调用 CLIP，避免无效推理。
        if uncached_texts:
            # 文本编码不需要梯度，使用 no_grad 降低显存和算力开销。
            with torch.no_grad():
                # processor 统一完成 padding/truncation，并输出 PyTorch tensor。
                inputs = self.processor(text=list(uncached_texts), return_tensors="pt", padding=True, truncation=True)
                # 把输入迁移到与模型一致的设备上。
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                # 调用 CLIP 文本塔得到文本特征。
                features = self.model.get_text_features(**inputs)
                # 对特征做 L2 归一化，使向量落在单位球面上，便于相似度计算。
                features = features / features.norm(dim=-1, keepdim=True)

            # 把新算出的文本特征放入缓存，供后续重复文本复用。
            for text, feature in zip(uncached_texts, features):
                self.goal_cache[text] = feature.detach().cpu().numpy().astype(np.float32)

        # 无论是否命中缓存，最终都按照原始输入顺序返回 embedding。
        for text in texts:
            embeddings.append(self.goal_cache[text])
        return np.stack(embeddings, axis=0).astype(np.float32)

    def encode_rgb_images(self, batch_rgb_images: Sequence[Sequence[bytes]]) -> np.ndarray:
        # 先把一个 batch 内所有视角图像拉平成单个列表，便于一次性送入 CLIP。
        flat_images = []
        for rgb_images in batch_rgb_images:
            # 若某个样本视角数不对，直接报错，避免后续 reshape 出现隐蔽错误。
            if len(rgb_images) != self.num_views:
                raise ValueError(f"Expected {self.num_views} views, got {len(rgb_images)}")
            # 逐样本解码，再把多个样本的图像拼成一个大列表。
            flat_images.extend(self._decode_images(rgb_images))

        # 图像编码同样只做推理，不参与梯度计算。
        with torch.no_grad():
            # processor 负责 resize、normalize、tensor 化等图像预处理。
            inputs = self.processor(images=flat_images, return_tensors="pt")
            # 将图像输入迁移到模型所在设备。
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            # 提取每张图片的 CLIP 图像特征。
            features = self.model.get_image_features(**inputs)
            # 同样做单位向量归一化。
            features = features / features.norm(dim=-1, keepdim=True)

        # 原始输出是 `(batch_size * num_views, goal_emb_dim)`。
        batch_size = len(batch_rgb_images)
        # 先还原成 `(batch_size, num_views, goal_emb_dim)` 的三维结构。
        features = features.view(batch_size, self.num_views, self.goal_emb_dim)
        # 再按视角拼接成单个长向量，供后续 MLP 直接处理。
        features = features.reshape(batch_size, self.image_emb_dim)
        return features.detach().cpu().numpy().astype(np.float32)

    def encode_observations(self, observations: Sequence[Dict]) -> Dict[str, np.ndarray]:
        # SB3 在某些边界场景下可能会传空 batch，这里返回形状合法的空数组。
        if len(observations) == 0:
            # 若此前未见过任何观测，则 state 维度暂时回退为 0。
            state_dim = int(self.state_dim or 0)
            return {
                "image_emb": np.empty((0, self.image_emb_dim), dtype=np.float32),
                "goal_emb": np.empty((0, self.goal_emb_dim), dtype=np.float32),
                # depth 默认按 `num_views * 9` 展平。
                "depth": np.empty((0, self.num_views * 9), dtype=np.float32),
                "state": np.empty((0, state_dim), dtype=np.float32),
            }

        # 从每个观测字典中抽取目标文本并批量编码。
        goal_emb = self.encode_goal_texts([obs["goal_text"] for obs in observations])
        # 从每个观测字典中抽取多视角 RGB 数据并批量编码。
        image_emb = self.encode_rgb_images([obs["rgb"] for obs in observations])
        # 深度特征直接转为 float32，并按样本维度堆叠。
        depth = np.stack([np.asarray(obs["depth"], dtype=np.float32).reshape(-1) for obs in observations], axis=0)
        # 状态特征同样整理为二维数组 `(batch_size, state_dim)`。
        state = np.stack([np.asarray(obs["state"], dtype=np.float32) for obs in observations], axis=0)
        # 记录状态维度，供空 batch 场景复用。
        self.state_dim = int(state.shape[1])

        # 返回一个与 observation_space 对齐的多输入字典。
        return {
            "image_emb": image_emb,
            "goal_emb": goal_emb,
            "depth": depth.astype(np.float32),
            "state": state.astype(np.float32),
        }
