from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)

from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast

import torch
import torch.nn as nn
import pdb
import time

class TransformerCrossAttentionBlock(nn.Module):
    """Transformer block with cross attention mechanism."""
    def __init__(self, hidden_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Self-attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        
        # Cross-attention (query from action tokens, key&value from VL embeddings)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # Feedforward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(hidden_dim)
        
    def forward(self, x, context, context_mask=None):
        """
        Args:
            x: action queries (batch_size, seq_len, hidden_dim)
            context: VL embeddings from Qwen VL (batch_size, context_len, hidden_dim)
            context_mask: attention mask for context (batch_size, context_len)
                         1 for valid tokens, 0 for padding tokens
        """
        # Self-attention with residual connection
        residual = x
        x = self.norm1(x)
        x_attn, _ = self.self_attn(x, x, x)
        x = residual + x_attn
        
        # Cross-attention with residual connection
        # 需要mask掉context中的padding tokens
        residual = x
        x = self.norm2(x)
        
        # 将mask转换为MultiheadAttention需要的格式
        # context_mask: (batch_size, context_len) -> key_padding_mask
        # key_padding_mask中True表示要mask掉的位置（padding）
        key_padding_mask = None
        if context_mask is not None:
            # 将1(valid)变为False，0(padding)变为True
            key_padding_mask = (context_mask == 0)
        
        x_cross, _ = self.cross_attn(x, context, context, key_padding_mask=key_padding_mask)
        x = residual + x_cross
        
        # Feedforward with residual connection
        residual = x
        x = self.norm3(x)
        x = residual + self.ffn(x)
        
        return x


class SimpleClassificationHead(nn.Module):
    """混合任务预测头：分类 + 回归（带归一化）
    
    直接对VL hidden states做加权平均，然后接MLP进行多任务预测：
    - Task 1: Action Type (分类) - 停止/前进/左转/右转
    - Task 2: Distance (回归) - 预测距离，归一化到[0,1]
    - Task 3: Angle (回归) - 预测角度，归一化到[0,1]
    
    优势：
    - 保留数值的连续性和顺序关系
    - 归一化使训练更稳定
    - 预测误差大小合理反映在loss中
    
    归一化方案：
    - Distance: 25-75cm → [0, 1]，即 (x - 25) / 50
    - Angle: 15-45度 → [0, 1]，即 (x - 15) / 30
    """
    # 归一化参数
    DISTANCE_MIN = 25.0  # cm
    DISTANCE_MAX = 75.0  # cm
    ANGLE_MIN = 15.0     # 度
    ANGLE_MAX = 45.0     # 度
    
    def __init__(
        self,
        vl_hidden_dim,  # Qwen VL的hidden dimension
        hidden_dim=512,  # MLP的hidden dimension
        dropout=0.1,
    ):
        super().__init__()
        self.vl_hidden_dim = vl_hidden_dim
        self.hidden_dim = hidden_dim
        
        # 简单的MLP：提取共享特征
        self.feature_extractor = nn.Sequential(
            nn.LayerNorm(vl_hidden_dim),
            nn.Linear(vl_hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # 三个独立的任务头
        # Task 1: 动作类型 (分类: 停止/前进/左转/右转)
        self.action_type_head = nn.Linear(hidden_dim, 4)
        
        # Task 2: 距离预测 (回归: 输出归一化的距离值 [0, 1])
        # 输出会经过sigmoid确保在[0,1]范围，对应实际距离[25, 75]cm
        self.distance_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # 确保输出在[0, 1]
        )
        
        # Task 3: 角度预测 (回归: 输出归一化的角度值 [0, 1])
        # 输出会经过sigmoid确保在[0,1]范围，对应实际角度[15, 45]度
        self.angle_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # 确保输出在[0, 1]
        )
        
        # 🔧 改进初始化：确保训练初期数值稳定
        self._init_weights()
    
    def _init_weights(self):
        """初始化分类head和回归head的权重"""
        # 初始化feature extractor (MLP)
        for module in self.feature_extractor:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # 初始化action type分类头
        nn.init.normal_(self.action_type_head.weight, mean=0.0, std=0.02)
        if self.action_type_head.bias is not None:
            nn.init.zeros_(self.action_type_head.bias)
        
        # 初始化回归头 (distance和angle)
        # 因为使用了Sigmoid输出，bias初始化为0（sigmoid(0)=0.5，对应归一化后的中间值）
        for head in [self.distance_head, self.angle_head]:
            for module in head:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    @staticmethod
    def normalize_distance(distance):
        """将距离(cm)归一化到[0, 1]"""
        return (distance - SimpleClassificationHead.DISTANCE_MIN) / \
               (SimpleClassificationHead.DISTANCE_MAX - SimpleClassificationHead.DISTANCE_MIN)
    
    @staticmethod
    def denormalize_distance(normalized_distance):
        """将归一化的距离[0, 1]还原到cm"""
        return normalized_distance * (SimpleClassificationHead.DISTANCE_MAX - SimpleClassificationHead.DISTANCE_MIN) + \
               SimpleClassificationHead.DISTANCE_MIN
    
    @staticmethod
    def normalize_angle(angle):
        """将角度(度)归一化到[0, 1]"""
        return (angle - SimpleClassificationHead.ANGLE_MIN) / \
               (SimpleClassificationHead.ANGLE_MAX - SimpleClassificationHead.ANGLE_MIN)
    
    @staticmethod
    def denormalize_angle(normalized_angle):
        """将归一化的角度[0, 1]还原到度"""
        return normalized_angle * (SimpleClassificationHead.ANGLE_MAX - SimpleClassificationHead.ANGLE_MIN) + \
               SimpleClassificationHead.ANGLE_MIN
    
    def forward(self, vl_hidden_states, attention_mask=None):
        """
        Args:
            vl_hidden_states: hidden states from Qwen VL model
                - shape: (batch_size, seq_len, vl_hidden_dim)
            attention_mask: attention mask for vl_hidden_states
                - shape: (batch_size, seq_len)
                - 1 for valid tokens, 0 for padding tokens
        Returns:
            返回dict: {
                'action_type': (batch_size, 4),  # 动作类型logits (停止/前进/左转/右转)
                'distance': (batch_size, 1),     # 归一化的距离值 [0, 1]
                'angle': (batch_size, 1)         # 归一化的角度值 [0, 1]
            }
        """
        # 🔧 Masked Average Pooling: 对有效tokens做平均
        if attention_mask is not None:
            # attention_mask: (batch_size, seq_len) -> (batch_size, seq_len, 1)
            # 确保 mask 的 dtype 和 vl_hidden_states 一致
            mask_expanded = attention_mask.unsqueeze(-1).to(vl_hidden_states.dtype)
            
            # 只对有效tokens求和
            sum_hidden = (vl_hidden_states * mask_expanded).sum(dim=1)  # (batch_size, vl_hidden_dim)
            
            # 计算有效tokens数量，避免除0
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)  # (batch_size, 1)
            
            # 平均池化
            pooled_output = sum_hidden / sum_mask  # (batch_size, vl_hidden_dim)
        else:
            # 如果没有mask，直接平均所有tokens
            pooled_output = vl_hidden_states.mean(dim=1)  # (batch_size, vl_hidden_dim)
        
        # 通过MLP提取特征
        features = self.feature_extractor(pooled_output)  # (batch_size, hidden_dim)
        
        # 多任务学习：1个分类 + 2个回归
        return {
            'action_type': self.action_type_head(features),  # (batch_size, 4)
            'distance': self.distance_head(features),        # (batch_size, 1)
            'angle': self.angle_head(features)               # (batch_size, 1)
        }

class Qwen3VLForConditionalGenerationAction(Qwen3VLForConditionalGeneration):
    """
    动作标签映射（混合任务学习：分类 + 回归）:
    - 类别0: 停止 -> action_type=0
    - 类别1-3: 前进(25/50/75cm) -> action_type=1, distance=25/50/75 (回归)
    - 类别4-6: 左转(15/30/45度) -> action_type=2, angle=15/30/45 (回归)
    - 类别7-9: 右转(15/30/45度) -> action_type=3, angle=15/30/45 (回归)
    """
    def __init__(self, config, hidden_dim=512, dropout=0.1):
        super().__init__(config)
        # 使用config中的hidden_size作为VL embeddings的维度
        # config.hidden_size 对应LLM最后一层的hidden dimension
        vl_hidden_size = config.text_config.hidden_size
        
        # 使用混合任务预测头：masked average pooling + MLP（1分类 + 2回归）
        self.classification_head = SimpleClassificationHead(
            vl_hidden_dim=vl_hidden_size,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        # 🚀 标记：用于控制是否使用编译优化（推理时才编译）
        self._compiled_head = None
        self._is_compiled = False
        
        # 损失函数
        self.classification_loss_fct = nn.CrossEntropyLoss()  # 用于action_type分类
        self.regression_loss_fct = nn.L1Loss(reduction='none')  # 用于distance和angle回归
        
        # 🔧 重要：post_init 会在模型加载后自动调用，确保所有参数 dtype 一致
        self.post_init()
    
    def enable_inference_optimization(self, mode='reduce-overhead'):
        """
        🚀 推理优化：编译 classification head 以加速推理
        
        Args:
            mode: torch.compile 模式
                - 'default': 平衡编译时间和运行时性能
                - 'reduce-overhead': 减少 Python 开销（推荐）
                - 'max-autotune': 最大化性能（编译时间长）
        
        使用示例:
            # 加载模型后，推理前调用
            model = Qwen3VLForConditionalGenerationAction.from_pretrained(...)
            model.enable_inference_optimization()  # 🚀 启用推理加速
            model.eval()
            with torch.no_grad():
                outputs = model(...)
        """
        if not hasattr(torch, 'compile'):
            print("⚠️  torch.compile 不可用（需要 PyTorch 2.0+），跳过优化")
            return
        
        if self._is_compiled:
            print("✅ Classification head 已经编译过，跳过")
            return
        
        print(f"🚀 正在编译 classification head (mode={mode})...")
        print("   首次推理会触发编译，可能需要 10-30 秒")
        
        # 编译 classification head
        self._compiled_head = torch.compile(
            self.classification_head,
            mode=mode,
            fullgraph=True,  # 尝试编译整个图
        )
        self._is_compiled = True
        print("✅ 编译完成！后续推理将自动使用优化版本")
    
    def disable_inference_optimization(self):
        """禁用推理优化，恢复到原始模型"""
        if self._is_compiled:
            print("🔄 禁用 classification head 编译优化")
            self._compiled_head = None
            self._is_compiled = False
    
    def action_predict(self, input_ids=None, attention_mask=None, pixel_values=None, 
                      pixel_values_videos=None, image_grid_thw=None, video_grid_thw=None, 
                      return_logits=False, **kwargs):
        """
        🎯 动作预测函数：返回解析后的动作预测结果
        
        Args:
            input_ids: 输入token ids
            attention_mask: attention mask
            pixel_values: 图像输入
            pixel_values_videos: 视频输入
            image_grid_thw: 图像网格参数
            video_grid_thw: 视频网格参数
            return_logits: 是否返回原始logits（用于调试）
            **kwargs: 其他参数传递给forward
        
        Returns:
            dict包含：
            {
                'action_type': int (0-3),              # 动作类型编码
                'action_name': str,                    # 动作名称：'停止'/'前进'/'左转'/'右转'
                'distance': float or None,             # 预测距离(cm)，仅前进动作有效
                'angle': float or None,                # 预测角度(度)，仅转向动作有效
                'action_description': str,             # 完整描述，如 "前进 52.3cm"
                'confidence': float,                   # 动作类型的置信度 [0, 1]
                'raw_outputs': dict (可选)             # 如果return_logits=True，包含原始输出
            }
        
        使用示例:
            model.eval()
            with torch.no_grad():
                result = model.action_predict(**inputs)
                print(f"预测动作: {result['action_description']}")
                print(f"置信度: {result['confidence']:.2%}")
        """
        
        with torch.no_grad():
            # 直接调用llm（父类的forward）获取输出
            st_time = time.time()
            outputs = super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                labels=None,  # 推理时不需要labels
                output_hidden_states=True,
                return_dict=True,
                **kwargs
            )
            ed_time = time.time()
            print(f"LLM Time taken: {ed_time - st_time} seconds")
            # 获取最后一层hidden states并通过classification head
            last_hidden_state = outputs.hidden_states[-1]
            
            # 使用优化版本（如果已启用）
            st_time = time.time()
            if self._is_compiled:
                model_output = self._compiled_head(last_hidden_state, attention_mask=attention_mask)
            else:
                model_output = self.classification_head(last_hidden_state, attention_mask=attention_mask)
            ed_time = time.time()
            print(f"Classification Head Time taken: {ed_time - st_time} seconds")
        
        # 解析预测结果
        # 1. Action Type (取最大概率的类别)
        action_type_logits = model_output['action_type']  # (batch_size, 4)
        action_type_probs = torch.softmax(action_type_logits, dim=-1)  # (batch_size, 4)
        action_type = action_type_logits.argmax(dim=-1)  # (batch_size,)
        confidence = action_type_probs.max(dim=-1).values  # (batch_size,)
        
        # 2. Distance (归一化 -> 实际距离cm)
        pred_distance_norm = model_output['distance'].squeeze(-1)  # (batch_size,)
        pred_distance_cm = self.classification_head.denormalize_distance(pred_distance_norm)
        
        # 3. Angle (归一化 -> 实际角度度)
        pred_angle_norm = model_output['angle'].squeeze(-1)  # (batch_size,)
        pred_angle_deg = self.classification_head.denormalize_angle(pred_angle_norm)
        
        # 动作类型映射
        action_names = {
            0: '停止',
            1: '前进',
            2: '左转',
            3: '右转'
        }
        
        # 构建返回结果（支持batch）
        batch_size = action_type.shape[0]
        results = []
        
        for i in range(batch_size):
            action_type_i = action_type[i].item()
            action_name = action_names[action_type_i]
            confidence_i = confidence[i].item()
            
            # 根据动作类型决定有效的参数
            if action_type_i == 0:
                # 停止
                distance = None
                angle = None
                description = "停止"
            elif action_type_i == 1:
                # 前进
                distance = pred_distance_cm[i].item()
                angle = None
                description = f"前进 {distance:.1f}cm"
            elif action_type_i == 2:
                # 左转
                distance = None
                angle = pred_angle_deg[i].item()
                description = f"左转 {angle:.1f}°"
            elif action_type_i == 3:
                # 右转
                distance = None
                angle = pred_angle_deg[i].item()
                description = f"右转 {angle:.1f}°"
            else:
                distance = None
                angle = None
                description = "未知动作"
            
            result = {
                'action_type': action_type_i,
                'action_name': action_name,
                'distance': distance,
                'angle': angle,
                'action_description': description,
                'confidence': confidence_i
            }
            
            # 可选：返回原始logits（用于调试）
            if return_logits:
                result['raw_outputs'] = {
                    'action_type_logits': action_type_logits[i].cpu().numpy(),
                    'action_type_probs': action_type_probs[i].cpu().numpy(),
                    'distance_normalized': pred_distance_norm[i].item(),
                    'distance_cm': pred_distance_cm[i].item(),
                    'angle_normalized': pred_angle_norm[i].item(),
                    'angle_deg': pred_angle_deg[i].item()
                }
            
            results.append(result)
        
        # 如果batch_size=1，直接返回单个结果（更方便）
        if batch_size == 1:
            return results[0]
        else:
            return results
    
    @staticmethod
    def convert_labels_to_multitask(labels):
        """
        将10类标签转换为多任务标签 (1个分类 + 2个回归，回归值已归一化)
        Args:
            labels: (batch_size,) 取值0-9
        Returns:
            action_type_labels: (batch_size,) 取值0-3，用于分类
            distance_labels: (batch_size,) 归一化的距离值[0,1]，非前进动作时为nan
            angle_labels: (batch_size,) 归一化的角度值[0,1]，非转向动作时为nan
            distance_mask: (batch_size,) bool，True表示该样本需要计算distance loss
            angle_mask: (batch_size,) bool，True表示该样本需要计算angle loss
        """
        batch_size = labels.shape[0]
        device = labels.device
        
        # 分类标签
        action_type_labels = torch.zeros(batch_size, dtype=torch.long, device=device)
        
        # 回归标签 (float类型，归一化到[0, 1])
        distance_labels = torch.full((batch_size,), float('nan'), dtype=torch.float32, device=device)
        angle_labels = torch.full((batch_size,), float('nan'), dtype=torch.float32, device=device)
        
        # mask标记哪些样本需要计算对应的loss
        distance_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        angle_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        # 距离映射: 类别 -> 实际距离(cm) -> 归一化
        distance_map = {
            1: SimpleClassificationHead.normalize_distance(25.0),  # 0.0
            2: SimpleClassificationHead.normalize_distance(50.0),  # 0.5
            3: SimpleClassificationHead.normalize_distance(75.0)   # 1.0
        }
        
        # 角度映射: 类别 -> 实际角度(度) -> 归一化
        angle_map = {
            4: SimpleClassificationHead.normalize_angle(15.0),  # 0.0
            5: SimpleClassificationHead.normalize_angle(30.0),  # 0.5
            6: SimpleClassificationHead.normalize_angle(45.0),  # 1.0
            7: SimpleClassificationHead.normalize_angle(15.0),  # 0.0
            8: SimpleClassificationHead.normalize_angle(30.0),  # 0.5
            9: SimpleClassificationHead.normalize_angle(45.0)   # 1.0
        }
        
        for i in range(batch_size):
            label = labels[i].item()
            if label == 0:
                # 停止
                action_type_labels[i] = 0
            elif 1 <= label <= 3:
                # 前进
                action_type_labels[i] = 1
                distance_labels[i] = distance_map[label]
                distance_mask[i] = True
            elif 4 <= label <= 6:
                # 左转
                action_type_labels[i] = 2
                angle_labels[i] = angle_map[label]
                angle_mask[i] = True
            elif 7 <= label <= 9:
                # 右转
                action_type_labels[i] = 3
                angle_labels[i] = angle_map[label]
                angle_mask[i] = True
        
        return action_type_labels, distance_labels, angle_labels, distance_mask, angle_mask
    
    # 类别统计（用于检查数据分布）
    _label_stats = None
    _step_count = 0
    
    @classmethod
    def update_label_stats(cls, labels):
        """统计标签分布"""
        if cls._label_stats is None:
            cls._label_stats = torch.zeros(10, dtype=torch.long)
        
        for label in labels:
            if 0 <= label < 10:
                cls._label_stats[label] += 1
        
        cls._step_count += 1
        
        # 每100步打印一次统计
        if cls._step_count % 100 == 0:
            total = cls._label_stats.sum().item()
            if total > 0:
                print("\n" + "="*80)
                print("📊 训练数据标签分布统计 (累计):")
                labels_name = ["停止", "前进25cm", "前进50cm", "前进75cm", 
                              "左转15°", "左转30°", "左转45°",
                              "右转15°", "右转30°", "右转45°"]
                for i in range(10):
                    count = cls._label_stats[i].item()
                    pct = 100.0 * count / total if total > 0 else 0
                    print(f"  类别{i} ({labels_name[i]:8s}): {count:6d} 次 ({pct:5.2f}%)")
                print(f"  总计: {total} 次")
                print("="*80 + "\n")

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, 
                inputs_embeds=None, labels=None, pixel_values=None, pixel_values_videos=None, 
                image_grid_thw=None, video_grid_thw=None, cache_position=None, logits_to_keep=None, 
                output_hidden_states=True, return_dict=True, **kwargs):
        """
        Args:
            labels: 分类标签，shape: (batch_size,)，取值范围 [0, num_classes-1]
            其他参数同 Qwen3VLForConditionalGeneration
        
        Returns:
            如果return_dict=True，返回类似Qwen3VL的输出格式，但logits是分类logits
            包含：loss (如果提供labels), logits, past_key_values, hidden_states等
        """
        # 确保output_hidden_states=True以获取最后一层的hidden states
        # 注意：这里不传入labels给parent的forward，因为我们要用自己的分类loss
        # st_time = time.time()
        outputs = super().forward(
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            position_ids=position_ids, 
            past_key_values=past_key_values, 
            inputs_embeds=inputs_embeds, 
            labels=None,  # 不使用语言模型的loss
            pixel_values=pixel_values, 
            pixel_values_videos=pixel_values_videos, 
            image_grid_thw=image_grid_thw, 
            video_grid_thw=video_grid_thw, 
            cache_position=cache_position, 
            logits_to_keep=logits_to_keep,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs
        )
        # ed_time = time.time()
        # print(f"LLM Time taken: {ed_time - st_time} seconds")
        
        # 使用最后一层的hidden states作为输入
        # outputs.hidden_states是一个tuple，包含所有层的hidden states
        # outputs.hidden_states[-1]是最后一层的hidden state，shape: (batch_size, seq_len, hidden_size)
        last_hidden_state = outputs.hidden_states[-1]

        # pdb.set_trace()
        
        # 通过classification head预测类别，传入attention_mask避免关注padding tokens
        # 🚀 推理时使用编译版本（如果已启用），训练时使用原始版本
        # st_time = time.time()
        if self._is_compiled and not self.training:
            # 推理模式 + 已编译 -> 使用优化版本
            model_output = self._compiled_head(last_hidden_state, attention_mask=attention_mask)
        else:
            # 训练模式 或 未编译 -> 使用原始版本
            model_output = self.classification_head(last_hidden_state, attention_mask=attention_mask)
        # ed_time = time.time()
        # print(f"Classification Head Time taken: {ed_time - st_time} seconds")
        
        # 计算loss（如果提供了labels）
        loss = None
        if labels is not None:
            # 统计标签分布（用于检查数据平衡性）
            if self.training:
                self.update_label_stats(labels)
            
            # 混合任务学习：1个分类 + 2个回归
            action_type_labels, distance_labels, angle_labels, distance_mask, angle_mask = \
                self.convert_labels_to_multitask(labels)
            
            # Task 1: 动作类型分类 (CrossEntropyLoss)
            loss_action_type = self.classification_loss_fct(
                model_output['action_type'], 
                action_type_labels
            )
            
            # Task 2: 距离回归 (L1 Loss，只对前进动作计算)
            # model_output['distance']: (batch_size, 1)
            # distance_labels: (batch_size,) 包含nan
            pred_distance = model_output['distance'].squeeze(-1)  # (batch_size,)
            
            if distance_mask.any():
                # 🔧 关键：只选择有效样本，避免nan传播
                pred_distance_valid = pred_distance[distance_mask]  # (num_valid,)
                distance_labels_valid = distance_labels[distance_mask]  # (num_valid,)
                # 使用mean而不是sum/count，更简洁
                loss_distance = self.regression_loss_fct(pred_distance_valid, distance_labels_valid).mean()
            else:
                # 如果batch中没有前进动作，loss为0
                loss_distance = torch.tensor(0.0, device=pred_distance.device, dtype=pred_distance.dtype)
            
            # Task 3: 角度回归 (L1 Loss，只对转向动作计算)
            # model_output['angle']: (batch_size, 1)
            # angle_labels: (batch_size,) 包含nan
            pred_angle = model_output['angle'].squeeze(-1)  # (batch_size,)
            
            if angle_mask.any():
                # 🔧 关键：只选择有效样本，避免nan传播
                pred_angle_valid = pred_angle[angle_mask]  # (num_valid,)
                angle_labels_valid = angle_labels[angle_mask]  # (num_valid,)
                # 使用mean而不是sum/count，更简洁
                loss_angle = self.regression_loss_fct(pred_angle_valid, angle_labels_valid).mean()
            else:
                # 如果batch中没有转向动作，loss为0
                loss_angle = torch.tensor(0.0, device=pred_angle.device, dtype=pred_angle.dtype)
            
            # 加权求和：action_type权重最大(主任务)，distance和angle权重相同(辅助任务)
            # 可以根据实际情况调整权重
            loss = loss_action_type + 0.5 * loss_distance + 0.5 * loss_angle
            
            # 🔍 详细诊断信息
            should_print = self.training
            if torch.distributed.is_initialized():
                should_print = should_print and torch.distributed.get_rank() == 0
            
            if should_print:
                # 预测结果
                pred_action_types = model_output['action_type'].argmax(dim=-1)
                
                # 反归一化用于显示（更直观）
                pred_distance_denorm = self.classification_head.denormalize_distance(pred_distance)
                distance_labels_denorm = self.classification_head.denormalize_distance(distance_labels)
                pred_angle_denorm = self.classification_head.denormalize_angle(pred_angle)
                angle_labels_denorm = self.classification_head.denormalize_angle(angle_labels)
                
                print("\n" + "="*80)
                print("🔍 混合任务模型输出诊断:")
                print(f"  📊 Loss分解:")
                print(f"     - Action Type Loss (分类): {loss_action_type.item():.4f}")
                print(f"     - Distance Loss (L1回归): {loss_distance.item():.4f}")
                print(f"     - Angle Loss (L1回归): {loss_angle.item():.4f}")
                print(f"     - Total Loss: {loss.item():.4f}")
                print(f"  📊 Action Type (停止/前进/左转/右转):")
                print(f"     - Logits std: {model_output['action_type'].std().item():.4f}")
                print(f"     - Predicted: {pred_action_types.tolist()}")
                print(f"     - True: {action_type_labels.tolist()}")
                print(f"  📊 Distance (cm) - 回归任务 [归一化训练,显示原始值]:")
                if distance_mask.any():
                    print(f"     - Predicted (归一化): {pred_distance[distance_mask].tolist()}")
                    print(f"     - Predicted (cm): {pred_distance_denorm[distance_mask].tolist()}")
                    print(f"     - True (归一化): {distance_labels[distance_mask].tolist()}")
                    print(f"     - True (cm): {distance_labels_denorm[distance_mask].tolist()}")
                else:
                    print(f"     - N/A (本batch无前进动作)")
                print(f"     - 有效样本数: {distance_mask.sum().item()}/{len(distance_mask)}")
                print(f"  📊 Angle (度) - 回归任务 [归一化训练,显示原始值]:")
                if angle_mask.any():
                    print(f"     - Predicted (归一化): {pred_angle[angle_mask].tolist()}")
                    print(f"     - Predicted (度): {pred_angle_denorm[angle_mask].tolist()}")
                    print(f"     - True (归一化): {angle_labels[angle_mask].tolist()}")
                    print(f"     - True (度): {angle_labels_denorm[angle_mask].tolist()}")
                else:
                    print(f"     - N/A (本batch无转向动作)")
                print(f"     - 有效样本数: {angle_mask.sum().item()}/{len(angle_mask)}")
                print(f"  📊 Original labels (0-9): {labels.tolist()}")
                print("="*80 + "\n")
            
            # 返回action_type的logits作为主logits（用于兼容性）
            logits = model_output['action_type']
        else:
            # 没有labels时，返回action_type的logits
            logits = model_output['action_type']

        return Qwen3VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,  # 分类logits替换原来的语言模型logits
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )