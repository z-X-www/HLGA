import torch
import torch.nn as nn
from typing import Optional
from torch import Tensor

class TextGuidedSpatialAnchor(nn.Module):
    """
    HLGA (Hierarchical Language-Guided Adaptation) 中的早期干预模块。
    通过瓶颈结构进行低参数量的视觉-纯文本跨模态纠偏。
    """
    def __init__(self, d_model, reduction=4, dropout=0.1):
        super().__init__()
        d_reduced = d_model // reduction
        
        # 1. 降维投影 (瓶颈)
        self.v_proj = nn.Linear(d_model, d_reduced)
        self.t_proj = nn.Linear(d_model, d_reduced)
        
        # 2. 跨模态交叉注意力
        self.cross_attn = nn.MultiheadAttention(d_reduced, num_heads=4, dropout=dropout)
        
        # 3. 升维投影
        self.up_proj = nn.Linear(d_reduced, d_model)
        
        # ==========================================
        # 【核心物理机制】：Zero-Initialization
        # 保证初始状态下网络行为与预训练绝对等价，防止特征崩塌
        # ==========================================
        # nn.init.zeros_(self.up_proj.weight)
        # nn.init.zeros_(self.up_proj.bias)

        # 2. 新增一个初始化为 0 的可学习标量
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, visual_src, text_feat):
        """
        PyTorch 标准形状: [Sequence, Batch, Embedding]
        visual_src: [HW, B*T_slow, D]  (视觉特征)
        text_feat:  [L, B*T_slow, D]   (纯净文本特征，L通常为1或文本token数)
        """
        # 1. 映射到低秩语义空间
        v_down = self.v_proj(visual_src)     
        t_down = self.t_proj(text_feat)      
        
        # 2. 视觉向纯文本寻求对齐增量
        # Query = 视觉, Key & Value = 文本
        v_cross, _ = self.cross_attn(query=v_down, key=t_down, value=t_down)
        
        # 3. 映射回原空间，并以残差形式注入
        v_up = self.up_proj(v_cross)         
        return visual_src + self.alpha * v_up