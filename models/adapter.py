import torch
import torch.nn as nn

# 1. 核心瓶颈结构
class BottleneckAdapter(nn.Module):
    def __init__(self, d_model, bottleneck_dim=64):
        super().__init__()
        self.down_proj = nn.Linear(d_model, bottleneck_dim)
        self.activation = nn.GELU() # 业界目前多用 GELU
        self.up_proj = nn.Linear(bottleneck_dim, d_model)
        
        # 【极其关键】升维层初始化为全 0，保证初始等效
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        # 串联操作: x -> down -> act -> up -> residual add
        return self.up_proj(self.activation(self.down_proj(x)))

# 2. 包装 MHA 的外壳
class AdapterMHAWrapper(nn.Module):
    def __init__(self, original_mha, bottleneck_dim=64):
        super().__init__()
        self.mha = original_mha
        # 冻结原始 MHA 权重
        for p in self.mha.parameters():
            p.requires_grad = False
            
        self.adapter = BottleneckAdapter(original_mha.embed_dim, bottleneck_dim)

    def forward(self, *args, **kwargs):
        # 先执行原生自注意力
        attn_output, attn_weights = self.mha(*args, **kwargs)
        # 将输出送入 Adapter 并加上残差
        adapted_output = attn_output + self.adapter(attn_output)
        return adapted_output, attn_weights

# 3. 包装 FFN (Linear2) 的外壳
class AdapterLinearWrapper(nn.Module):
    def __init__(self, original_linear, bottleneck_dim=64):
        super().__init__()
        self.linear = original_linear
        # 冻结原始 Linear 权重
        for p in self.linear.parameters():
            p.requires_grad = False
            
        self.adapter = BottleneckAdapter(original_linear.out_features, bottleneck_dim)

    def forward(self, x):
        # 先执行原生的 FFN 最后一层映射
        out = self.linear(x)
        # 将输出送入 Adapter 并加上残差
        return out + self.adapter(out)