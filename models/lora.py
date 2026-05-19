import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class LoRAMultiheadAttention(nn.Module):
    def __init__(self, original_mha, r=8, lora_alpha=16):
        super().__init__()
        # 1. 挂载原始的 MHA
        self.mha = original_mha
        embed_dim = original_mha.embed_dim

        # 2. 冻结原始 MHA 的所有参数
        for param in self.mha.parameters():
            param.requires_grad = False

        # 3. 初始化 LoRA 参数 (主流做法：只对 Query 和 Value 加 LoRA)
        self.r = r
        self.scaling = lora_alpha / r
        
        # Query 的低秩矩阵 A 和 B
        self.lora_A_q = nn.Parameter(torch.empty(r, embed_dim))
        self.lora_B_q = nn.Parameter(torch.empty(embed_dim, r))
        
        # Value 的低秩矩阵 A 和 B
        self.lora_A_v = nn.Parameter(torch.empty(r, embed_dim))
        self.lora_B_v = nn.Parameter(torch.empty(embed_dim, r))
        
        self.reset_parameters()

    def reset_parameters(self):
        # A 用 Kaiming 初始化，B 必须初始化为全 0
        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_q)
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_v)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None):
        # 获取原始冻结权重 (形状: [3 * embed_dim, embed_dim])
        original_weight = self.mha.in_proj_weight 
        
        # 计算 Q 和 V 的 LoRA 增量矩阵 (形状: [embed_dim, embed_dim])
        delta_q = (self.lora_B_q @ self.lora_A_q) * self.scaling
        delta_k = torch.zeros_like(delta_q) # Key 不加 LoRA，保持全 0
        delta_v = (self.lora_B_v @ self.lora_A_v) * self.scaling
        
        # 将增量矩阵拼接成与 original_weight 相同的形状
        delta_weight = torch.cat([delta_q, delta_k, delta_v], dim=0)
        
        # 动态组合新权重 (注意：这里是在计算图中临时相加，梯度会完美传导到 lora_A 和 lora_B)
        new_in_proj_weight = original_weight + delta_weight
        
        # 调用 PyTorch 底层的 multi_head_attention_forward 进行计算
        attn_output, attn_output_weights = F.multi_head_attention_forward(
            query, key, value,
            self.mha.embed_dim, self.mha.num_heads,
            new_in_proj_weight, self.mha.in_proj_bias,
            self.mha.bias_k, self.mha.bias_v, self.mha.add_zero_attn,
            self.mha.dropout, self.mha.out_proj.weight, self.mha.out_proj.bias,
            training=self.mha.training,
            key_padding_mask=key_padding_mask, need_weights=need_weights, 
            attn_mask=attn_mask
        )
        return attn_output, attn_output_weights