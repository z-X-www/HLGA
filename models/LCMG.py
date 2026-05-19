import torch
import torch.nn as nn

class LiquidCrossModalGate(nn.Module):
    """
    [顶会级算子] 液态跨模态通道门控模块 (Liquid Cross-Modal Channel Gate)
    利用输入驱动的动态 EMA 替代静态 FiLM，实现通道级的时序平滑纠偏。
    """
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        
        # 1. 跨模态特征融合投影
        self.proj_v = nn.Linear(d_model, d_model)
        self.proj_t = nn.Linear(d_model, d_model)
        
        # 2. 液态门控生成器 (Dynamic Decay)
        self.liquid_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid() 
        )
        
        # 3. 动态缩放系数与平移系数
        self.film_scale = nn.Linear(d_model, d_model)
        self.film_shift = nn.Linear(d_model, d_model)

        # 4. 可视化接口缓存 (免去外部计算)
        self.saved_gamma = None

        # === 核心：零初始化，保证初始等效 ===
        nn.init.zeros_(self.film_scale.weight)
        nn.init.zeros_(self.film_scale.bias)
        nn.init.zeros_(self.film_shift.weight)
        nn.init.zeros_(self.film_shift.bias)

    def forward(self, visual_feat, text_global, T_len):
        """
        visual_feat: [HW, B*T, D]
        text_global: [B*T, D]
        T_len: int
        """
        HW, BT, D = visual_feat.shape
        B = BT // T_len
        
        # 1. 提取帧级宏观视觉语义
        v_pooled = visual_feat.mean(dim=0) # [B*T, D]
        
        # 2. 恢复时序维度
        v_seq = v_pooled.view(B, T_len, D)
        t_seq = text_global.view(B, T_len, D)

        # 3. 液态状态演进 (Dynamic EMA)
        h_t = torch.zeros(B, D, device=visual_feat.device) # h_0
        h_seq = []
        
        for t in range(T_len):
            v_t = v_seq[:, t, :]
            t_feat = t_seq[:, t, :] 
            
            # 生成联合状态 x_t
            x_t = self.proj_v(v_t) + self.proj_t(t_feat)
            
            # 计算动态时间常数 Delta_t
            delta_t = self.liquid_gate(torch.cat([x_t, h_t], dim=-1))
            
            # 状态演进
            h_t = (1.0 - delta_t) * h_t + delta_t * x_t 
            h_seq.append(h_t)
            
        h_seq = torch.stack(h_seq, dim=1) 
        
        # 4. 生成动态通道注意力
        h_flat = h_seq.view(BT, D)
        gamma = self.film_scale(h_flat).unsqueeze(0) # [1, B*T, D]
        beta = self.film_shift(h_flat).unsqueeze(0)  # [1, B*T, D]
        
        # [可视化缓存接口] 只在推理时保存，节省显存
        if not self.training:
            self.saved_gamma = gamma.detach().cpu()
        
        # 5. 执行物理降噪重标定
        modulated_visual = visual_feat * (1.0 + gamma) + beta
        
        return modulated_visual