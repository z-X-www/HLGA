import os
import json
import cv2
import torch
import numpy as np
import ffmpeg
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
import cv2
from io import BytesIO

# =========================================================================
# 1. 基础工具：在图片下方添加文字
# =========================================================================
def add_caption_to_image(img, caption, font_scale=0.8, thickness=2):
    """
    在图片下方增加白色区域并写入 Caption
    """
    h, w, _ = img.shape
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # 计算文字大小
    text_size, baseline = cv2.getTextSize(caption, font, font_scale, thickness)
    text_w, text_h = text_size
    
    # 简单的自适应字体大小：如果文字太宽，缩小字体
    if text_w > w:
        font_scale = font_scale * (w / (text_w + 20))
        text_size, baseline = cv2.getTextSize(caption, font, font_scale, thickness)
        text_w, text_h = text_size

    # 底部增加的高度 (文字高度 + 上下留白)
    padding_h = text_h + 30 
    
    # 扩展画布
    img_with_footer = cv2.copyMakeBorder(
        img, 0, padding_h, 0, 0, 
        cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    
    # 计算文字居中位置
    text_x = int((w - text_w) / 2)
    text_y = int(h + 10 + text_h) 
    
    cv2.putText(
        img_with_footer, caption, (text_x, text_y), 
        font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA
    )
    
    return img_with_footer

# =========================================================================
# 2. 核心算法 A：反向空间映射 (处理 Resize->Crop->Resize) 用于热力图
# =========================================================================
def reverse_map_heatmap(heatmap, trans_history, original_size, normalize=True):
    current_heatmap = heatmap.unsqueeze(0).unsqueeze(0).float()
    
    for op in reversed(trans_history):
        op_type = op['type']
        if op_type == 'crop':
            top, left, h_crop, w_crop = op['params']
            h_canvas, w_canvas = op['input_size'] 
            
            current_heatmap = F.interpolate(
                current_heatmap, size=(h_crop, w_crop), mode='bilinear', align_corners=False
            )
            padded_heatmap = torch.zeros((1, 1, h_canvas, w_canvas), device=heatmap.device)
            padded_heatmap[:, :, top : top + h_crop, left : left + w_crop] = current_heatmap
            current_heatmap = padded_heatmap

    final_h, final_w = original_size
    result = F.interpolate(current_heatmap, size=(final_h, final_w), mode='bilinear', align_corners=False)
   
    result = result.squeeze()
    if normalize:
        result = (result - result.min()) / (result.max() - result.min() + 1e-8)
    else:
        result = torch.clamp(result, min=0.0, max=1.0)
        
    return result

# =========================================================================
# [新增] 核心算法 B：单点坐标反向映射 (用于 Top-1 Index 靶心定位)
# =========================================================================
def map_point_to_original(idx, feat_w, feat_h, trans_history, orig_w, orig_h):
    """
    将特征图上的 1 维索引映射回原始视频的绝对 (x, y) 坐标
    """
    # 1. 计算特征图上的 2D 坐标 (取网格中心点)
    x_feat = (idx % feat_w) + 0.5
    y_feat = (idx // feat_w) + 0.5
    
    # 转为 0~1 的相对坐标
    rel_x = x_feat / feat_w
    rel_y = y_feat / feat_h

    # 2. 倒序穿过 Transform History
    for op in reversed(trans_history):
        if op['type'] == 'crop':
            top, left, h_crop, w_crop = op['params']
            h_canvas, w_canvas = op['input_size']

            # 映射到 Crop 视窗尺寸
            x_crop = rel_x * w_crop
            y_crop = rel_y * h_crop

            # 加上 offset，映射到 Crop 发生时的 Canvas
            x_canvas = x_crop + left
            y_canvas = y_crop + top

            # 更新相对坐标供下一步使用
            rel_x = x_canvas / w_canvas
            rel_y = y_canvas / h_canvas

    # 3. 缩放到原始视频分辨率
    final_x = int(rel_x * orig_w)
    final_y = int(rel_y * orig_h)
    
    return final_x, final_y

# =========================================================================
# 3. 数据加载：读取原始视频帧
# =========================================================================
def load_frames_from_source(video_info, frame_ids, root_path):
    # (保持原有逻辑不变，此处省略详细注释以保持代码清爽)
    vid_path = os.path.join(root_path, video_info["video_path"])
    w, h = video_info["width"], video_info["height"]
    images_list = []
    
    if os.path.isdir(vid_path):
        for fid in frame_ids:
            frame_path = os.path.join(vid_path, f"{fid:03d}.jpg")
            if os.path.exists(frame_path):
                img = cv2.imread(frame_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    if img.shape[:2] != (h, w): img = cv2.resize(img, (w, h))
                    images_list.append(img)
                else: images_list.append(np.zeros((h, w, 3), dtype=np.uint8))
            else: images_list.append(np.zeros((h, w, 3), dtype=np.uint8))
        return np.stack(images_list, axis=0)
    else:
        cap = cv2.VideoCapture(vid_path)
        if not cap.isOpened(): return np.zeros((len(frame_ids), h, w, 3), dtype=np.uint8)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for fid in frame_ids:
            if fid >= total_frames:
                images_list.append(np.zeros((h, w, 3), dtype=np.uint8))
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if frame.shape[:2] != (h, w): frame = cv2.resize(frame, (w, h))
                images_list.append(frame)
            else: images_list.append(np.zeros((h, w, 3), dtype=np.uint8))
        cap.release()
        return np.stack(images_list, axis=0)
def draw_gamma_signal(gamma_vec, caption_text, top_k=5):
    """
    绘制 256 维 Gamma 向量，颜色随数值渐变，并标注 Top-K 极值。
    """
    # 将画布调宽一点以容纳 256 个柱子
    plt.figure(figsize=(16, 5))
    
    # =======================================================
    # 1. 渐变颜色映射 (Diverging Colormap)
    # =======================================================
    # 找到绝对值的最大边界，保证 0 永远在颜色带的正中间 (白色/浅色)
    max_abs = max(abs(gamma_vec.max()), abs(gamma_vec.min())) + 1e-8
    norm = Normalize(vmin=-max_abs, vmax=max_abs)
    
    # 使用 coolwarm (冷暖色) 渐变：极小值深蓝，0附近发白，极大值深红
    cmap = plt.get_cmap('coolwarm')
    colors = cmap(norm(gamma_vec))
    
    # 绘制柱状图
    bars = plt.bar(range(len(gamma_vec)), gamma_vec, color=colors, alpha=0.9, width=0.8)
    plt.axhline(0, color='black', linewidth=1)
    
    # =======================================================
    # 2. 智能数值标注 (仅高亮 Top-K)
    # =======================================================
    # 提取最大的 top_k 个通道和最小的 top_k 个通道的索引
    top_pos_indices = np.argsort(gamma_vec)[-top_k:]
    top_neg_indices = np.argsort(gamma_vec)[:top_k]
    
    # 标注正极值 (红字，标在柱子上方)
    for idx in top_pos_indices:
        val = gamma_vec[idx]
        plt.text(idx, val + (max_abs * 0.02), f'{val:.2f}', 
                 ha='center', va='bottom', fontsize=9, color='darkred', rotation=90)
        
    # 标注负极值 (蓝字，标在柱子下方)
    for idx in top_neg_indices:
        val = gamma_vec[idx]
        plt.text(idx, val - (max_abs * 0.02), f'{val:.2f}', 
                 ha='center', va='top', fontsize=9, color='darkblue', rotation=90)

    # =======================================================
    # 3. 完善图表信息并转换为 OpenCV 图像
    # =======================================================
    plt.title(f"FiLM Gamma Modulation Weights\nText: {caption_text}", fontsize=14)
    plt.xlabel("Channel Index (0-255)", fontsize=12)
    plt.ylabel("Gamma Value (Intensity)", fontsize=12)
    
    # 增加颜色条 (Colorbar) 方便读图
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, pad=0.01, aspect=40, label="Modulation Strength")
    
    plt.margins(x=0.01) # 减少左右留白
    plt.tight_layout()
    
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=150) # 提高一点分辨率保证字迹清晰
    plt.close()
    
    buf.seek(0)
    img_arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    return cv2.imdecode(img_arr, 1)

# =========================================================================
# 4. 主接口函数
# =========================================================================
def visualize_tube_comparison(
    target_video_id,       
    feat_input,            
    feat_output,
    film_gamma,           
    frame_ids,             
    caption_text,          
    video_root,            
    ann_file_path,         
    orig_size,             
    targets,               
    save_dir               
):
    base_vid_dir = os.path.join(save_dir, str(target_video_id))
    dir_in = os.path.join(base_vid_dir, "encoder_RAW")
    os.makedirs(dir_in, exist_ok=True)
    dir_out = os.path.join(base_vid_dir, "encoder_out")
    os.makedirs(dir_out, exist_ok=True)
    dir_modulated = os.path.join(base_vid_dir, "film_modulated")
    dir_channels = os.path.join(base_vid_dir, "channel_analysis")
    os.makedirs(dir_modulated, exist_ok=True)
    os.makedirs(dir_channels, exist_ok=True)
    

        
    print(f"\n[VIS] Processing Video ID: {target_video_id}")

    with open(ann_file_path, 'r') as f:
        annotations = json.load(f)
    video_info = next((v for v in annotations if str(v.get("video_id")) == str(target_video_id)), None)
    if not video_info: return

    original_frames = load_frames_from_source(video_info, frame_ids, video_root)
    
    trans_history = targets[0].get("trans_history", [])
    if hasattr(trans_history, "data"): trans_history = trans_history.data

    # def process_feats(features):
    #     f = features.permute(2, 0, 1, 3).detach().cpu()
    #     return torch.mean(f, dim=-1)
    def process_feats(features):
        f = features.permute(2, 0, 1, 3).detach().cpu()
        # 【修改】使用 L2 范数计算特征向量的绝对能量，而不是算均值
        return torch.norm(f, p=2, dim=-1)
    map_in = process_feats(feat_input)
    map_out = process_feats(feat_output)
    num_frames = min(len(original_frames), map_out.shape[0])

    # 提取 Gamma (假设取第0帧对应的文本Gamma)
    gamma_img = None
    if film_gamma is not None:
        gamma_vec = film_gamma[0].view(-1).numpy() # (256,)
        gamma_img = draw_gamma_signal(gamma_vec, caption_text)
        cv2.imwrite(os.path.join(dir_channels, "gamma_distribution.jpg"), gamma_img)

    # --- 6. 逐帧绘制 ---
    for i in range(num_frames):
        curr_img_rgb = original_frames[i]
        curr_img_bgr = cv2.cvtColor(curr_img_rgb, cv2.COLOR_RGB2BGR)
        img_h, img_w = curr_img_bgr.shape[:2]

        # [修改] 内部保存函数增加 target_point 和 logit_info
        def save_visualization(heatmap_tensor, folder, suffix, normalize=True, target_point=None, logit_info=""):
            heatmap_norm = reverse_map_heatmap(
                heatmap_tensor, trans_history, original_size=(img_h, img_w), normalize=normalize
            ).numpy()
            
            heatmap_uint8 = (heatmap_norm * 255).astype(np.uint8)
            heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(curr_img_bgr, 0.6, heatmap_color, 0.4, 0)
            
            # [核心新增] 如果提供了目标点，在图上绘制鲜艳的十字靶心
            if target_point is not None:
                px, py = target_point
                # 画一个显眼的靶心 (外圈黄，内十字红)
                cv2.drawMarker(overlay, (px, py), color=(0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=25, thickness=3)
                cv2.circle(overlay, (px, py), radius=12, color=(0, 255, 255), thickness=2)

            # 将 Logit 极大值等信息拼接到 Caption 中
            full_caption = f"{caption_text} [{suffix}] {logit_info}"
            final_img = add_caption_to_image(overlay, full_caption)
            
            fname = f"frame_{frame_ids[i]:03d}.jpg"
            cv2.imwrite(os.path.join(folder, fname), final_img)
        # 1. 可视化调制前的特征 (Encoder Raw)
        save_visualization(map_in[i], dir_in, "Encoder Raw", normalize=True)
        # 2. 可视化调制后的特征 (FiLM Modulated)
        if map_out is not None:
            save_visualization(map_out[i], dir_modulated, "FiLM Modulated", normalize=True)

    print(f"[VIS] Saved results to {base_vid_dir}")