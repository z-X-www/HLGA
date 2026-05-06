import os
import json
import cv2
import torch
import numpy as np
import ffmpeg
import torch.nn.functional as F

# =========================================================================
# 1. 基础工具：在图片下方添加文字 (替代 Matplotlib)
# =========================================================================
def add_caption_to_image(img, caption, font_scale=0.8, thickness=2):
    """
    在图片下方增加白色区域并写入 Caption
    img: (H, W, 3) BGR format (OpenCV standard)
    caption: str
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
    
    # 扩展画布：bottom增加 padding_h
    img_with_footer = cv2.copyMakeBorder(
        img, 0, padding_h, 0, 0, 
        cv2.BORDER_CONSTANT, value=(255, 255, 255) # 白色背景
    )
    
    # 计算文字居中位置
    text_x = int((w - text_w) / 2)
    text_y = int(h + 10 + text_h) # 原图高度 + 留白 + 文字高
    
    # 写入文字 (黑色)
    cv2.putText(
        img_with_footer, caption, (text_x, text_y), 
        font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA
    )
    
    return img_with_footer

# =========================================================================
# 2. 核心算法：反向空间映射 (处理 Resize->Crop->Resize)
# =========================================================================
def reverse_map_heatmap(heatmap, trans_history, original_size, normalize=True): # 【改动1.1: 增加 normalize 参数】
    """
    将 Encoder 的特征图根据历史变换记录还原回原始视频尺寸
    heatmap: (H_feat, W_feat) Tensor
    trans_history: list of dict, 记录了 transforms 操作
    original_size: (H_orig, W_orig)
    """
    # 增加维度用于 interpolate: (1, 1, H, W)
    current_heatmap = heatmap.unsqueeze(0).unsqueeze(0).float()
    
    # 倒序执行 (LIFO)
    for op in reversed(trans_history):
        op_type = op['type']
        
        if op_type == 'crop':
            # 获取 Crop 参数
            top, left, h_crop, w_crop = op['params']
            h_canvas, w_canvas = op['input_size'] # Crop 发生时的画布大小
            
            # 1. 将当前的 heatmap 上采样回 Crop 的视窗大小
            current_heatmap = F.interpolate(
                current_heatmap, 
                size=(h_crop, w_crop), 
                mode='bilinear', 
                align_corners=False
            )
            
            # 2. 创建还原画布 (全黑)
            padded_heatmap = torch.zeros((1, 1, h_canvas, w_canvas), device=heatmap.device)
            
            # 3. 将 Crop 区域贴回原位
            padded_heatmap[:, :, top : top + h_crop, left : left + w_crop] = current_heatmap
            
            current_heatmap = padded_heatmap

    # 最后一步：强制缩放到原始视频大小
    final_h, final_w = original_size
    result = F.interpolate(
        current_heatmap, 
        size=(final_h, final_w), 
        mode='bilinear', 
        align_corners=False
    )
   
    # 【改动1.2: 根据参数决定是否做 Min-Max 归一化】
    result = result.squeeze()
    if normalize:
        result = (result - result.min()) / (result.max() - result.min() + 1e-8)
    else:
        # 对于 Gate，本身就是 0-1，直接 clamp 防止双线性插值产生越界的微小误差
        result = torch.clamp(result, min=0.0, max=1.0)
        
    return result

# =========================================================================
# 3. 数据加载：读取原始视频帧 (复刻 Dataset 逻辑)
# =========================================================================
def load_frames_from_source(video_info, frame_ids, root_path):
    """
    根据 frame_ids 提取视频帧
    改进：使用 OpenCV VideoCapture 替代 FFmpeg，通过精确 Seek 解决对齐问题。
    """
    vid_path = os.path.join(root_path, video_info["video_path"])
    w = video_info["width"]
    h = video_info["height"]
    images_list = []
    
    # === 模式 A: 文件夹读取 (图片序列) ===
    if os.path.isdir(vid_path):
        for fid in frame_ids:
            # frame_ids 是 0-based index
            frame_name = f"{fid:03d}.jpg" 
            frame_path = os.path.join(vid_path, frame_name)
            if os.path.exists(frame_path):
                img = cv2.imread(frame_path)
                if img is None:
                    # 读取失败，补全黑帧
                    images_list.append(np.zeros((h, w, 3), dtype=np.uint8))
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    if img.shape[0] != h or img.shape[1] != w:
                        img = cv2.resize(img, (w, h))
                    images_list.append(img)
            else:
                # 文件不存在，补全黑帧
                images_list.append(np.zeros((h, w, 3), dtype=np.uint8))
        return np.stack(images_list, axis=0)
        
    # === 模式 B: 视频文件读取 (OpenCV) ===
    else:
        cap = cv2.VideoCapture(vid_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {vid_path}")
            # 如果打不开视频，全部返回黑帧
            return np.zeros((len(frame_ids), h, w, 3), dtype=np.uint8)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for fid in frame_ids:
            # 边界检查
            if fid >= total_frames:
                # print(f"Frame {fid} exceeds video length {total_frames}")
                images_list.append(np.zeros((h, w, 3), dtype=np.uint8))
                continue
            
            # === 核心修改: 精确跳转 ===
            # 设置读取位置到指定帧号 (0-based index)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            
            ret, frame = cap.read()
            
            if ret:
                # OpenCV 读取的是 BGR，需转为 RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 尺寸对齐
                if frame.shape[0] != h or frame.shape[1] != w:
                    frame = cv2.resize(frame, (w, h))
                
                images_list.append(frame)
            else:
                # print(f"Failed to read frame {fid} from {vid_path}")
                images_list.append(np.zeros((h, w, 3), dtype=np.uint8))
        
        cap.release()
        return np.stack(images_list, axis=0)
# =========================================================================
# 4. 主接口函数
# =========================================================================
def visualize_tube_comparison(
    target_video_id,       
    feat_input,            
    feat_output,           
    fast_gate,             # tgds中筛选fast特征的门 (h, w, t, 1) 或 None
    tgt_attn_weights,
    frame_ids,             
    caption_text,          
    video_root,            
    ann_file_path,         
    orig_size,             
    targets,               
    save_dir               
):
    """
    主函数：可视化 Encoder 输入与输出特征，按样本分文件夹保存，图下带文字描述。
    """
    # --- 1. 准备目录 ---
    base_vid_dir = os.path.join(save_dir, str(target_video_id))
    # dir_in = os.path.join(base_vid_dir, "encoder_in")
    dir_out = os.path.join(base_vid_dir, "encoder_out")
    # os.makedirs(dir_in, exist_ok=True)
    os.makedirs(dir_out, exist_ok=True)
    
    # 【改动 2.1: 为 Gate 创建独立文件夹】
    if fast_gate is not None:
        dir_gate = os.path.join(base_vid_dir, "tgds_gate")
        os.makedirs(dir_gate, exist_ok=True)
    # [新增] 为 tgt 初始化注意力图创建文件夹
    map_tgt_attn = None
    if tgt_attn_weights is not None:
        dir_tgt_attn = os.path.join(base_vid_dir, "tgt_init_attn")
        os.makedirs(dir_tgt_attn, exist_ok=True)
        # (h, w, t, 1) -> permute -> (t, h, w, 1) -> squeeze -> (t, h, w)
        map_tgt_attn = tgt_attn_weights.permute(2, 0, 1, 3).squeeze(-1).detach().cpu()
    
    print(f"[VIS] Processing Video ID: {target_video_id}")

    # --- 2. 加载元数据 ---
    with open(ann_file_path, 'r') as f:
        annotations = json.load(f)
    
    video_info = next((v for v in annotations if str(v.get("video_id")) == str(target_video_id)), None)
    if not video_info:
        print(f"[Error] Video ID {target_video_id} not found in annotation file.")
        return

    # --- 3. 加载底图 (RGB) ---
    original_frames = load_frames_from_source(video_info, frame_ids, video_root)
    
    # --- 4. 解析 Transform History ---
    trans_history = targets[0].get("trans_history", [])
    if hasattr(trans_history, "data"): 
        trans_history = trans_history.data

    if not trans_history:
        print("[Warning] No transform history found! Mapping might be inaccurate.")

    # --- 5. 特征预处理 ---
    def process_feats(features):
        # Input: (h, w, t, dim) -> Desired: (t, h, w)
        f = features.permute(2, 0, 1, 3).detach().cpu()
        return torch.mean(f, dim=-1)

    # map_in = process_feats(feat_input)
    map_out = process_feats(feat_output)
    
    # 【改动 2.2: 专门处理 fast_gate 的维度】
    map_gate = None
    if fast_gate is not None:
        # (h, w, t, 1) -> permute -> (t, h, w, 1) -> squeeze -> (t, h, w)
        map_gate = fast_gate.permute(2, 0, 1, 3).squeeze(-1).detach().cpu()
    
    num_frames = min(len(original_frames), map_out.shape[0])

    # --- 6. 逐帧绘制 ---
    for i in range(num_frames):
        curr_img_rgb = original_frames[i]
        curr_img_bgr = cv2.cvtColor(curr_img_rgb, cv2.COLOR_RGB2BGR)
        img_h, img_w = curr_img_bgr.shape[:2]

        # 【改动 2.3: 让内部保存函数接收 normalize 参数】
        def save_visualization(heatmap_tensor, folder, suffix, normalize=True):
            # A. 反向映射到原图尺寸
            heatmap_norm = reverse_map_heatmap(
                heatmap_tensor, 
                trans_history, 
                original_size=(img_h, img_w),
                normalize=normalize  # 传入开关
            ).numpy()
            
            # B. 伪彩色处理
            heatmap_uint8 = (heatmap_norm * 255).astype(np.uint8)
            heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            
            # C. 叠加 (原图 + 热力图)
            overlay = cv2.addWeighted(curr_img_bgr, 0.6, heatmap_color, 0.4, 0)
            
            # D. 添加底部文字
            full_caption = f"{caption_text} [{suffix}]"
            final_img = add_caption_to_image(overlay, full_caption)
            
            # E. 保存
            fname = f"frame_{frame_ids[i]:03d}.jpg"
            cv2.imwrite(os.path.join(folder, fname), final_img)

        # 保存 Encoder Input (普通特征，开启归一化)
        # save_visualization(map_in[i], dir_in, "Encoder Input", normalize=True)
        
        # 保存 Encoder Output (普通特征，开启归一化)
        save_visualization(map_out[i], dir_out, "Encoder Output", normalize=True)
        
        # 【改动 2.4: 渲染并保存 Gate，关闭归一化】
        if map_gate is not None:
            # Gate 是概率，关闭 normalize，保持绝对真实的强弱关系
            save_visualization(map_gate[i], dir_gate, "TGDS Gate", normalize=False)
        if map_tgt_attn is not None:
            # 注意力权重本身是 Softmax 出来的概率，不需要归一化 (关闭 normalize)
            # 或者如果你想视觉效果更鲜明，也可以开启 normalize=True，看它内部的相对强弱分布
            save_visualization(map_tgt_attn[i], dir_tgt_attn, "Target Init Prior", normalize=True)

    print(f"[VIS] Saved results to {base_vid_dir}")

