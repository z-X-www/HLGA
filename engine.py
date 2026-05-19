# Adapted from
# Copyright (c) Aishwarya Kamath & Nicolas Carion. Licensed under the Apache License 2.0. All Rights Reserved
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Train and eval functions used in main.py
"""
import matplotlib.pyplot as plt
import numpy as np
import os
import math
import sys
from typing import Dict, Iterable, Optional
import csv
import torch
import torch.nn
import torch.optim

from pathlib import Path
import json
import util.dist as dist
from datasets.ubnormal_eval import UBNORMALEvaluator
from datasets.shanghaitech_eval import SHANGHAITECHEvaluator
from datasets.chad_eval import CHADEvaluator
from util.metrics import MetricLogger, SmoothedValue
from util.misc import targets_to
from util.optim import adjust_learning_rate, update_ema
from util.vis_enc_feats import visualize_tube_comparison

@torch.no_grad()
def vis_feature_map(memory_cache, args, epoch, batch_dict, model='train'):
    fast_memory = memory_cache["fast_memory"] # (h*w, b*t, dim)
    hw, t, dim = fast_memory.shape
    h, w = memory_cache["h_w"]
    
    fast_memory = fast_memory.reshape(h, w, t, dim)
    encoder_output = memory_cache["img_memory"][:hw]
    encoder_output = encoder_output.reshape(h, w, t, dim)
    raw_input = memory_cache["raw_input"]
    raw_input = raw_input.reshape(h, w, t, dim)
    slow_output = memory_cache["slow_memory"]
    slow_output = slow_output.reshape(h, w, t, dim)
    # ==========================================================
    # [修改接口变量] 获取新的 Logits 和 Top-1 索引
    # 注意：这里的 key 名字需要与你在 tubedetr.py 存入 memory_cache 时一致
    # ==========================================================
    saved_tgt_alpha = memory_cache.get("saved_tgt_alpha", None)
    modulated_output = memory_cache.get("modulated_visual", None)
    if modulated_output is not None:
        modulated_output = modulated_output.reshape(h, w, t, dim)
    film_gamma = memory_cache.get("film_gamma", None) # [1, B*T, D] 或 [B*T, D]
    # 顺手打印一下 alpha，监控模型收敛状态！
    if saved_tgt_alpha is not None:
        print(f"  [Info] Epoch {epoch} | Current ReZero Alpha: {saved_tgt_alpha.item():.6f}")
        
    if model == 'train':
        json_path = '/train_proc.json'
    else:
        json_path = '/test_proc.json'
        
    if args.combine_datasets[0] == 'shanghaitech':
        video_root = args.shanghaitech_vid_path
        ann_file_path = args.shanghaitech_ann_path + json_path
    elif args.combine_datasets[0] == 'chad':
        video_root = args.chad_vid_path
        ann_file_path = args.chad_ann_path + json_path
    elif args.combine_datasets[0] == 'ubnormal':
        video_root = args.ubnormal_vid_path
        ann_file_path = args.ubnormal_ann_path + json_path
        
    visualize_tube_comparison(
        target_video_id=batch_dict['video_ids'][0],       # 视频 ID
        feat_input=encoder_output,                           # Encoder 输入特征
        feat_output=modulated_output,                          # slow
        film_gamma = film_gamma,
        frame_ids=batch_dict['frames_id'][0],             # 帧索引列表
        caption_text=batch_dict['captions'][0],           # 文本描述
        video_root=video_root,                            # 视频根目录
        ann_file_path=ann_file_path,                      # 标注文件路径
        orig_size=batch_dict['targets'][0]['orig_size'],  # 视频原始尺寸 (H, W)
        targets=batch_dict['targets'],                    # 包含 trans_history 的 target 列表
        save_dir=f"./{args.output_dir}/feature_map"       # 保存根目录
    )




def train_one_epoch(
    model: torch.nn.Module,
    criterion: Optional[torch.nn.Module],
    weight_dict: Dict[str, float],
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    args,
    max_norm: float = 0,
    model_ema: Optional[torch.nn.Module] = None,
    writer=None,
):
    model.train()
    if criterion is not None:
        criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    if epoch < 5:
        metric_logger.add_meter("lr_warmup", SmoothedValue(window_size=1, fmt="{value:.6f}"))
    else:
        metric_logger.add_meter("lr_finetune", SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)
    print_freq = 100

    num_training_steps = int(len(data_loader) * args.epochs)
    for i, batch_dict in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        curr_step = epoch * len(data_loader) + i
        samples = batch_dict["samples"].to(device)
        if "samples_fast" in batch_dict:
            samples_fast = batch_dict["samples_fast"].to(device)
        else:
            samples_fast = None
        durations = batch_dict["durations"]
        captions = batch_dict["captions"]
        targets = batch_dict["targets"]

        targets = targets_to(targets, device)

        # forward
        memory_cache = model( # 走完encoder
            samples,
            durations,
            captions,
            encode_and_save=True,
            samples_fast=samples_fast,
        )

        outputs = model( # 获得预测框、时间概率
            samples,
            durations,
            captions,
            encode_and_save=False,
            memory_cache=memory_cache,
        )

        # only keep box predictions in the annotated moment
        max_duration = max(durations)
        device = outputs["pred_boxes"].device
        inter_idx = batch_dict["inter_idx"]
        keep_list = []
        for i_dur, (duration, inter) in enumerate(zip(durations, inter_idx)):
            keep_list.extend(
                [
                    elt
                    for elt in range(
                        i_dur * max_duration + inter[0],
                        (i_dur * max_duration) + inter[1] + 1,
                    )
                ]
            )
        keep = torch.tensor(keep_list).long().to(device)
        outputs["pred_boxes"] = outputs["pred_boxes"][keep]
        for i_aux in range(len(outputs["aux_outputs"])):
            outputs["aux_outputs"][i_aux]["pred_boxes"] = outputs["aux_outputs"][i_aux][
                "pred_boxes"
            ][keep]
        b = len(durations)
        targets = [
            x for x in targets if len(x["boxes"])
        ]  # keep only targets in the annotated moment
        assert len(targets) == len(outputs["pred_boxes"]), (
            len(outputs["pred_boxes"]),
            len(targets),
        )
        # mask with padded positions set to False for loss computation
        if args.sted:
            time_mask = torch.zeros(b, outputs["pred_sted"].shape[1]).bool().to(device)
            for i_dur, duration in enumerate(durations):
                time_mask[i_dur, :duration] = True
        else:
            time_mask = None

        # compute losses
        loss_dict = {}
        if criterion is not None:
            loss_dict.update(criterion(outputs, targets, inter_idx, time_mask))

        losses = sum(
            loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict
        )

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = dist.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {
            f"{k}_unscaled": v for k, v in loss_dict_reduced.items()
        }
        loss_dict_reduced_scaled = {
            k: v * weight_dict[k]
            for k, v in loss_dict_reduced.items()
            if k in weight_dict
        }
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        optimizer.zero_grad()
        losses.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        adjust_learning_rate(
            optimizer,
            epoch,
            curr_step,
            num_training_steps=num_training_steps,
            args=args,
        )
        if model_ema is not None:
            update_ema(model, model_ema, args.ema_decay)

        metric_logger.update(
            loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled
        )
        if writer is not None and dist.is_main_process():
            # 1. 记录所有指标 (包括总 loss, lr, 显存等)
            for name, meter in metric_logger.meters.items():
                # 使用 curr_step (全局步数) 而不是 i (epoch内步数)
                writer.add_scalar(name, meter.avg, curr_step) 
                
            # 2. 记录学习率的变化
            writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], curr_step)
        if epoch < 5:        
            metric_logger.update(lr_warmup=optimizer.param_groups[0]["lr"])
        else:
            metric_logger.update(lr_finetune=optimizer.param_groups[0]["lr"])
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

def getcsv(args, res, dataset):
    output_path=args.output_dir
    # [新增] 导出单样本测试结果到 CSV 文件
    csv_filename = f"{output_path}/{dataset}_per_sample_results.csv"
    with open(csv_filename, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # 写入表头
        headers = ['video_id', 'gt_start', 'gt_end', 'pred_start', 'pred_end', 'tiou', 'gt_viou', 'viou']
        writer.writerow(headers)
        
        # 遍历保存好的results
        results = res["vid_metrics"]
        for vid_id, vid_data in results.items():
            # 安全获取，防备 tmp_loc 为 False 的情况
            gt_sted = vid_data.get("gt_sted", [-1, -1])
            pred_sted = vid_data.get("pred_sted", [-1, -1])
            tiou = vid_data.get("tiou", 0.0)
            gt_viou = vid_data.get("gt_viou", 0.0)
            viou = vid_data.get("viou", 0.0)
            
            # 写入当前视频的各项指标
            writer.writerow([
                vid_id, 
                gt_sted[0], gt_sted[1], 
                pred_sted[0], pred_sted[1], 
                round(float(tiou), 4), 
                round(float(gt_viou), 4), 
                round(float(viou), 4)
            ])
    print(f"✅ 单样本测试结果已成功导出至: {csv_filename}")

def plot_all_temporal_probability_curves(eval_out, save_dir="all_temporal_curves"):
    """
    批量绘制【所有测试集样本】的开始/结束概率曲线。
    修复：X轴对齐原视频真实帧号，Y轴根据样本概率动态自适应。
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    video_preds = eval_out.get("video_predictions", {})
    vid_metrics = eval_out.get("vid_metrics", {})

    all_video_ids = list(video_preds.keys())
    total_videos = len(all_video_ids)
    
    print(f"🔍 共找到 {total_videos} 个视频的预测数据，开始批量生成时序概率曲线...")

    for idx, vid_id in enumerate(all_video_ids, 1):
        if vid_id not in vid_metrics:
            continue

        v_pred = video_preds[vid_id]
        
        # 1. 提取概率数组和真实帧号映射表
        # 注意：确认 "frame_id_list" 是你字典里实际存储帧号的 Key
        if "start_probs_list" not in v_pred or "frame_id" not in v_pred:
            print(f"❌ [{idx}/{total_videos}] 视频 {vid_id} 缺少概率或帧号列表，跳过。")
            continue
            
        start_probs = np.array(v_pred["start_probs_list"])
        end_probs = np.array(v_pred["end_probs_list"])
        frame_ids = np.array(v_pred["frame_id"]) # 真实的 X 轴坐标
        
        # 2. 提取 Ground Truth 和 Pred 边界 (此时它们都在真实帧标度下)
        gt_sted = vid_metrics[vid_id]["gt_sted"]
        pred_sted = v_pred["sted"]
        tiou = vid_metrics[vid_id]["tiou"]

        # --- 计算动态 Y 轴峰值 ---
        max_prob = max(np.max(start_probs), np.max(end_probs))
        # 留出 10% 的顶部空间，防止折线顶格。如果全都接近 0，给个极小保底值防止报错
        y_limit = max_prob * 1.1 if max_prob > 1e-5 else 0.1 

        # 3. 开始绘图
        plt.figure(figsize=(12, 5))
        
        # 绘制概率曲线 (X轴替换为 frame_ids)
        plt.plot(frame_ids, start_probs, label='Start Probability', color='blue', linewidth=2)
        plt.plot(frame_ids, end_probs, label='End Probability', color='orange', linewidth=2)

        # 绘制 GT 垂直线
        plt.axvline(x=gt_sted[0], color='green', linestyle='-', linewidth=2, label=f'GT Start ({gt_sted[0]})')
        plt.axvline(x=gt_sted[1], color='red', linestyle='-', linewidth=2, label=f'GT End ({gt_sted[1]})')

        # 绘制 Pred 垂直线
        plt.axvline(x=pred_sted[0], color='blue', linestyle='--', alpha=0.6, label=f'Pred Start ({int(pred_sted[0])})')
        plt.axvline(x=pred_sted[1], color='orange', linestyle='--', alpha=0.6, label=f'Pred End ({int(pred_sted[1])})')

        # 突出显示模型选定的预测区间
        plt.axvspan(pred_sted[0], pred_sted[1], color='gray', alpha=0.1, label='Predicted Window')

        # 图表装饰
        plt.title(f"Temporal Boundary Probabilities - Video: {vid_id}\ntIoU: {tiou:.4f}")
        plt.xlabel("Original Video Frame Index")
        plt.ylabel("Probability")
        plt.ylim(0.0, y_limit) # 动态 Y 轴
        # 动态 X 轴范围，严格框定在采样的首尾帧之间
        if len(frame_ids) > 0:
            plt.xlim(frame_ids[0], frame_ids[-1]) 
        
        plt.grid(True, alpha=0.3)
        plt.legend(loc='upper right')

        # 保存并清理
        save_path = os.path.join(save_dir, f"temporal_curve_{vid_id}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close('all') 
        
        if idx % 10 == 0 or idx == total_videos:
            print(f"⏳ 进度: [{idx}/{total_videos}] 已生成...")

    print(f"🎉 全部生成完毕！共保存至文件夹: {save_dir}")

@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    criterion: Optional[torch.nn.Module],
    postprocessors: Dict[str, torch.nn.Module],
    weight_dict: Dict[str, float],
    data_loader,
    evaluator_list,
    device: torch.device,
    args,
    epoch=-1,
):
    model.eval()
    if criterion is not None:
        criterion.eval()

    metric_logger = MetricLogger(delimiter="  ")
    header = "Test:"

    for i_batch, batch_dict in enumerate(
        metric_logger.log_every(data_loader, 100, header)
    ):
        samples = batch_dict["samples"].to(device)
        if "samples_fast" in batch_dict:
            samples_fast = batch_dict["samples_fast"].to(device)
        else:
            samples_fast = None
        durations = batch_dict["durations"]
        captions = batch_dict["captions"]
        targets = batch_dict["targets"]

        targets = targets_to(targets, device)

        # forward
        memory_cache = model(
            samples,
            durations,
            captions,
            encode_and_save=True,
            samples_fast=samples_fast,
        )
        
        outputs = model(
            samples,
            durations,
            captions,
            encode_and_save=False,
            memory_cache=memory_cache,
        )
        # 假设你在 transformer_encoder 里把 alpha 设为了类属性，或者直接去拿参数
        # actual_model = model.module if hasattr(model, 'module') else model
        # alpha_layer4 = actual_model.transformer.encoder.layers[3].text_anchor.alpha.item()
        # alpha_layer6 = actual_model.transformer.encoder.layers[5].text_anchor.alpha.item()
        # print(f"Epoch {epoch} | Alpha_L4: {alpha_layer4:.5f} | Alpha_L6: {alpha_layer6:.5f}")
        # alpha_layer6 = actual_model.transformer.encoder.layers[5].text_adapter.alpha.item()
        # print(f"Epoch {epoch} | Alpha_L6: {alpha_layer6:.5f}")
        # if epoch == args.epochs - 1 or epoch == -1:
            
        #     # 【修正接口 2】将挂载的属性转存到 memory_cache 供可视化函数调用
        #     if hasattr(actual_model, 'saved_modulated_visual'):
        #         memory_cache["modulated_visual"] = actual_model.saved_modulated_visual
        #     if hasattr(actual_model, 'saved_film_gamma'):
        #         memory_cache["film_gamma"] = actual_model.saved_film_gamma
            
        #     vis_feature_map(memory_cache, args, epoch, batch_dict, model='test')
        max_duration = max(durations)
        inter_idx = batch_dict["inter_idx"]
        keep_list = []
        for i_dur, (duration, inter) in enumerate(zip(durations, inter_idx)):
            if inter[0] >= 0:
                keep_list.extend(
                    [
                        elt
                        for elt in range(
                            i_dur * max_duration + inter[0],
                            (i_dur * max_duration) + inter[1] + 1,
                        )
                    ]
                )
        keep = torch.tensor(keep_list).long().to(outputs["pred_boxes"].device)
        if args.test:
            pred_boxes_all = outputs["pred_boxes"]
            targets_all = [x for x in targets]
        outputs["pred_boxes"] = outputs["pred_boxes"][keep]
        for i_aux in range(len(outputs["aux_outputs"])):
            outputs["aux_outputs"][i_aux]["pred_boxes"] = outputs["aux_outputs"][i_aux][
                "pred_boxes"
            ][keep]
        b = len(durations)
        targets = [x for x in targets if len(x["boxes"])]
        assert len(targets) == len(outputs["pred_boxes"]), (
            len(targets),
            len(outputs["pred_boxes"]),
        )
        # mask with padded positions set to False for loss computation
        if args.sted:
            time_mask = torch.zeros(b, outputs["pred_sted"].shape[1]).bool().to(device)
            for i_dur, duration in enumerate(durations):
                time_mask[i_dur, :duration] = True
        else:
            time_mask = None

        # compute losses
        loss_dict = {}
        if criterion is not None:
            loss_dict.update(criterion(outputs, targets, inter_idx, time_mask))

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = dist.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {
            k: v * weight_dict[k]
            for k, v in loss_dict_reduced.items()
            if k in weight_dict
        }
        loss_dict_reduced_unscaled = {
            f"{k}_unscaled": v for k, v in loss_dict_reduced.items()
        }
        metric_logger.update(
            loss=sum(loss_dict_reduced_scaled.values()),
            **loss_dict_reduced_scaled,
            **loss_dict_reduced_unscaled,
        )

        # update evaluator
        # if args.test:
        # outputs["pred_boxes"] = pred_boxes_all
        if args.test:
            targets = targets_all
            outputs["pred_boxes"] = pred_boxes_all
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors["bbox"](outputs, orig_target_sizes)

        ubnormal_res = {} if "ubnormal" in postprocessors.keys() else None
        ubnormal_video_res = {} if "ubnormal" in postprocessors.keys() else None
        chad_res = {} if "chad" in postprocessors.keys() else None
        chad_video_res = {} if "chad" in postprocessors.keys() else None
        shanghaitech_res = {} if "shanghaitech" in postprocessors.keys() else None
        shanghaitech_video_res = {} if "shanghaitech" in postprocessors.keys() else None

        if "ubnormal" in postprocessors.keys():
            video_ids = batch_dict["video_ids"]
            frames_id = batch_dict["frames_id"]
            if args.sted:
                pred_steds, start_probs_lists, end_probs_lists = postprocessors["ubnormal"](
                    outputs, frames_id, video_ids=video_ids, time_mask=time_mask
                )
            image_ids = [t["image_id"] for t in targets]
            for im_id, result in zip(image_ids, results):
                ubnormal_res[im_id] = {"boxes": [result["boxes"].detach().cpu().tolist()]}

            if args.sted:
                assert len(set(video_ids)) == len(pred_steds)
                for video_id, pred_sted, start_probs_list, end_probs_list, frame_id in zip(video_ids, pred_steds, start_probs_lists, end_probs_lists, frames_id):
                    ubnormal_video_res[video_id] = {"sted": pred_sted, "start_probs_list": start_probs_list, "end_probs_list": end_probs_list, "frame_id": frame_id}                    
            else:
                ubnormal_video_res[video_id] = {}
            res = {
                target["image_id"]: output for target, output in zip(targets, results)
            }
        elif "chad" in postprocessors.keys():
            video_ids = batch_dict["video_ids"]
            frames_id = batch_dict["frames_id"]
            if args.sted:
                pred_steds, start_probs_lists, end_probs_lists = postprocessors["chad"](
                    outputs, frames_id, video_ids=video_ids, time_mask=time_mask
                )
            image_ids = [t["image_id"] for t in targets]
            for im_id, result in zip(image_ids, results):
                chad_res[im_id] = {"boxes": [result["boxes"].detach().cpu().tolist()]}

            if args.sted:
                assert len(set(video_ids)) == len(pred_steds)
                for video_id, pred_sted, start_probs_list, end_probs_list, frame_id in zip(video_ids, pred_steds, start_probs_lists, end_probs_lists, frames_id):
                    chad_video_res[video_id] = {"sted": pred_sted, "start_probs_list": start_probs_list, "end_probs_list": end_probs_list, "frame_id": frame_id}
            else:
                chad_video_res[video_id] = {}
            res = {
                target["image_id"]: output for target, output in zip(targets, results)
            }
        elif "shanghaitech" in postprocessors.keys():
            video_ids = batch_dict["video_ids"]
            frames_id = batch_dict["frames_id"]
            if args.sted:
                pred_steds, start_probs_lists, end_probs_lists = postprocessors["shanghaitech"](
                    outputs, frames_id, video_ids=video_ids, time_mask=time_mask
                )
            image_ids = [t["image_id"] for t in targets]
            for im_id, result in zip(image_ids, results):
                shanghaitech_res[im_id] = {"boxes": [result["boxes"].detach().cpu().tolist()]}

            if args.sted:
                assert len(set(video_ids)) == len(pred_steds)
                for video_id, pred_sted, start_probs_list, end_probs_list, frame_id in zip(video_ids, pred_steds, start_probs_lists, end_probs_lists, frames_id):
                    shanghaitech_video_res[video_id] = {"sted": pred_sted, "start_probs_list": start_probs_list, "end_probs_list": end_probs_list, "frame_id": frame_id}
            else:
                shanghaitech_video_res[video_id] = {}
            res = {
                target["image_id"]: output for target, output in zip(targets, results)
            }
        else:
            res = {
                target["image_id"].item(): output
                for target, output in zip(targets, results)
            }

        for evaluator in evaluator_list:
            if isinstance(evaluator, UBNORMALEvaluator):
                evaluator.update(ubnormal_res)
                evaluator.video_update(ubnormal_video_res)
            elif isinstance(evaluator, CHADEvaluator):
                evaluator.update(chad_res)
                evaluator.video_update(chad_video_res)
            elif isinstance(evaluator, SHANGHAITECHEvaluator):
                evaluator.update(shanghaitech_res)
                evaluator.video_update(shanghaitech_video_res)
            else:
                evaluator.update(res)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    for evaluator in evaluator_list:
        evaluator.synchronize_between_processes()


    ubnormal_res = None
    shanghaitech_res = None
    chad_res = None
    for evaluator in evaluator_list:
        if isinstance(evaluator, UBNORMALEvaluator):
            ubnormal_res = evaluator.summarize()
            if epoch == -1 or epoch == args.epochs - 1:# sted可视化
                getcsv(args, ubnormal_res, "ubnormal")
                # plot_all_temporal_probability_curves(
                #     eval_out=ubnormal_res, 
                #     save_dir=f"{args.output_dir}/visualizations/all_temporal_curves"
                #     )
        elif isinstance(evaluator, CHADEvaluator):
            chad_res = evaluator.summarize()
            if epoch == -1 or epoch == args.epochs - 1:
                getcsv(args, chad_res, "chad")
                # plot_all_temporal_probability_curves(
                #     eval_out=chad_res, 
                #     save_dir=f"{args.output_dir}/visualizations/all_temporal_curves"
                #     )
        elif isinstance(evaluator, SHANGHAITECHEvaluator):
            shanghaitech_res = evaluator.summarize()
            if epoch == -1 or epoch == args.epochs - 1:
                getcsv(args, shanghaitech_res, "shanghaitech")
                # plot_all_temporal_probability_curves(
                #     eval_out=shanghaitech_res, 
                #     save_dir=f"{args.output_dir}/visualizations/all_temporal_curves"
                #     )
    if epoch == -1 or epoch == args.epochs - 1:
        if shanghaitech_res is not None:
            vid_dir = Path(args.shanghaitech_vid_path)
            ann_file = Path(args.shanghaitech_ann_path) / f"test_proc.json"
            dataset_name = "shanghaitech"
            current_resout = shanghaitech_res
        elif ubnormal_res is not None:
            vid_dir = Path(args.ubnormal_vid_path)
            ann_file = Path(args.ubnormal_ann_path) / f"test_proc.json"
            dataset_name = "ubnormal"
            current_resout = ubnormal_res
        elif chad_res is not None:
            vid_dir = Path(args.chad_vid_path)
            ann_file = Path(args.chad_ann_path) / f"test_proc.json"
            dataset_name = "chad"
            current_resout = chad_res
        else:
            print("error with not dataset")
        annotations = json.load(open(ann_file, "r"))
        # visualize_test(
        #     dataset_name, 
        #     current_resout["vid_metrics"],
        #     current_resout["predictions"], 
        #     current_resout["video_predictions"],
        #     annotations, 
        #     vid_dir, 
        #     output_dir=f"{args.output_dir}/result_vis"
        # )

    # accumulate predictions from all images

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    if ubnormal_res is not None:
        stats["ubnormal"] = ubnormal_res
    if chad_res is not None:
        stats["chad"] = chad_res
    if shanghaitech_res is not None:
        stats["shanghaitech"] = shanghaitech_res

    return stats

import os
import cv2
import numpy as np
import textwrap
@torch.no_grad()
def visualize_test(
    dataset_name, 
    vid_metrics, 
    predictions,      # <--- 新增输入：包含所有帧预测框的字典
    video_predictions,
    annotations, 
    root_path, 
    output_dir="vis_results_detailed"
):
    """
    可视化测试结果 (增强版)
    :param predictions: 全局预测字典，key格式为 "{video_id}_{frame_id}", value含 'boxes'
    """
    print(f"Start visualizing {dataset_name} results to {output_dir}...")
    
    # 建立 video_id 到 annotation 的快速索引
    vid2anno = {item['video_id']: item for item in annotations}
    
    # 颜色定义 (BGR)
    COLOR_GT = (0, 255, 0)      # 绿色 (Ground Truth)
    COLOR_PRED = (0, 0, 255)    # 红色 (Prediction)
    COLOR_TEXT = (0, 0, 0)      # 黑色
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for vid_id, metrics in vid_metrics.items():
        if vid_id not in vid2anno:
            continue
            
        video_anno = vid2anno[vid_id]
        original_vid_id = video_anno['original_video_id']
        frame_ids = video_predictions[vid_id]["frame_id"]
        
        # === 1. 提取指标并构建文件夹名称 ===
        tiou = metrics.get("tiou", 0.0)
        viou = metrics.get("viou", 0.0)

        # 构建带有指标的文件夹名称
        # 格式: ID_108_vIoU0.xx_tIoU0.xx
        folder_name = (
            f"ID_{vid_id}_vIoU{viou:.2f}_tIoU{tiou:.2f}"
        )
        
        save_vid_dir = os.path.join(output_dir, folder_name)
        if not os.path.exists(save_vid_dir):
            os.makedirs(save_vid_dir)

        print(f"Processing: {folder_name} ({original_vid_id})")
        
        # 加载图片
        images = load_frames_from_source(video_anno, frame_ids, root_path)
        if images is None or len(images) == 0:
            continue

        # 其他全局信息
        caption = video_anno.get("caption", "")
        gt_sted = metrics.get("gt_sted", [0, 0])
        pred_sted = metrics.get("pred_sted", [0, 0])
        gt_frame_cls = metrics.get("gt_frame", []) # 对应 frame_ids 的序列
        pred_frame_cls = metrics.get("pred_frame", [])

        # === 3. 逐帧绘制 ===
        for i, img in enumerate(images):
            fid = frame_ids[i] # 当前帧的真实帧号
            img_rgb = img.copy()
            
            # 构建查询用的 Key (格式: "108_0")
            query_key = f"{vid_id}_{fid}"
            
            # --- A. 获取 GT Box (仅在 GT Tube 内存在) ---
            # 从 vid_metrics["img_metrics"] 中获取，这里面存了 GT Box 和 计算好的 IoU
            img_metric_data = metrics.get("img_metrics", {}).get(query_key, None)
            
            gt_box = None
            box_iou = 0.0
            has_gt = False
            
            if img_metric_data:
                has_gt = True
                gt_box = img_metric_data.get('gt_box', None)
                box_iou = img_metric_data.get('iou', 0.0)
                
                # 绘制 GT (绿色)
                if gt_box is not None:
                    x1, y1, x2, y2 = map(int, gt_box) # [x1, y1, x2, y2]
                    cv2.rectangle(img_rgb, (x1, y1), (x2, y2), COLOR_GT, 2)
                    cv2.putText(img_rgb, "GT", (x1, max(y1-5, 10)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GT, 1)

            # --- B. 获取 Pred Box (全程存在) ---
            # <关键修改> 从全局 predictions 中获取，不再局限于 metrics
            pred_box_data = predictions.get(query_key, None)
            
            if pred_box_data and "boxes" in pred_box_data:
                # 提取预测框 (假设 boxes 是 list of list, 取第一个)
                # 你的输入示例: {'boxes': [[618.xxx, ...]]}
                p_box = pred_box_data['boxes'][0] 
                px1, py1, px2, py2 = map(int, p_box)
                
                # 绘制 Pred (红色)
                cv2.rectangle(img_rgb, (px1, py1), (px2, py2), COLOR_PRED, 2)
                
                # 标签逻辑：如果有 GT，显示 IoU；如果没有 GT，仅显示 Pred
                label_text = f"Pred IoU:{box_iou:.2f}" if has_gt else "Pred"
                cv2.putText(img_rgb, label_text, (px1, max(py1-5, 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_PRED, 1)

            # --- C. 底部信息栏 (Padding) ---
            h, w, _ = img_rgb.shape
            pad_h = 160
            canvas = np.full((h + pad_h, w, 3), 255, dtype=np.uint8)
            canvas[:h, :] = img_rgb
            
            text_x = 10
            line_height = 25
            current_y = h + 25
            font = cv2.FONT_HERSHEY_SIMPLEX
            
            # Line 1: Caption
            wrapped_caption = textwrap.wrap(caption, width=80)
            for line in wrapped_caption:
                cv2.putText(canvas, f"Cap: {line}", (text_x, current_y), font, 0.6, COLOR_TEXT, 1)
                current_y += line_height
            
            current_y += 5
            
            # Line 2: Global Metrics
            info_line2 = (
                f"tIoU: {tiou:.2f} | vIoU: {viou:.2f} | "
                f"STED GT:{gt_sted} / Pred:{pred_sted}"
            )
            cv2.putText(canvas, info_line2, (text_x, current_y), font, 0.6, COLOR_TEXT, 1)
            current_y += line_height

            
            iou_display = f"{box_iou:.2f}" if has_gt else "N/A"
            
            info_line3 = (
                f"Frame: {fid} | IoU: {iou_display} | "
            )
            cv2.putText(canvas, info_line3, (text_x, current_y), font, 0.6, "CORRECT", 1)

            # --- D. 保存 ---
            canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
            # 文件名带帧号
            save_path = os.path.join(save_vid_dir, f"{fid:04d}.jpg")
            cv2.imwrite(save_path, canvas_bgr)

    print("Visualization V2 complete.")

def load_frames_from_source(video_info, frame_ids, root_path):
    """
    辅助函数：根据数据集逻辑提取帧 (RGB格式)
    """
    vid_path = os.path.join(root_path, video_info["video_path"])
    w = video_info["width"]
    h = video_info["height"]
    images_list = []
    
    # 方式1: 文件夹读取
    if os.path.isdir(vid_path):
        for fid in frame_ids:
            frame_name = f"{fid:03d}.jpg"
            frame_path = os.path.join(vid_path, frame_name)
            if os.path.exists(frame_path):
                img = cv2.imread(frame_path)
                if img is None:
                     # 错误处理
                    img = np.zeros((h, w, 3), dtype=np.uint8)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    if img.shape[0] != h or img.shape[1] != w:
                        img = cv2.resize(img, (w, h))
                images_list.append(img)
            else:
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
