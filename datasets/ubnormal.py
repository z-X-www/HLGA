from decord import VideoReader, cpu
import os
import json
import torch
from torch.utils.data import Dataset
from pathlib import Path
from .video_transforms import make_video_transforms, prepare
import time
import ffmpeg
import numpy as np
import random
import cv2


class VideoModulatedSTGrounding(Dataset):
    def __init__(
        self,
        vid_folder,
        ann_file,
        transforms,
        is_train=False,
        video_max_len=200,
        video_max_len_train=100,
        fps=5,
        tmp_crop=False,
        tmp_loc=True,
        stride=0,
    ):
        """
        :param vid_folder: path to the folder containing a folder "video"
        :param ann_file: path to the json annotation file
        :param transforms: video data transforms to be applied on the videos and boxes
        :param is_train: whether training or not
        :param video_max_len: maximum number of frames to be extracted from a video
        :param video_max_len_train: maximum number of frames to be extracted from a video at training time
        :param fps: number of frames per second
        :param tmp_crop: whether to use temporal cropping preserving the annotated moment
        :param tmp_loc: whether to use temporal localization annotations
        :param stride: temporal stride k
        """
        self.vid_folder = vid_folder
        print("loading annotations into memory...")
        tic = time.time()
        self.annotations = json.load(open(ann_file, "r"))
        print("Done (t={:0.2f}s)".format(time.time() - tic))
        self._transforms = transforms
        self.is_train = is_train
        self.video_max_len = video_max_len
        self.video_max_len_train = video_max_len_train
        self.fps = fps
        self.tmp_crop = tmp_crop
        self.tmp_loc = tmp_loc
        self.vid2imgids = {}
        self.stride = stride
        for i_vid, video in enumerate(self.annotations): 
            video_num_images = video["frame_count"]
            video_fps = 30  # UBnormal 固定30fps
            sampling_rate = fps / video_fps
            assert sampling_rate <= 1  # downsampling at fps
            start_frame = 0 if self.tmp_loc else video["tube_start_frame"]
            end_frame = (
                video_num_images - 1 if self.tmp_loc else video["tube_end_frame"]
            )
            frame_ids = [start_frame]
            for frame_id in range(start_frame, end_frame):
                # 把tube的起始和终止帧包含进去
                if frame_id not in frame_ids and (int(frame_ids[-1] * sampling_rate) < int(frame_id * sampling_rate) or frame_id == video["tube_start_frame"] or frame_id == video["tube_end_frame"] - 1):
                    frame_ids.append(frame_id)

            if len(frame_ids) > video_max_len:  # subsample at video_max_len
                frame_ids = [
                    frame_ids[(j * len(frame_ids)) // video_max_len]
                    for j in range(video_max_len)
                ]

            inter_frames = set(
                [
                    frame_id
                    for frame_id in frame_ids
                    if video["tube_start_frame"] <= frame_id < video["tube_end_frame"]
                ]
            )
            self.vid2imgids[video["video_id"]] = [frame_ids, inter_frames]

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx):
        """
        :param idx: int
        :return:
        images: a CTHW video tensor
        targets: list of frame-level target, one per frame, dictionary with keys image_id, boxes, orig_sizes
        tmp_target: video-level target, dictionary with keys video_id, inter_idx, frames_id, caption
        """
        video = self.annotations[idx] # 读取视频标注
        caption = video["caption"]
        video_id = video["video_id"]
        trajectory = video["trajectory"]
        frame_ids, inter_frames = self.vid2imgids[video_id]
        clip_start = 0
        clip_end = video["frame_count"] - 1
        print(f"dealing with:{video['original_video_id']}")
        # ffmpeg decoding
        vid_path = os.path.join(self.vid_folder, video["video_path"])
        w = video["width"]
        h = video["height"]
        if os.path.isdir(vid_path):
            images_list = []
            for fid in frame_ids:  
                frame_name = f"{fid:05d}.jpg"  # 假设帧命名是 00001.jpg 开始
                frame_path = os.path.join(vid_path, frame_name)
                if os.path.exists(frame_path):
                    img = cv2.imread(frame_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 转换到 RGB
                    # 如果尺寸不一致，统一 resize
                    if img.shape[0] != h or img.shape[1] != w:
                        img = cv2.resize(img, (w, h))
                    images_list.append(img)
                else:
                    # 缺失帧：填全 0
                    print(f"miss frames {frame_path}, padding with zero")
                    images_list.append(np.zeros((h, w, 3), dtype=np.uint8))

            images_list = np.stack(images_list, axis=0)
        else:
            try:
                # 1. 加载视频
                # ctx=cpu(0) 表示使用 CPU 解码，通常足够快且兼容性好
                # 如果你的环境支持 GPU 解码且配置正确，可以用 gpu(0) 加速
                vr = VideoReader(vid_path, ctx=cpu(0))
                
                # 2. 安全检查：防止索引超出视频实际总帧数
                # frame_ids 是你在 init 里算好的 0-indexed 列表
                # decord 的 len(vr) 返回总帧数
                total_frames = len(vr)
                safe_frame_ids = [min(fid, total_frames - 1) for fid in frame_ids]
                
                # 3. 批量读取帧
                # get_batch 接收索引列表，返回 (Batch, H, W, C) 的 NDArray
                video_data = vr.get_batch(safe_frame_ids).asnumpy()
                
                # 4. 尺寸对齐 (Resize)
                # Decord 读取的是视频原始分辨率，必须调整到标注中的 h, w
                images_list = []
                for img in video_data:
                    # 检查是否需要 resize
                    if img.shape[0] != h or img.shape[1] != w:
                        img = cv2.resize(img, (w, h))
                    images_list.append(img)
                
                # 堆叠成 (T, H, W, 3)
                images_list = np.stack(images_list, axis=0)

            except Exception as e:
                # 异常处理：解码失败时打印错误并补全零帧
                print(f"Decord error reading {vid_path}: {e}")
                images_list = np.zeros((len(frame_ids), h, w, 3), dtype=np.uint8)
        print(len(images_list))
        if not len(images_list) == len(frame_ids): # 不足，用0帧补齐
            print(f"{len(images_list)} vs {len(frame_ids)}, video:{vid_path}")
            # fill_zeros = np.zeros((len(frame_ids) - len(images_list), h, w, 3), dtype=np.uint8)
            # images_list = np.concatenate((images_list,fill_zeros),axis=0) # 后面的空帧用全0填充

        # prepare frame-level targets
        targets_list = []
        inter_idx = []  # list of indexes of the frames in the annotated moment
        for i_img, img_id in enumerate(frame_ids):
            if img_id in inter_frames:
                bbox = trajectory[
                    img_id - video["tube_start_frame"]
                ]  # dictionary with bbox [left, top, width, height] key
                anns = {"bbox": bbox}
                anns = [anns]
                inter_idx.append(i_img)
            else:
                anns = []
            target = prepare(w, h, anns) # 转换为(x1, y1, x2, y2)格式,让框裁切到图片范围内，删除无效框，并保存图片原始尺寸
            target["image_id"] = f"{video_id}_{img_id}"
            targets_list.append(target)

        # video spatial transform
        if self._transforms is not None:
            images, targets = self._transforms(images_list, targets_list)
        else:
            images, targets = images_list, targets_list

        if inter_idx: # 确保 inter_idx 表示的标注段连续，中间不应该有漏标帧。
            assert (
                len([x for x in targets if len(x["boxes"])])
                == inter_idx[-1] - inter_idx[0] + 1
            ), (
                len([x for x in targets if len(x["boxes"])]),
                inter_idx,
            )  # , len([x for x in bis if len(x["boxes"])])

        # temporal crop
        if self.tmp_crop:
            p = random.random()
            if p > 0.5:  # random crop
                # list possible start indexes
                if inter_idx:
                    starts_list = [i for i in range(len(frame_ids)) if i < inter_idx[0]]
                else:
                    starts_list = [i for i in range(len(frame_ids))]

                # sample a new start index
                if starts_list:
                    new_start_idx = random.choice(starts_list)
                else:
                    new_start_idx = 0

                # list possible end indexes
                if inter_idx:
                    ends_list = [i for i in range(len(frame_ids)) if i > inter_idx[-1]]
                else:
                    ends_list = [i for i in range(len(frame_ids)) if i > new_start_idx]

                # sample a new end index
                if ends_list:
                    new_end_idx = random.choice(ends_list)
                else:
                    new_end_idx = len(frame_ids) - 1

                # update everything
                prev_start_frame = frame_ids[0]
                prev_end_frame = frame_ids[-1]
                frame_ids = [
                    x
                    for i, x in enumerate(frame_ids)
                    if new_start_idx <= i <= new_end_idx
                ]
                images = images[:, new_start_idx : new_end_idx + 1]  # CTHW
                targets = [
                    x
                    for i, x in enumerate(targets)
                    if new_start_idx <= i <= new_end_idx
                ]
                clip_start += frame_ids[0] - prev_start_frame
                clip_end += frame_ids[-1] - prev_end_frame
                if inter_idx:
                    inter_idx = [x - new_start_idx for x in inter_idx]

        if (
            self.is_train and len(frame_ids) > self.video_max_len_train
        ):  # densely sample video_max_len_train frames
            if inter_idx:
                starts_list = [
                    i
                    for i in range(len(frame_ids))
                    if inter_idx[0] - self.video_max_len_train < i <= inter_idx[-1]
                ]
            else:
                starts_list = [i for i in range(len(frame_ids))]

            # sample a new start index
            if starts_list:
                new_start_idx = random.choice(starts_list)
            else:
                new_start_idx = 0

            # select the end index
            new_end_idx = min(
                new_start_idx + self.video_max_len_train - 1, len(frame_ids) - 1
            )

            # update everything
            prev_start_frame = frame_ids[0]
            prev_end_frame = frame_ids[-1]
            frame_ids = [
                x for i, x in enumerate(frame_ids) if new_start_idx <= i <= new_end_idx
            ]
            images = images[:, new_start_idx : new_end_idx + 1]  # CTHW
            targets = [
                x for i, x in enumerate(targets) if new_start_idx <= i <= new_end_idx
            ]
            clip_start += frame_ids[0] - prev_start_frame
            clip_end += frame_ids[-1] - prev_end_frame
            if inter_idx:
                inter_idx = [
                    x - new_start_idx
                    for x in inter_idx
                    if new_start_idx <= x <= new_end_idx
                ]

        tmp_target = {
            "video_id": video_id,
            "inter_idx": [inter_idx[0], inter_idx[-1]] if inter_idx else [-100, -100],
            "frames_id": frame_ids,
            "caption": caption,
        }        
        if self.stride: # 5帧取1帧，[0,5,10,....]
            return images[:, :: self.stride], targets, tmp_target, images
        return images, targets, tmp_target


def build(image_set, args):

    vid_dir = Path(args.ubnormal_vid_path)

    if args.test or image_set == "val":
        ann_file = Path(args.ubnormal_ann_path) / f"test_proc.json"
    else:
        ann_file = Path(args.ubnormal_ann_path) / f"train_proc.json"


    dataset = VideoModulatedSTGrounding(
        vid_dir,
        ann_file,
        transforms=make_video_transforms(
            image_set, cautious=True, resolution=args.resolution
        ),
        is_train=image_set == "train",
        video_max_len=args.video_max_len,
        fps=args.fps,
        tmp_crop=args.tmp_crop and image_set == "train",
        video_max_len_train=args.video_max_len_train,
        tmp_loc=args.sted,
        stride=args.stride,
    )
    return dataset
