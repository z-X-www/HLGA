import json
import os
from tqdm import tqdm

# load config
with open("./config/hcstvg.json", "r") as f:
    cfg = json.load(f)
print(cfg["hcstvg_vid_path"])
video_path = cfg["hcstvg_vid_path"]
ann_path = cfg["hcstvg_ann_path"]

# get video to path mapping
videos = os.listdir(video_path)
vid2path = {}
for video in videos:
    assert os.path.exists(os.path.join(video_path, video))
    vid2path[video[:-4]] = video

# preproc annotations
files = ["train.json", "test.json"]
for file in files:
    videos = []
    annotations = json.load(open(os.path.join(ann_path, file), "r"))
    for video, annot in tqdm(annotations.items()):
        out = {
            "original_video_id": video[:-4],
            "frame_count": annot["img_num"],
            "width": annot["width"],
            "height": annot["height"],
            "tube_start_frame": annot["st_frame"],  # starts with 1
            "tube_end_frame": annot["st_frame"] + len(annot["bbox"]),  # excluded
            "tube_start_time": annot["st_time"],
            "tube_end_time": annot["ed_time"],
            "video_path": video,
            "caption": annot["caption"],
            "video_id": len(videos),
            "trajectory": annot["bbox"],
        }
        videos.append(out)

    json.dump(videos, open(os.path.join(ann_path, file[:-5] + "_proc.json"), "w"))
