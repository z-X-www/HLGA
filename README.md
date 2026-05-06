# HLGA: Hierarchical Language-Guided Architecture for Data-Efficient Anomaly Spatio-Temporal Grounding

[![PWC](https://img.shields.io/badge/State_of_the_Art-STVG_on_ShanghaiTech-orange?logo=AMP)](#)
[![PWC](https://img.shields.io/badge/State_of_the_Art-STVG_on_CHAD-pink?logo=AMP)](#)
[![PWC](https://img.shields.io/badge/State_of_the_Art-STVG_on_UBnormal-yellow?logo=AMP)](#)

🔮 Welcome to the official code repository for **HLGA**. This repository provides the implementation for data-efficient, low-resource spatio-temporal video grounding in anomaly scenarios. Stay tuned as we refine and release the full codebase!

## Illustration of Idea
💡 ***Can we achieve accurate spatio-temporal grounding of rare anomalies without exhaustive full-model retraining? Yes!***

> **[TODO: Add an illustration image comparing traditional full fine-tuning vs. our data-efficient HLGA paradigm here.]**

## Framework
> **[TODO: Add overall network architecture diagram here.]**


Our HLGA addresses the "spatial attention drift" and "background high-activation residues" typically observed in low-resource fine-tuning. By injecting pure text features as spatial anchors (**TGSA**) and modulating channel-wise features (**TGFM**), HLGA achieves SOTA performance while strictly protecting the pre-trained weights of the heavy backbone.

---

## Implementation

### Project Structure

```text
HLGA/
├── .gitignore
├── LICENSE
├── README.md
├── config
│   ├── chad.json
│   ├── shanghaitech.json
│   └── ubnormal.json
├── datasets
│   ├── __init__.py
│   ├── chad.py
│   ├── chad_eval.py
│   ├── shanghaitech.py
│   ├── shanghaitech_eval.py
│   ├── torch_videovision.py
│   ├── ubnormal.py
│   ├── ubnormal_eval.py
│   └── video_transforms.py
├── engine.py
├── main.py
├── models
│   ├── HLGA.py
│   ├── TGSA.py
│   ├── __init__.py
│   ├── backbone.py
│   ├── position_encoding.py
│   ├── postprocessors.py
│   └── transformer.py
└── util
    ├── __init__.py
    ├── box_ops.py
    ├── dist.py
    ├── metrics.py
    ├── misc.py
    ├── optim.py
    └── vis_enc_feats.py
```

### Dataset Preparation
We evaluate our method on three challenging anomaly datasets: **UBnormal**, **CHAD**, and **ShanghaiTech**. Please structure your `data` folder as follows:

```text
data
|_ shanghaitech
|  |_ videos
|  |_ annotations
|_ chad
|  |_ videos
|  |_ annotations
|_ ubnormal
|  |_ videos
|  |_ annotations
```
> **[TODO: Add dataset download links and descriptions here once they are publicly uploaded.]**

### Requirements
The code has been primarily tested using PyTorch and CUDA. We strongly recommend creating a fresh conda environment.

**Core Dependencies:**
* `torch==2.11.0.dev20251215+cu128` (or compatible version)
* `transformers==4.21.0`
* `timm==0.4.12`
* `detectron2` (from source)
* `clip` (from source)
* `opencv-python==4.11.0.86`, `scipy`, `scikit-learn`, `tqdm`, `tensorboard`

To install the necessary requirements, you can use the generated `requirements.txt` or install the main packages directly:

```shell
pip install -r requirements.txt
# For Detectron2 and CLIP, please ensure they are installed correctly from their source repositories.
```

### Model Preparation (Pre-trained Weights)
To leverage the data-efficient transfer capabilities, download the pre-trained base model weights:

> **[TODO: Add a table or links to download pre-trained weights.]**

### Training
We provide scripts for distributed training. Make sure to replace `${DATASET_NAME}` (e.g., `shanghaitech`), `${CONFIG_FILE}` (e.g., `configs/shanghaitech.yaml`), and `${OUTPUT_DIR}` with your specific target variables.

```shell
python -m torch.distributed.launch \
    --nproc_per_node=1 \
    --use_env \
    --master_port=29500 \
    main.py \
    --ema \
    --load=hcstvgv1k4res352.pth \
    --combine_datasets=${DATASET_NAME} \
    --combine_datasets_val=${DATASET_NAME} \
    --dataset_config=${CONFIG_FILE} \
    --output-dir=${OUTPUT_DIR} \
    --tb_dir=${OUTPUT_DIR} \
    --resolution=352 \
    --stride=5 \
    --epochs=3 \
    --eval_skip=30
```

### Evaluation
*Evaluation scripts will be provided shortly. You can typically evaluate by passing the `--eval` flag to `main.py` along with the path to your best checkpoint.*

---

## Experiments

🎯 **Performance on Anomaly Spatio-Temporal Grounding under Low-Resource Fine-Tuning**

To demonstrate the data-efficient transfer capability of our HLGA, we compare it with several SOTA models under the same low-resource fine-tuning settings. Existing complex architectures suffer from severe spatial attention drift and catastrophic forgetting (vIoU drops drastically), whereas our HLGA, protected by TGSA and TGFM, maintains and surpasses the baseline performance.

*(**Bold** indicates the best performance, *Italics* indicates the second best.)*

### Results on UBnormal
| Method | gt_viou | tiou | viou | viou@0.3 | gt_viou@0.3 | viou@0.5 | gt_viou@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CG-STVG | 0.0475 | 0.5629 | 0.0264 | 0.0000 | 0.0283 | 0.0000 | 0.0000 |
| TA-STVG | 0.0533 | 0.5652 | 0.0284 | 0.0000 | 0.0189 | 0.0000 | 0.0000 |
| STCAT | 0.0415 | 0.5417 | 0.0220 | 0.0000 | 0.0189 | 0.0000 | 0.0000 |
| PDTnet | 0.0440 | 0.5390 | 0.0237 | 0.0000 | 0.0094 | 0.0000 | 0.0000 |
| TubeDETR (Baseline) | *0.3230* | *0.5855* | *0.2084* | *0.2830* | *0.5000* | **0.1509** | **0.3302** |
| **HLGA (Ours)** | **0.3347** | **0.6067** | **0.2255** | **0.3113** | **0.5472** | *0.1415* | **0.3302** |

### Results on CHAD
| Method | gt_viou | tiou | viou | viou@0.3 | gt_viou@0.3 | viou@0.5 | gt_viou@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CG-STVG | 0.0213 | 0.5166 | 0.0125 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| TA-STVG | 0.0284 | 0.4926 | 0.0158 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| STCAT | 0.0225 | 0.5062 | 0.0117 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| PDTnet | 0.0139 | 0.4536 | 0.0060 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| TubeDETR (Baseline) | *0.3611* | *0.5544* | *0.2133* | *0.2708* | **0.6250** | **0.1250** | *0.2083* |
| **HLGA (Ours)** | **0.3628** | **0.6101** | **0.2359** | **0.2917** | *0.6042* | *0.1042* | **0.2708** |

### Results on ShanghaiTech
| Method | gt_viou | tiou | viou | viou@0.3 | gt_viou@0.3 | viou@0.5 | gt_viou@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CG-STVG | 0.0404 | 0.4489 | 0.0261 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| TA-STVG | 0.0374 | 0.4594 | 0.0232 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| STCAT | 0.0374 | 0.4555 | 0.0195 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| PDTnet | 0.0307 | 0.3361 | 0.0116 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| TubeDETR (Baseline) | *0.3530* | **0.4797** | *0.2020* | *0.3333* | **0.7500** | **0.0417** | *0.1250* |
| **HLGA (Ours)** | **0.3631** | *0.4766* | **0.2055** | **0.3750** | **0.7500** | *0.0000* | **0.2083** |

## Acknowledgement
This repository is partly based on the open-source releases from [TubeDETR](https://github.com/antoyang/TubeDETR) and [CG-STVG](https://github.com/HengLan/CGSTVG). We sincerely thank the authors for their phenomenal contributions to the STVG community.

## Citation
⭐ If you find this repository useful, please consider giving it a star and citing our paper:

```bibtex
[TODO: Insert BibTeX citation block here once the paper is accepted or published on arXiv.]
```