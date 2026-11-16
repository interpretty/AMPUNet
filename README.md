# AMPUNet

**AMPUNet: Hierarchical Attention Map Pyramid for Semantic Segmentation of Remote Sensing Images**  
Yang Yang, Wei Ao, Shunyi Zheng, Zhao Liu, and Yunni Wu. IEEE JSTARS, 2026.  
[Paper](https://doi.org/10.1109/JSTARS.2026.3656191)

AMPUNet uses a ResNet-50 encoder and three attention stages in the decoder.
The deepest stage computes dense attention. The next two stages refine
diagonal blocks and selected key columns while reusing coarse attention.

| Decoder | Config prefix | Architecture |
| --- | --- | --- |
| UNetFormer (default) | `ampunet_` | AMP with a local convolution branch, weighted skip fusion, and final feature refinement |
| UNet | `ampunet_unet_` | AMP in token attention and feed-forward blocks, with weighted skip fusion following AMMUNet |

The default head retains the parameter names and shapes of the original
AMPUNet configuration. The UNet variant has its own decoder parameters
and requires a checkpoint trained with the corresponding architecture.

## Installation

Install PyTorch and the compatible compiled MMCV package for your platform
and CUDA version. Use a clean checkout of
[MMSegmentation v1.2.2](https://github.com/open-mmlab/mmsegmentation/tree/v1.2.2)
and follow the [official installation guide](https://mmsegmentation.readthedocs.io/en/latest/get_started.html).
Install the upstream checkout with `pip install -v -e /path/to/mmsegmentation`.
The editable installation exposes the official base configurations used by
MMEngine. Keep this project and the upstream checkout as separate folders.

Run the commands below from the AMPUNet root. Set the upstream checkout
path and make the AMPUNet package importable.

```bash
export MMSEG_ROOT=/path/to/mmsegmentation
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

On Windows PowerShell:

```powershell
$env:MMSEG_ROOT = 'D:\path\to\mmsegmentation'
$env:PYTHONPATH = "$PWD;$env:PYTHONPATH"
```

## Data and experiments

Use the official `tools/dataset_converters` from the upstream checkout and
follow its [dataset preparation guide](https://mmsegmentation.readthedocs.io/en/latest/user_guides/2_dataset_prepare.html).
Place the converted data at these paths relative to the AMPUNet root.

| Dataset | Root | Classes | Training and evaluation |
| --- | --- | ---: | --- |
| Vaihingen | `data/vaihingen` | 6 | Official MMSegmentation `train` and `val`; the test command evaluates `val` |
| Potsdam | `data/potsdam` | 6 | Official MMSegmentation `train` and `val`; the test command evaluates `val` |
| LoveDA | `data/loveDA` | 7 | Official `train` and `val`; separate submission configs use `img_dir/test` |

The six training configs set 80,000 iterations, a batch size of 16 on one
GPU, and 512 × 512 training crops. They inherit the official SGD and PolyLR
schedule (base learning rate 0.01, momentum 0.9, weight decay 0.0005) and
the official dataset transforms. The article reports weight decay 0.0001
and a different augmentation recipe (discrete scaling, vertical and
horizontal flips, and random rotations). LoveDA evaluation uses the
official 1024 × 1024 resize and whole-image inference.

```bash
CONFIG=configs/ampunet_r50-d8_1xb16-80k_vaihingen-512x512.py
python "$MMSEG_ROOT/tools/train.py" "$CONFIG"
python "$MMSEG_ROOT/tools/test.py" "$CONFIG" /path/to/checkpoint.pth
```

On Windows PowerShell:

```powershell
$configPath = 'configs/ampunet_r50-d8_1xb16-80k_vaihingen-512x512.py'
python "$env:MMSEG_ROOT/tools/train.py" $configPath
python "$env:MMSEG_ROOT/tools/test.py" $configPath D:/path/to/checkpoint.pth
```

For the LoveDA challenge, run the upstream test tool with
`configs/ampunet_loveda_test.py` or `configs/ampunet_unet_loveda_test.py`
and the corresponding checkpoint. The official `IoUMetric` exporter writes
PNG files with label IDs 1–7 to `work_dirs/loveda_test`. Set the output
location with `--cfg-options test_evaluator.output_dir=work_dirs/my_predictions`.
The official test split has no local ground truth. Submit the masks to the
[LoveDA challenge](https://github.com/Junjue-Wang/LoveDA#dataset-and-contest).

## Attention modules

The operators are shared by both decoder variants in
[`ampunet/attention_map_pyramid.py`](ampunet/attention_map_pyramid.py).

| Paper component | Code | Operation |
| --- | --- | --- |
| BAM | `block_attention` | Compute attention within each aligned 2 × 2 block |
| CAM | `column_attention` | Refine the selected coarse key columns |
| Top-N IG | `top_n_index_generator` | Count the most frequent per-query argmax key indices, then select the top three by default |
| DCM | `dimension_correspond`, `restore_spatial_order` | Group spatial tokens for attention and restore their original order |
| CAW | `cross_layer_attention_weighting` | Scale refined attention by the inherited weight for that region |
| AMMM | `attention_map_merging` | Add block, column, and inherited contributions after multiplication by the values |

The implementation follows the existing checkpoint-compatible argmax
selection, also discussed in the paper's ablation section. The method
section describes a ranking by sums of attention weights. Merging is
performed in value space so the implementation can retain compact attention
maps throughout refinement.

## Acknowledgments and license

This repository builds on [MMSegmentation](https://github.com/open-mmlab/mmsegmentation),
[UNetFormer in GeoSeg](https://github.com/WangLibo1995/GeoSeg), and
[AMMUNet](https://github.com/interpretty/AMMUNet). The decoder includes
adapted UNetFormer components. The project uses [GPL-3.0](LICENSE) and
retains the original [OpenMMLab license](LICENSE-OpenMMLab) for its
Apache-2.0-derived portions.
