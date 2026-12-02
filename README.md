[![arXiv](https://img.shields.io/badge/arXiv-2603.28322-B31B1B.svg)](https://arxiv.org/abs/2603.28322)


# SFDemorpher: Generalizable Face Demorphing for Operational Morphing Attack Detection


> Face morphing attacks compromise biometric security by creating document images that verify against multiple identities, posing significant risks from document issuance to border control. Differential Morphing Attack Detection (D-MAD) offers an effective countermeasure, particularly when employing face demorphing to disentangle identities blended in the morph. However, existing methods lack operational generalizability due to limited training data and the assumption that all document inputs are morphs. This paper presents SFDemorpher, a framework designed for the operational deployment of face demorphing for D-MAD that performs identity disentanglement within joint StyleGAN latent and high-dimensional feature spaces. We introduce a dual-pass training strategy handling both morphed and bona fide documents, leveraging a hybrid corpus with predominantly synthetic identities to enhance robustness against unseen distributions. Extensive evaluation confirms state-of-the-art generalizability across unseen identities, diverse capture conditions, and 13 morphing techniques, spanning both border verification and the challenging document enrollment stage. Our framework achieves superior D-MAD performance by widening the margin between the score distributions of bona fide and morphed samples while providing high-fidelity visual reconstructions facilitating explainability.
> 

## Overview
![SFDemorpher](assets/pipeline.png)

SFDemorpher detects face morphing attacks by performing identity disentanglement within joint StyleGAN latent and high-dimensional feature spaces, achieving state-of-the-art generalizability across unseen identities, diverse capture conditions, and multiple morphing techniques.

You can find the full paper on [arXiv](https://arxiv.org/abs/2603.28322).

## Installation
The framework has been validated using **Python 3.12** on Ubuntu 24.04 LTS. Inference can run on CPU, but training should be done on an NVIDIA GPU with **CUDA 12.9**.

- Git clone this repo:
    ```bash
    git clone https://github.com/Raul2718/SFDemorpher
    cd SFDemorpher
    ```

- Set up a virtual Python environment:
    ```bash
    python -m venv .venv
    ```

- Activate your virtual environment:
    ```bash
    source .venv/bin/activate
    ```

- Install PyTorch 
    - with CUDA 12.9 support (**NVIDIA GPU required**):
        ```bash
        pip install torch==2.8.0+cu129 \
            torchvision==0.23.0+cu129 \
            --index-url https://download.pytorch.org/whl/cu129
        ```
    - CPU-only:
        ```bash
        pip install torch==2.8.0 \
            torchvision==0.23.0 \
            --index-url https://download.pytorch.org/whl/cpu
        ```

- Install packages from `requirements.txt`:

  ```bash
  pip install -r requirements.txt
  ```

### Pre-trained Model Weights
To run the code, you must download the following pre-trained weights and place them in their respective destination paths within the project directory. 

**⚠️ Important Licensing Notice:** While the source code of this repository is provided under the [MIT License](LICENSE), the required third-party pre-trained weights are governed by their own specific licenses. Several of these models (e.g., StyleGAN2, AdaFace, ArcFace, and dlib) are restricted to **non-commercial or academic research only** due to the terms of the datasets they were trained on. 

| Model Link | Destination Path |
| :--- | :--- | 
| [**SFDemorpher**](https://huggingface.co/Raul2718/SFDemorpher/resolve/main/iteration_68000_0.6277.pt)  | `experiments/SFDemorpher/checkpoints/iteration_68000_0.6277.pt` | 
| [**BiRefNet**](https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-portrait-epoch_150.pth)  | `models/BiRefNet/BiRefNet-portrait-epoch_150.pth` |
| [**dlib**](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) | `models/dlib/shape_predictor_68_face_landmarks.dat` | 
| [**MTCNN**](https://github.com/timesler/facenet-pytorch/tree/master/data) | `models/mtcnn/checkpoints/`([`onet.pt`](https://github.com/timesler/facenet-pytorch/raw/master/data/onet.pt), [`pnet.pt`](https://github.com/timesler/facenet-pytorch/raw/master/data/pnet.pt), [`rnet.pt`](https://github.com/timesler/facenet-pytorch/raw/master/data/rnet.pt)) |
| [**SFE Inverter**](https://huggingface.co/AIRI-Institute/StyleFeatureEditor/resolve/main/pretrained_models/sfe_inverter_light.pt) | `models/psp/encoders/checkpoints/sfe_inverter_light.pt` |
| [**StyleGAN2 (.pkl)**](https://nvlabs-fi-cdn.nvidia.com/stylegan2/networks/stylegan2-ffhq-config-f.pkl) | `models/psp/stylegan2/checkpoints/stylegan2-ffhq-config-f.pkl` |
| [**StyleGAN2 (.pt)**](https://huggingface.co/AIRI-Institute/StyleFeatureEditor/resolve/main/pretrained_models/stylegan2-ffhq-config-f.pt) | `models/psp/stylegan2/checkpoints/stylegan2-ffhq-config-f.pt` |
| [**AdaFace**](https://drive.google.com/file/d/1dswnavflETcnAuplZj1IOKKP0eM8ITgT/view) | `models/face_recognition/adaface/checkpoints/adaface_ir101_webface12m.ckpt` |
| [**ArcFace**](https://1drv.ms/u/s!AhMqVPD44cDOhkPsOU2S_HFpY9dC) (optional) | `models/face_recognition/arcface/checkpoints/ArcFace.pth` |
| [**CurricularFace**](https://drive.google.com/open?id=1upOyrPzZ5OI3p6WkA5D5JFYCeiZuaPcp) (optional) | `models/face_recognition/curricularface/checkpoints/CurricularFace.pth` |
| [**StyleDemorpher encoder**](https://huggingface.co/Raul2718/SFDemorpher/resolve/main/styledemorpher/iterative_encoder/checkpoint_last.pth.tar) (optional) | `models/demorphers/styledemorpher/trained_models/iterative_encoder/checkpoints/checkpoint_last.pth.tar` |
| [**StyleDemorpher (StyleGAN2 morphs)**](https://huggingface.co/Raul2718/SFDemorpher/resolve/main/styledemorpher/demorpher_stylegan2/checkpoint_last.pth.tar) (optional) | `models/demorphers/styledemorpher/trained_models/demorpher_stylegan2/checkpoints/checkpoint_last.pth.tar` |
| [**StyleDemorpher (traditional morphs)**](https://huggingface.co/Raul2718/SFDemorpher/resolve/main/styledemorpher/demorpher_traditional/checkpoint_last.pth.tar) (optional) | `models/demorphers/styledemorpher/trained_models/demorpher_traditional/checkpoints/checkpoint_last.pth.tar` |

The StyleDemorpher weights are only needed to run inference with StyleDemorpher (`--model styledemorpher_stylegan2` or `--model styledemorpher_traditional`); the encoder is required for both.

## Data Preprocessing
Before training, all input images must be preprocessed through two steps: background removal and face alignment.

### Step 1: Background Removal ([BiRefNet](https://github.com/zhengpeng7/birefnet))
```bash
python -m utils.run_birefnet \
    --src /path/to/original/dataset/ \
    --dst /path/to/preprocessed/dataset/ \
    --batch-size 8 \
    --num-workers 4 \
    --device cuda:0
```

#### Arguments:
- `--src`: Source directory containing original images (scanned recursively)
- `--dst`: Destination directory for preprocessed images (structure preserved)
- `--batch-size`: Batch size for BiRefNet inference (default: 8)
- `--num-workers`: Number of data loading workers (default: 4)
- `--device`: Device for computation (e.g., `cuda:0` or `cpu`)
- `--image-size`: Resize dimensions before model (default: 1024 1024)
- `--background`: Background color for replacement (default: `#808080`)

### Step 2: Face Alignment ([FFHQ Protocol](https://github.com/nvlabs/ffhq-dataset))

```bash
python -m utils.align_images \
    --src /path/to/original/dataset/ \
    --dst /path/to/preprocessed/dataset/ \
    --batch_size 16 \
    --num_workers 4 \
    --output_size 1024 \
    --device cuda:0
```

#### Arguments:
- `--src`: Source directory containing original images (scanned recursively)
- `--dst`: Destination directory for aligned images (structure preserved)
- `--batch_size`: Batch size for processing (default: 16)
- `--num_workers`: Number of data loading workers (default: 4)
- `--output_size`: Output image size (default: 1024)
- `--transform_size`: Intermediate transform size (default: 4096)
- `--verify_tol`: Tolerance for landmark verification (default: 0.05)
- `--device`: Device for computation (e.g., `cuda:0` or `cpu`)

Both utilities automatically copy non-image files from source to destination and preserve the directory structure.

## Training

### Configuration
Edit the configuration file `configs/sfdemorpher_config.yaml` to set your dataset paths and training parameters.

See `configs/config_examples.yaml` for some parameter examples.

### Supported Datasets
The following datasets are supported out of the box:

| Dataset | Config Parameter |
|---------|-------------|
| [FLUXSynID](https://zenodo.org/records/15172770) | `fluxsynid_demorphing` | 
| [DemorphDB](https://link.springer.com/article/10.1007/s00138-025-01735-3) | `demorph_db_demorphing` | 
| [FRLL-Morphs](https://www.idiap.ch/en/scientific-research/data/frll-morphs) | `frll_morphs_demorphing` |
| [FEI Morph V2](https://miatbiolab.csr.unibo.it/fei-morph-dataset/) | `fei_morphs_demorphing` |
| [HNU-FM](https://ieeexplore.ieee.org/document/9707407) | `hnu_fm_morphs_demorphing` |

To add custom datasets, create a new dataset class in `datasets/datasets.py` following the existing implementations and register it with the `@datasets_registry.add_to_registry` decorator.

### Running Training
```bash
python -m scripts.train \
    exp.config_dir=configs \
    exp.config=sfdemorpher_config.yaml \
    model.device=cuda:0 \
    exp.name=SFDemorpher_example
```

#### Arguments:
- `exp.config_dir`: Directory containing configuration files
- `exp.config`: Configuration file name (YAML)
- `model.device`: Training device (e.g., `cuda:0`)
- `exp.name`: Experiment name (creates subdirectory under `experiments/`)

## Inference
SFDemorpher supports two inference modes: single-pair mode and batch mode.

### Single-Pair Mode
Process a single suspected document image with a trusted reference:

```bash
python -m runners.inference_runners \
    -s suspected_document.jpg \
    -t trusted_reference.jpg \
    -d ./output/ \
    --device cuda:0
```

### Batch Mode
Process multiple image pairs from a text file:

```bash
python -m runners.inference_runners \
    --pairs-file pairs.txt \
    -d ./output/ \
    --device cuda:0 \
    --batch-size 4 \
    --num-workers 2
```

#### Pairs File Format:
Text file where each line should contain two absolute paths separated by comma or space:
```
/path/to/suspected1.jpg,/path/to/trusted1.jpg
/path/to/suspected2.jpg /path/to/trusted2.jpg
/path/to/suspected3.jpg, /path/to/trusted3.jpg  (spaces after comma are OK)
```

#### Extra Arguments:
- `--no-preprocessing`: Skip BiRefNet background removal and FFHQ alignment. **Use this if images are already preprocessed for faster GPU-only inference**.
- `--similarity-score`: Return raw AdaFace cosine similarity score (-1 to 1) instead of mapped score.
- `--checkpoint`: Path to SFDemorpher checkpoint (default: uses path from `configs/paths.py`).
- `--model`: Demorphing model: `sfdemorpher` (default), `styledemorpher_stylegan2` or `styledemorpher_traditional`.

### Output Files

For each processed pair, the following files are saved:

1. **Demorphed Image** (`demorphed_<suspected>_by_<trusted>.jpg`): The reconstructed face image
2. **Score Report** (`demorphed_<suspected>_by_<trusted>_report.txt`): Text file containing:
	- Result classification (MORPH DETECTED / BONA FIDE)
	- Score
	- Processing Status

### Score Interpretation

**Without `--similarity-score` (default):**

- Score range: 0 to 1
- **Score < 0.5**: Classified as **Bona Fide** (same identity)
- **Score ≥ 0.5**: Classified as **Morph** (different identities)

**With `--similarity-score`:**

- Score range: -1 to 1 (raw cosine similarity)
- Higher values indicate higher similarity between demorphed image and trusted reference (less likely to be a morph)
- Threshold depends on the FRS configuration (default: ~0.331 for AdaFace)

## FLUXSynID Morphs

The FLUXSynID morphs generated for training SFDemorpher are available [here](https://drive.google.com/file/d/1fRlCLPtBZ8d_ecqnN33vSWqJpEqWHzct/view?usp=sharing). The archive contains the UTW-NS and UTW-StyleGAN morphs described in the paper.

## Citation

If you use this code or the SFDemorpher model in your research, please cite our paper:

```bibtex
@misc{ismayilov2026sfdemorpher,
      title={{SFDemorpher}: Generalizable Face Demorphing for Operational Morphing Attack Detection}, 
      author={Raul Ismayilov and Luuk Spreeuwers},
      year={2026},
      eprint={2603.28322},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2603.28322}, 
}
```
      
## Acknowledgments
The SFDemorpher framework was developed under the EINSTEIN project. The EINSTEIN project is funded by the European Union (EU) under G.A. no. 101121280 and UKRI Funding Service under IFS reference 10093453. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect the views of the EU/Executive Agency or UKRI. Neither the EU nor the granting authority nor UKRI can be held responsible for them.

![Funding Icon](assets/eu-funding-icon.png)
