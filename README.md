# 🎬 Mot2Lip-Hindi

**Hindi Lip-Sync AI Model** — Generate realistic lip-synced videos for Hindi speech.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces)

---

## 📖 Overview

Mot2Lip-Hindi is a fine-tuned version of [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) specifically optimized for **Hindi language** lip synchronization. Given a face image or video and Hindi audio, this model generates a video where the face naturally speaks the audio.

```
[Face Image/Video] + [Hindi Audio] → [Lip-Synced Video]
```

### ✨ Features

- 🇮🇳 **Hindi Optimized** — Fine-tuned specifically for Hindi speech patterns
- 🖥️ **CPU & GPU Support** — Works on both CPU and CUDA-enabled GPUs
- 🌐 **Hugging Face Ready** — Deployable to HF Spaces with Gradio interface
- 📦 **Easy to Use** — Simple Python API and command-line interface
- ☁️ **Cloud Training** — Ready for Google Colab and Kaggle

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/DhanushKenkiri/Mot2Lip-Hindi.git
cd Mot2Lip-Hindi

# Install dependencies
pip install -r requirements.txt

# Download face detection model (required)
# Place s3fd.pth in face_detection/detection/sfd/
```

### Run Inference

```bash
python hf_inference.py \
    --checkpoint checkpoints/wav2lip.pth \
    --face input_face.jpg \
    --audio hindi_speech.wav \
    --outfile output.mp4
```

### Launch Gradio Demo

```bash
python app.py
# Open http://localhost:7860 in your browser
```

---

## 📁 Project Structure

```
Mot2Lip-Hindi/
├── app.py                      # Gradio web interface
├── hf_inference.py             # Hugging Face compatible inference
├── train_hindi.py              # Training wrapper for Colab/Kaggle
├── preprocess.py               # Data preprocessing with guardrails
├── inference.py                # Original Wav2Lip inference
├── audio.py                    # Audio processing utilities
├── hparams.py                  # Hyperparameters
│
├── configs/
│   └── training_config.yaml    # Training configuration
│
├── scripts/
│   ├── validate_dataset.py     # Dataset validation
│   ├── extract_audio.py        # Audio extraction from videos
│   └── create_filelists.py     # Train/val split generator
│
├── models/
│   ├── wav2lip.py              # Wav2Lip model architecture
│   ├── syncnet.py              # SyncNet discriminator
│   └── conv.py                 # Convolution utilities
│
├── face_detection/             # S3FD face detection
├── checkpoints/                # Model checkpoints
├── data/                       # Dataset directory
├── filelists/                  # Train/val filelists
├── results/                    # Output videos
└── evaluation/                 # Evaluation scripts
```

---

## 🔧 Usage Guide

### 1. Dataset Preparation

#### Validate Your Dataset
```bash
python scripts/validate_dataset.py --data_root data/hindi --save_report
```

This checks:
- ✅ Video-audio file pairing
- ✅ Audio format (16kHz mono WAV)
- ✅ Video FPS (25 FPS)
- ✅ Reports missing or invalid samples

#### Extract Audio from Videos
```bash
python scripts/extract_audio.py \
    --video_dir data/hindi/videos \
    --audio_dir data/hindi/audios
```

### 2. Preprocessing

```bash
python preprocess.py \
    --data_root data/hindi/videos \
    --preprocessed_root data/hindi/preprocessed \
    --ngpu 1
```

**Guardrails included:**
- Skips frames with no detectable face
- Skips frames with multiple faces
- Enforces consistent 96x96 frame size
- Logs all skipped clips with reasons

### 3. Generate Filelists

```bash
python scripts/create_filelists.py \
    --preprocessed_root data/hindi/preprocessed \
    --output_dir filelists/hindi \
    --train_ratio 0.9
```

### 4. Training (Cloud)

**Google Colab / Kaggle:**
```bash
python train_hindi.py \
    --data_root data/hindi/preprocessed \
    --checkpoint_dir checkpoints/hindi \
    --batch_size 16 \
    --epochs 200
```

**Resume from checkpoint:**
```bash
python train_hindi.py \
    --data_root data/hindi/preprocessed \
    --resume
```

### 5. Inference

**Python API:**
```python
from hf_inference import run_inference

output = run_inference(
    checkpoint_path="checkpoints/wav2lip.pth",
    face_path="photo.jpg",
    audio_path="hindi_speech.wav",
    output_path="result.mp4",
    device="cpu"
)
```

**Command Line:**
```bash
python hf_inference.py \
    --checkpoint checkpoints/wav2lip.pth \
    --face video.mp4 \
    --audio speech.wav \
    --outfile result.mp4 \
    --cpu
```

---

## 🌐 Hugging Face Deployment

### Deploy to HF Spaces

1. Create a new Space on [Hugging Face](https://huggingface.co/new-space)
2. Select **Gradio** as the SDK
3. Upload these files:
   - `app.py`
   - `hf_inference.py`
   - `audio.py`
   - `models/` directory
   - `face_detection/` directory
   - `requirements_hf.txt` (rename to `requirements.txt`)
   - `checkpoints/wav2lip.pth`

4. Set environment variable:
   ```
   HF_CHECKPOINT=checkpoints/wav2lip.pth
   ```

---

## ⚙️ Configuration

### Training Config (`configs/training_config.yaml`)

```yaml
training:
  batch_size: 16        # Reduce to 8 for low VRAM
  epochs: 200
  learning_rate: 0.0001

hardware:
  num_gpus: 1
  num_workers: 4
```

### Preprocessing Guardrails (`preprocess.py`)

```python
SKIP_NO_FACE = True          # Skip frames with no face
SKIP_MULTIPLE_FACES = True   # Skip multi-face frames
MIN_FACE_SIZE = 48           # Minimum face size (pixels)
TARGET_FRAME_SIZE = 96       # Output face crop size
```

---

## 📊 Requirements

### System Requirements
- Python 3.7+
- FFmpeg (for audio/video processing)
- 8GB+ RAM recommended
- GPU optional (CUDA for faster inference)

### Python Dependencies
```
torch>=1.7.0
opencv-python>=4.5.0
numpy>=1.19.0
librosa>=0.8.0
scipy>=1.5.0
tqdm>=4.50.0
gradio>=3.0.0
pyyaml>=5.4.0
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## 🎯 Model Details

| Property | Value |
|----------|-------|
| Base Model | Wav2Lip |
| Language | Hindi (हिंदी) |
| Input Resolution | 96x96 (face crop) |
| Audio Format | 16kHz mono WAV |
| Video FPS | 25 |
| Framework | PyTorch |

---

## ⚠️ Ethical Use Guidelines

### ✅ Appropriate Uses
- Educational content creation
- Accessibility tools
- Creative and artistic projects
- Research purposes

### ❌ Prohibited Uses
- Creating misleading or deceptive content
- Impersonation without consent
- Political manipulation or misinformation
- Any illegal activities

**Please use this technology responsibly.**

---

## 🙏 Acknowledgements

- [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) — Original model by Prajwal et al.
- [SyncNet](https://github.com/joonson/syncnet_python) — Lip-sync discriminator
- [S3FD](https://github.com/sfzhang15/SFD) — Face detection

---

## 📄 Citation

If you use this project, please cite:

```bibtex
@inproceedings{prajwal2020lip,
  title={A Lip Sync Expert Is All You Need for Speech to Lip Generation In The Wild},
  author={Prajwal, K R and Mukhopadhyay, Rudrabha and Namboodiri, Vinay P and Jawahar, C V},
  booktitle={ACM Multimedia},
  year={2020}
}
```

---

## 📝 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Made with ❤️ for the Hindi-speaking community
</p>



