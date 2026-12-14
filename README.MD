# Voice Clone TTS (StyleTTS + HiFi-GAN)

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.9-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9" />
  <img src="https://img.shields.io/badge/PyTorch-1.12-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 1.12" />
  <img src="https://img.shields.io/badge/StyleTTS-Acoustic%20Model-539BF5?style=flat-square" alt="StyleTTS" />
  <img src="https://img.shields.io/badge/HiFi--GAN-Vocoder-2EA44F?style=flat-square" alt="HiFi-GAN" />
  <img src="https://img.shields.io/badge/FastAPI-0.85-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
</p>

An end-to-end text-to-speech (TTS) and voice cloning pipeline built on **StyleTTS** and **HiFi-GAN**, featuring speech denoising (**DNS64**), phoneme conversion (`espeak-ng`), CPU/CUDA inference scripts, and a **FastAPI** serving endpoint.

---

## Research Context & System Overview

Developed as the speech synthesis and zero-shot voice-cloning component within my **Audio-Visual & Talking-Head Synthesis** research track (complementing [Hybrid-3DGS](https://github.com/christopherohit/Hybrid-3DGS) and [nerf_data_preprocessing](https://github.com/christopherohit/nerf_data_preprocessing)).

| Component | Implementation | Role |
| :--- | :--- | :--- |
| **Speech Denoising** | Facebook DNS64 (`denoiser_audio/`, `model_denoiser/`) | Cleans noisy reference voice samples prior to speaker style extraction |
| **G2P / Phonemizer** | `espeak-ng` | Converts target text into phoneme sequences |
| **Acoustic Model** | StyleTTS (`bin/`, `src/LibriTTS/`) | Generates style-conditioned mel-spectrograms from reference speaker audio |
| **Neural Vocoder** | HiFi-GAN (`hifi_gan/`) | Reconstructs high-fidelity `.wav` speech waveforms |
| **Serving Interface** | FastAPI (`main_API.py` · `POST /CloneAudio`) + Docker | Supports both CPU and CUDA inference (`inference.py`, `main_program.py`) |

---

## Pipeline Architecture

```mermaid
flowchart LR
    A[Target Text] --> B[Phonemizer / espeak-ng]
    C[Reference Audio] --> D[DNS64 Denoiser]
    D --> E[Style Encoder]
    B --> F[StyleTTS Acoustic Model]
    E --> F
    F --> G[Mel Spectrogram]
    G --> H[HiFi-GAN Vocoder]
    H --> I[Synthesized Speech .wav]
```

---

## Repository Structure

```text
Voice-Clone-TTS/
├── api/                     # FastAPI voice cloning service handlers
├── bin/                     # StyleTTS model loaders & helper components
├── data/                    # Dataset workspace
├── denoiser_audio/          # Intermediate denoised reference audio
├── document/                # Project reports, slides, and scripts
├── hifi_gan/                # HiFi-GAN neural vocoder implementation
├── model_denoiser/          # Denoiser weights / config
├── requestFile/             # Uploaded API request audio files
├── result/                  # Generated synthesized .wav outputs
├── src/LibriTTS/            # LibriTTS training & processing modules
├── Utils/                   # General utility helpers
├── crawl_data.ipynb         # Audio dataset crawling & prep (yt_dlp, moviepy)
├── Inference_LibriTTS.ipynb # Interactive LibriTTS inference notebook
├── main_API.py              # FastAPI server exposing POST /CloneAudio
├── main_program.py          # CLI inference script for sample audio inputs
├── inference.py             # Full CLI pipeline with DNS64 denoiser & CPU/CUDA toggle
├── requirement.txt          # Python dependencies
└── Dockerfile               # Container definition
```

---

## Environment Setup

### 1. Python & Conda Environment
This project targets **Python 3.9** (recommended via Conda):

```bash
conda create -n voice-clone python=3.9 -y
conda activate voice-clone
pip install -r requirement.txt
```

### 2. System Dependencies (`espeak-ng` & `ffmpeg`)
- **Linux (Ubuntu/Debian)**:
  ```bash
  sudo apt-get update && sudo apt-get install -y espeak-ng ffmpeg
  ```
- **Windows**: Install [espeak-ng (x64)](https://github.com/espeak-ng/espeak-ng/releases/download/1.51/espeak-ng-X64.msi) and ensure `ffmpeg` is on your `PATH` for `.mp3`/`.wav` conversion.

> **Tip:** Avoid spaces in your local project directory path, or quote paths when running shell commands.

---

## Usage

### Option 1: FastAPI Server (`main_API.py`)
Start the REST API service with Uvicorn:

```bash
# Linux / Windows
uvicorn main_API:app --host 0.0.0.0 --port 8040

# macOS
python3 -m uvicorn main_API:app --host 0.0.0.0 --port 8040
```

1. Open Swagger UI at `http://0.0.0.0:8040/docs`.
2. Expand **`POST /CloneAudio`** and click **Try it out**.
3. Provide the target `text` string and upload a reference audio `file`, then click **Execute**.
4. Download the synthesized audio response or inspect the `result/` directory.

### Option 2: Full CLI Inference with Denoising & CPU/CUDA (`inference.py`)
Run the end-to-end pipeline (includes Facebook DNS64 denoising and interactive device selection):

```bash
python inference.py
```

- When prompted, choose `cpu` or `cuda` (GPU/CUDA is recommended for faster synthesis; on CPU, keep reference audio around 20–40 seconds).
- Enter the input audio path and target text; outputs are written to `result/`.

### Option 3: Quick Sample CLI (`main_program.py`) & Notebooks
- **CLI**: Run `python main_program.py` and enter the target text and sample audio path.
- **Notebooks**: Use `crawl_data.ipynb` for dataset preparation and `Inference_LibriTTS.ipynb` for interactive LibriTTS experiments.

---

## References

- Li et al., *StyleTTS: A Style-Based Generative Model for Natural and Diverse Text-to-Speech Synthesis* (2022)
- Kong et al., *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis* (NeurIPS 2020)
- Defossez et al., *Real Time Speech Enhancement in the Waveform Domain (DNS64)* (Interspeech 2020)

---

## Contact & License

- **Contact**: `nhanht.18@grad.uit.edu.vn`
- **License**: MIT
