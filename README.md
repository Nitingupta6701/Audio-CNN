# Audio CNN

![Audio CNN](thumbnail.png)

## Overview

Audio CNN is a deep learning environmental sound classification project built with PyTorch, FastAPI, and Next.js on the [ESC-50](https://github.com/karolpiczak/ESC-50) dataset (50 sound categories). It converts `.wav` audio clips into Mel Spectrograms and classifies them using a ResNet-style Convolutional Neural Network (`AudioCNN`), while an interactive React/Next.js dashboard visualizes the top predictions, waveform, input spectrogram, and internal feature maps across every residual block.

## Features

- 🧠 ResNet-style Audio CNN (`AudioCNN`) trained across 50 ESC-50 sound classes
- 🎼 Mel Spectrogram audio-to-image conversion in PyTorch
- 🎛️ Data augmentation with Mixup & Time/Frequency Masking
- ☁️ Free GPU training notebook (`train_colab.ipynb`) or local PyTorch training (`train.py`)
- 🚀 Local FastAPI inference server (`main.py`) with Pydantic validation
- 📊 Interactive Next.js, React, Tailwind CSS, and Shadcn UI dashboard
- 👁️ Internal CNN layer and residual block feature-map visualization
- 🌊 Real-time audio waveform and Mel Spectrogram visualization
- ⚙️ Optimized training with AdamW, label smoothing, OneCycleLR, and TensorBoard logging

## Demo

![Audio CNN Dashboard Demo](demo.png)

## Setup

Follow these steps to install and set up the project locally.

### Dataset (ESC-50)

Clone the [ESC-50 dataset](https://github.com/karolpiczak/ESC-50) into `ESC-50/` inside the project root:

```bash
git clone https://github.com/karolpiczak/ESC-50.git ESC-50
```

### Backend (Python + FastAPI)

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Train the model locally (or use `train_colab.ipynb` on Google Colab's free T4 GPU and place the downloaded `best_model.pth` into `models/best_model.pth`):

```powershell
.\.venv\Scripts\python.exe train.py
```

Run the local FastAPI inference server (`http://127.0.0.1:8000`):

```powershell
.\.venv\Scripts\python.exe main.py
```

### Frontend (Next.js)

Install dependencies and run the dashboard (`http://localhost:3000`):

```bash
cd audio-cnn-visualisation
npm install
npm run dev
```
