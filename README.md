# Audio CNN

![alt text](thumbnail.png)

[Link to video](https://youtu.be/KLYfwigQPuY)

[Discord and more](https://www.andreastrolle.com/)

## Overview

Hi 🤙 In this video, you'll learn to train and deploy an audio classification CNN from scratch with PyTorch. I'll cover all the required concepts, so no prior experience is needed. The model will classify sounds like a dog barking or birds chirping from an audio file. You'll work with advanced techniques like Residual Networks (ResNet), data mixing, and Mel Spectrograms to build a robust training pipeline. Afterwards, we'll build a dashboard using Next.js and React to upload audio and visualize the model's internal layers to see what it "sees". The project uses Python, PyTorch, Next.js, React, and Tailwind, based on the T3 Stack. You can build along with me from start to finish. All services used are 100% free for you to use.

## Features:

- 🧠 Deep Audio CNN for sound classification
- 🧱 ResNet-style architecture with residual blocks
- 🎼 Mel Spectrogram audio-to-image conversion
- 🎛️ Data augmentation with Mixup & Time/Frequency Masking
- ⚡ Serverless GPU inference with Modal
- 📊 Interactive Next.js & React dashboard
- 👁️ Visualization of internal CNN feature maps
- 📈 Real-time audio classification with confidence scores
- 🌊 Waveform and Spectrogram visualization
- 🚀 FastAPI inference endpoint
- ⚙️ Optimized training with AdamW & OneCycleLR scheduler
- 📈 TensorBoard integration for training analysis
- 🛡️ Batch Normalization for stable & fast training
- 🎨 Modern UI with Tailwind CSS & Shadcn UI
- ✅ Pydantic data validation for robust API requests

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
