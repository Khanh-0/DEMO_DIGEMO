# Emotion Studio — Multimodal Emotion Recognition Demo

The application has two modes:

- **Real-time Demo:** upload a video, normalize the video, detect the active speaker using Light-ASD/YuNet, perform diarization, and run streaming emotion inference.
- **Model Testing:** upload a test dialogue, read CSV/timestamp metadata, run CRG-Net, DiGemo, and DMCER in parallel, then compare predictions with CSV labels.

## 1. Main Structure

```text
Graduation_Project/
├── README.md
├── requirements.txt
├── start_main_web.ps1
├── data/csv/                       # MELD CSV files
├── data/utterance_timestamps.csv  # timeline for merged MELD videos
├── checkpoints/iemocap/splits/iemocap_6class_split.csv
├── CRG3/checkpoints/
│   ├── meld.pt                    # MELD Real-time Demo
│   └── iemocap.pt
├── Dynamic-Multimodal-Causal-Graph-Framework-ERC/code/ # DMCER
├── DiGemo_1                       # DiGemo model
├── main/app.py                    # Flask entrypoint
├── main/static/                   # HTML/CSS/JS
├── main/offline/                  # Model Testing API
├── main/online_streaming/         # Real-time Demo API
├── main/predictors/               # CRG-Net, DiGemo, DMCER
├── main/adapters/                 # PKL dialogue adapters
├── main/runtime/                  # path/checkpoint configuration
└── docs/                          # project documentation
```

## 2. Requirements and Installation

- Windows 10/11, PowerShell, Python 3.10.
- FFmpeg available in `PATH`.
- NVIDIA/CUDA GPU is recommended; CPU execution is supported but slower.
- A Hugging Face token may be required for PyAnnote.

```powershell
cd E:\Do_an\DEMO\demo_meld
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
ffmpeg -version
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Check CUDA:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 3. Run the Application

```powershell
cd E:\Do_an\DEMO\demo_meld
.\start_main_web.ps1
```

The script runs `main/app.py` with:

```text
host = 0.0.0.0
port = 8000
```
## 4. Real-time Demo

Processing flow:

```text
Select Video → Analyze Video
→ FFmpeg normalization → 16 kHz audio
→ Diart/PyAnnote diarization
→ YuNet + Light-ASD
→ Whisper/emotion encoders
→ update playback and the results table
```

Real-time MELD uses the checkpoint:

```text
CRG3\checkpoints\meld.pt
```

This checkpoint is loaded in `main/online_streaming/emotion_stream.py`.

API:

```text
POST /api/online-stream/upload
GET  /api/online-stream/status/<job_id>
GET  /api/online-stream/video/<job_id>
```

An upload HTTP `200` response only means that a job was created. Read the JSON status because the job may change to `status=error`. When an error occurs, check:

```text
main/runs/online_streaming/<job_id>/traceback.txt
```

## 5. Model Testing

The **Model Testing** tab only selects a Dataset and video. It does not select individual models. The **Run 3 Models** button automatically performs:

```text
Upload → normalize → check CSV/timestamp
→ run CRG-Net, DiGemo, and DMCER in parallel
→ merge by utterance_id
→ color correct/incorrect predictions
→ show timing, accuracy, and label distribution
```

API:

```text
POST /api/offline/upload-video
POST /api/offline/check-file
POST /api/offline/predict-all
GET  /api/offline/video/<video_id>
```

### MELD

Upload a merged dialogue video, for example `dia0.mp4`, then enter `MELD Dialogue ID = 0`.

Metadata is read from:

```text
data\utterance_timestamps.csv
data\csv\test_sent_emo.csv
```

`start/end` must match the timeline of the merged dialogue video. Model Testing MELD uses a separate CRG-Net checkpoint:

```text
CRG3\checkpoints\meld_1.pt
```

The **Model Testing** path is configured in `main/runtime/config.py`. **Real-time Demo** and **Model Testing** intentionally use two different MELD checkpoints.

### IEMOCAP

Upload a real file from Session 5.


No Dialogue ID is required. The app reads the ID from the filename:

```text
Ses05F_impro01.avi → Ses05F_impro01
```

Then it reads:

```text
checkpoints\iemocap\splits\iemocap_6class_split.csv
```

## 7. Timing and Model Results

The three models run in parallel. Each model uses causal prefixes:

```text
utt1 → [utt1]
utt2 → [utt1, utt2]
utt3 → [utt1, utt2, utt3]
```

Each cell displays `emotion · infer_seconds`, for example `fru · 0.1840s`. The total model time is the sum of all prefix timings; it excludes upload, FFmpeg, CSV loading, checkpoint loading, and UI rendering.

## 8. CSV Export

The **Download CSV** button creates CSV files with a UTF-8 BOM so Excel reads Unicode correctly, standard CRLF line endings, and correct quoting for text containing commas, quotation marks, or newlines. Real-time Demo and Model Testing have separate export files.

## 9. Quick Check

Quick check:

```powershell
Invoke-WebRequest http://127.0.0.1:8000/ -UseBasicParsing
Invoke-WebRequest http://127.0.0.1:8000/css/figma.css -UseBasicParsing
Invoke-WebRequest http://127.0.0.1:8000/js/app.js -UseBasicParsing

$env:PYTHONPATH = "main"
python -c "from runtime.config import config; print(config.CRG3_MELD_CKPT, config.CRG3_MELD_CKPT.exists())"
```

