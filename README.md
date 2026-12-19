# VisionSense AI

A voice-first assistant that describes images and scenes aloud for blind and low-vision users.
Developed as a two-person final year project.

## What it does
- Describes an uploaded image, a camera photo, or a video (first frame) using the **BLIP** image-captioning model
- Reads the description aloud with **gTTS** (text-to-speech)
- Accepts spoken commands (Image Mode, Video Mode, Camera Mode, Analyze, Repeat, Help, Logout) via **SpeechRecognition**
- Simple username/password login (SHA-256 hashed, stored locally in `users.json`)

## How it works
1. **Vision:** `Salesforce/blip-image-captioning-base` generates a caption.
2. **Voice in:** a recorded or uploaded audio command is transcribed with Google Speech Recognition.
3. **Voice out:** the description is converted to speech and auto-played in the browser.

## Research notebooks (`notebooks/`)
Run on Google Colab (a GPU is recommended).

| Notebook | Content |
|---|---|
| `BLIP_Images.ipynb` | BLIP captioning, plus a small BLEU / METEOR / ROUGE evaluation |
| `BLIP_With_LLM.ipynb` | BLIP caption refined by Mistral-7B-Instruct into a detailed description for a blind user (surroundings, objects, hazards), then spoken aloud |
| `BLIP2_VIdeo.ipynb` | Video: 10 frames sampled and captioned with BLIP-2 (OPT-2.7B) |
| `BLIP2_Video_With_LLM.ipynb` | Video captions combined and refined by Mistral-7B-Instruct, then spoken aloud |

## Current limitations
- The Streamlit app uses BLIP only. The LLM refinement step is currently in the notebooks.
- Video mode in the app analyzes only the first frame; multi-frame sampling is in the notebooks.
- Voice commands use recorded or uploaded audio rather than a live microphone stream.
- Captions can be wrong; do not rely on this for safety-critical decisions.

## Run the app
```bash
pip install -r requirements.txt
streamlit run app.py
```
