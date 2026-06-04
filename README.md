# AI-Enabled Missing Persons Identification System

A final year project that identifies missing persons from aged or degraded photographs using face recognition with AI-based image restoration.

## Overview

Missing persons cases often rely on old photographs. This system bridges the gap by:
1. **Restoring** degraded or low-quality query images using GFPGAN
2. **Matching** the restored face against a database of known persons using an ArcFace + Facenet512 ensemble
3. **Ranking** results by cosine similarity with a confidence threshold

![System Pipeline](docs/images/fig_3_1_pipeline.png)

## Pipeline

```
Query Photo (aged/degraded)
        ↓
  GFPGAN Restoration       ← test_gfpgan.py
        ↓
  Ensemble Embedding       ← ArcFace + Facenet512 (with flip TTA)
        ↓
  FAISS Cosine Search      ← against per-person templates
        ↓
  Top-K Ranked Results
```

## Results

| Metric | Value |
|--------|-------|
| Models used | ArcFace + Facenet512 (ensemble) |
| Detector | RetinaFace |
| Dataset | LFW (Labeled Faces in the Wild) |
| Confidence threshold | 35.0 |

![System Accuracy](results/system_accuracy.png)
![Age Progression Demo](results/cross_age_demo.png)

## Project Structure

```
├── src/
│   ├── Main.py                  # Main identification pipeline
│   ├── age_progression.py       # Age simulation module
│   ├── demo.py                  # Demo / visualization script
│   └── test_gfpgan.py           # GFPGAN image restoration
├── docs/
│   ├── AI_Missing_Persons_Report_v3_numbered.docx
│   ├── presentation.pptx
│   └── images/                  # Diagrams and figures
├── sample_images/               # Sample query images for testing
├── results/                     # Output screenshots
└── requirements.txt
```

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/ai-missing-persons-identification.git
cd ai-missing-persons-identification

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download large files (not included in repo)

**Dataset — LFW (Labeled Faces in the Wild)**
- Download from: https://www.kaggle.com/datasets/jessicali9530/lfw-dataset
- Extract as `lfw_funneled/` inside the `src/` directory

**GFPGAN model weights**
- `GFPGANv1.4.pth` → place in `src/gfpgan_models/`
  - Download: https://github.com/TencentARC/GFPGAN/releases
- `detection_Resnet50_Final.pth` and `parsing_parsenet.pth` → place in `src/gfpgan/weights/`
  - These are downloaded automatically when you install `gfpgan` via pip, or get from the GFPGAN repo

### 3. Run

```bash
cd src/

# Step 1: Restore the query image (run once per query photo)
python3 test_gfpgan.py

# Step 2: Build embeddings database (run once per dataset)
# On first run, Main.py builds embeddings_ensemble.pkl automatically

# Step 3: Run identification
python3 Main.py
```

To use your own query image, replace `src/ac.png` with your photo before running Step 1.

## Architecture

![Architecture](docs/images/fig_5_3_architecture.png)
![Use Case Diagram](docs/images/fig_5_1_usecase.png)

## Tech Stack

- **Face recognition**: DeepFace (ArcFace, Facenet512), RetinaFace
- **Image restoration**: GFPGAN v1.4
- **Similarity search**: FAISS
- **Deep learning**: TensorFlow / tf-keras
- **Computer vision**: OpenCV

## License

This project was developed as a final year academic project.
