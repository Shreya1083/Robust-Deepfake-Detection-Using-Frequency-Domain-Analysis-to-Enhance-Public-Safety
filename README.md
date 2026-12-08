
# 🔍 VeriFrame
### Robust Deepfake Detection Using Frequency Domain Analysis to Enhance Public Safety

VeriFrame is a deepfake detection application designed to analyze facial images using **CNN-based spatial features and frequency-domain analysis**.

The system combines deep learning with image signal analysis to examine visual patterns and frequency characteristics that may be associated with manipulated media. It provides REAL / DEEPFAKE classification along with visual analysis to help users understand how an image was examined.

The project is developed as a college mini project for academic and research purposes.

---

## 📋 Project Overview

Deepfake images and videos can be used to manipulate digital identity, spread misinformation and undermine trust in visual media.

VeriFrame explores a multi-domain approach to deepfake detection by analyzing both spatial information and frequency-domain characteristics of facial images.

The current implementation includes an image detection pipeline, CNN-based classification, FFT and DWT analysis, visual explanations, user authentication and detection history.

---

## ✨ Features

| Feature | Description | Status |
|---|---|---|
| Image Detection | Upload an image and classify it as REAL or DEEPFAKE | Implemented |
| Face Extraction | Detect and extract facial regions using OpenCV | Implemented |
| CNN Spatial Analysis | ResNet18-based spatial feature extraction and classification | Implemented |
| Grad-CAM Visualization | Visualize image regions influencing the CNN prediction | Implemented |
| FFT Frequency Analysis | Analyze frequency spectrum and frequency-band characteristics | Implemented |
| DWT Wavelet Analysis | Analyze image details using Haar wavelet decomposition | Implemented |
| Detection Results | Display prediction probabilities and image analysis | Implemented; UI verification ongoing |
| User Authentication | Sign-up, login and protected application pages | Implemented |
| Detection History | Store and retrieve user-specific detection records | Implemented |
| Feature Fusion | Combine CNN, FFT and DWT numerical features | In progress |
| Video Detection | Analyze video frames for deepfake detection | Planned |
| Robustness Evaluation | Evaluate performance under compression, blur, noise and resizing | Planned |

---

## ⚙️ Detection Approach

VeriFrame uses a multi-stage image analysis pipeline.

```text
                 Input Image
                      |
                      v
              Image Preprocessing
                      |
                      v
          Face Detection and Extraction
                      |
             +--------+--------+
             |                 |
             v                 v
       CNN Spatial       Frequency Analysis
         Analysis              |
             |            +----+----+
             |            |         |
             v            v         v
          ResNet18        FFT       DWT
             |            |         |
             +------------+---------+
                          |
                          v
                    Feature Fusion
                    (In Progress)
                          |
                          v
                 REAL / DEEPFAKE
                     Prediction
                          |
                          v
                    Visual Analysis
```

### 1. CNN Spatial Feature Analysis

The CNN branch uses **ResNet18** to learn spatial representations from facial images.

Convolutional features are used to identify visual patterns that may help distinguish genuine images from manipulated images.

Grad-CAM is used to generate a heatmap and overlay showing regions that influenced the CNN prediction. This visualization provides model interpretability and is not standalone proof that an image is real or fake.

### 2. FFT Frequency Analysis

The Fast Fourier Transform (FFT) converts image information into the frequency domain.

The frequency analysis examines characteristics such as:

- Frequency magnitude spectrum
- Frequency-band energy
- Low, mid and high-frequency distribution
- High-frequency energy ratio
- Radial power spectrum
- Spectral statistics

The analysis provides a visual representation of the frequency characteristics of the uploaded image.

### 3. DWT Wavelet Analysis

The Discrete Wavelet Transform (DWT) provides multi-resolution analysis of image details.

The current implementation uses a 2D Haar wavelet decomposition and produces four sub-bands:

| Sub-band | Description |
|---|---|
| LL | Approximation component |
| LH | Horizontal detail |
| HL | Vertical detail |
| HH | Diagonal detail |

Numerical wavelet features and sub-band visualizations are generated for image analysis.

### 4. Feature Fusion

The planned fusion model combines:

- CNN spatial features
- FFT numerical features
- DWT numerical features

The fusion model is being developed and evaluated against the CNN-only baseline. Its effectiveness will be determined using measured evaluation results.

---

## 📂 Dataset

The project uses **FaceForensics++ (FF++)**, with the C23 compression setting, for deepfake detection research.

The dataset contains genuine and manipulated facial videos from which face crops are extracted for model training and evaluation.

Dataset preparation includes:

- Face extraction and preprocessing
- REAL / FAKE label verification
- Dataset quality checks
- Source-video and actor-aware data splitting
- Train, validation and test separation
- Dataset verification grids

Additional dataset expansion and model evaluation are in progress.

Dataset files are not included in this repository because of their size and dataset access and usage conditions.

Refer to the official [FaceForensics++ repository](https://github.com/ondyari/FaceForensics) for dataset information and access instructions.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Deep Learning | PyTorch, ResNet18 |
| Computer Vision | OpenCV |
| Frequency Analysis | NumPy, FFT |
| Wavelet Analysis | PyWavelets |
| Model Evaluation | Scikit-learn |
| Backend | Python, FastAPI |
| Frontend | React, Vite |
| Database | MongoDB |
| Model Explainability | Grad-CAM |

---

## 🏗️ Application Architecture

```text
              React + Vite Frontend
                       |
                       v
                    FastAPI
                       |
              +--------+--------+
              |                 |
              v                 v
        Image Detection    Authentication
              |                 |
              v                 v
         CNN / FFT / DWT     MongoDB
              |
              v
         Prediction and
         Visual Analysis
              |
              v
         Detection History
```

The frontend communicates with the FastAPI backend through REST API endpoints.

MongoDB is used for user authentication data and detection history.

---

## 📁 Project Structure

```text
VeriFrame/
│
├── backend/
│   ├── main.py
│   └── routes/
│       ├── image_routes.py
│       ├── frequency_routes.py
│       └── ...
│
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   ├── components/
│   │   └── ...
│   ├── package.json
│   └── ...
│
├── src/
│   ├── detector.py
│   ├── preprocessing.py
│   ├── face_extraction.py
│   ├── frequency.py
│   ├── wavelet.py
│   ├── gradcam.py
│   └── feature_fusion.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── splits/
│   └── quarantine_cartoon_dataset/
│
├── models/
│   └── checkpoints/
│
├── scripts/
├── tests/
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or compatible version
- Node.js and npm
- MongoDB
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Shreya1083/Robust-Deepfake-Detection-Using-Frequency-Domain-Analysis-to-Enhance-Public-Safety.git

cd Robust-Deepfake-Detection-Using-Frequency-Domain-Analysis-to-Enhance-Public-Safety
```

### 2. Create a Python Virtual Environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Backend Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start MongoDB

Ensure MongoDB is running locally or configure the application to use your MongoDB connection.

### 5. Start the FastAPI Backend

From the project root:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend API documentation:

[http://127.0.0.1:8000/api/docs](http://127.0.0.1:8000/api/docs)

### 6. Start the Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the frontend at:

[http://localhost:5173](http://localhost:5173)

---

## 📊 Model Evaluation

The project evaluates deepfake detection using metrics such as:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- False Positive Rate (FPR)
- False Negative Rate (FNR)

The initial ResNet18 baseline was evaluated on a held-out test set and achieved:

| Metric | Baseline |
|---|---:|
| Accuracy | 64.00% |
| ROC-AUC | 0.6288 |
| F1-score | 59.09% |
| False Positive Rate | 24.00% |
| False Negative Rate | 48.00% |

The model is currently undergoing dataset expansion, retraining and evaluation. These baseline results are not a claim of final system performance.

Future model comparisons will use held-out evaluation data and report measured results.

---

## 🗺️ Development Roadmap

| Phase | Milestone | Status |
|---|---|---|
| 1 | Project setup and preprocessing pipeline | Completed |
| 2 | FFT and DWT analysis | Implemented |
| 3 | CNN spatial feature extraction | Implemented |
| 4 | React frontend and FastAPI backend | Implemented |
| 5 | Authentication and detection history | Implemented |
| 6 | Dataset correction and expansion | In progress |
| 7 | Improved CNN training and evaluation | In progress |
| 8 | Threshold calibration and model comparison | Next |
| 9 | CNN + FFT + DWT feature fusion | Planned |
| 10 | Final image analysis result integration | In progress |
| 11 | Video deepfake detection | Planned |
| 12 | Robustness testing and final evaluation | Planned |

---

## ⚠️ Limitations

- Deepfake detection is not guaranteed to be accurate for every image.
- Model performance depends on dataset quality and the types of manipulations represented during training.
- Grad-CAM and frequency visualizations provide analysis evidence but do not independently prove authenticity.
- Generalization to unseen deepfake generation methods requires further evaluation.
- The final fusion model and video detection pipeline are still under development.

---

## 📄 License

This project is developed as a college mini project for academic purposes.

Dataset usage is subject to the terms and conditions of the respective dataset providers.

---

## 🙏 Acknowledgements

- [FaceForensics++](https://github.com/ondyari/FaceForensics)
- PyTorch
- OpenCV
- PyWavelets
- FastAPI
- React
- MongoDB

---

## 👥 Contributors

This project was developed collaboratively as a college mini project.

| Name | Contribution |
|---|---|
| Shrinkhala Prasad | Project development and implementation |
| Shreya Shivanand Itagi | Project development and implementation |
