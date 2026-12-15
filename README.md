# 🔍 Industrial Surface Defect Detection & Segmentation

**IIT Madras | Deep Learning & Generative AI Project**  
**Author:** Ayusman Samasi (`22f3001994@ds.study.iitm.ac.in`)

🤗 **[HuggingFace Live Demo](https://huggingface.co/spaces/AyusmanSamasi/IITM-Segmentation-Model)** | 📄 **[Project Report](REPORT.md)**

---

## 📌 Project Overview

This project was developed as part of the **IIT Madras Deep Learning & Generative AI** course. It addresses **multi-label industrial steel surface defect detection and semantic segmentation** across four defect categories (`128 × 800` RGB images), comparing classification baselines against an attention-augmented U-Net segmentation architecture.

### 🛠️ Defect Classes
- 🔹 **`defect_a`** — Surface Scratch
- 🔸 **`defect_b`** — Pitting / Inclusion
- 🔺 **`defect_c`** — Crack / Seam
- 🟩 **`defect_d`** — Patch / Scale

---

## 🏆 Model Performance Summary

| Model | Task | Key Metric | Notes |
| :--- | :--- | :--- | :--- |
| **SimpleCNN** | Multi-Label Classification | Val Loss: `0.3440` · Val Acc: `0.5529` · Val F1: `0.1042` | 3-block CNN baseline (deployed in `app.py`) |
| **ImageLSTM** | Multi-Label Classification | Val Loss: `0.3690` · Val Acc: `0.5033` · Val F1: `0.0025` | Bidirectional LSTM sequential baseline |
| **U-Net (`efficientnet-b3` + `scSE`)** | Semantic Segmentation | Comp Score: `0.4946` · FG Dice: `0.5560` | Pretrained encoder + scSE attention + AMP |

---

## 🗂️ Repository Structure

```text
.
├── app.py               # Gradio inference app (SimpleCNN + cnn_model.pth)
├── cnn_model.pth        # Trained SimpleCNN weights
├── notebook.ipynb       # End-to-end training, evaluation & segmentation notebook
├── requirements.txt     # Python dependencies for inference app
├── README.md            # Project documentation
├── REPORT.md            # Detailed technical report
└── LICENSE              # MIT License
```

---

## 🧠 Models & Architecture

1. **SimpleCNN (`app.py` / `notebook.ipynb`)**
   - 3 convolutional blocks (`32 → 64 → 128` channels) with `BatchNorm2d`, `ReLU`, `MaxPool2d`, and `AdaptiveAvgPool2d((4, 4))`.
   - Classifier head with `Dropout(0.3)` and `BCEWithLogitsLoss`.
2. **ImageLSTM (`notebook.ipynb`)**
   - Bidirectional LSTM over image feature sequences for multi-label defect classification.
3. **U-Net with EfficientNet-B3 + scSE (`notebook.ipynb`)**
   - `segmentation_models_pytorch.Unet` using an ImageNet-pretrained `efficientnet-b3` encoder and `scse` (Spatial & Channel Squeeze-and-Excitation) decoder attention.
   - Trained with mixed precision (`torch.cuda.amp`), `SurfaceGuardLoss`, RLE mask encoding/decoding, morphological post-processing (`clean_mask_morphology`), and sample weighting (`get_sample_weight`) for class imbalance.

---

## 🚀 Deployment & Usage

The `SimpleCNN` model is deployed on HuggingFace Spaces using Gradio:
🔗 **Live Demo:** [https://huggingface.co/spaces/AyusmanSamasi/IITM-Segmentation-Model](https://huggingface.co/spaces/AyusmanSamasi/IITM-Segmentation-Model)

### Run Locally
```bash
pip install -r requirements.txt
python app.py
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

