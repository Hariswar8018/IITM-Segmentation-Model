# Industrial Surface Defect Detection & Segmentation — Project Report

**Author:** Ayusman Samasi (`22f3001XXX@ds.study.iitm.ac.in`)  
**Institution:** IIT Madras — Deep Learning & Generative AI  
**Live Demo:** [HuggingFace Spaces — IITM-Segmentation-Model](https://huggingface.co/spaces/AyusmanSamasi/IITM-Segmentation-Model)

---

## 1. Problem Statement
Automated visual inspection of steel surfaces is critical in manufacturing to identify defects early and maintain quality control. This project tackles **multi-label defect classification** and **pixel-level semantic segmentation** on `128 × 800` RGB steel surface images across four defect types:
- `defect_a`: Surface Scratch
- `defect_b`: Pitting / Inclusion
- `defect_c`: Crack / Seam
- `defect_d`: Patch / Scale

---

## 2. Data Pipeline & Preprocessing
- **Train/Validation Split:** 80% training, 20% validation (stratified split for segmentation).
- **Image Preprocessing:** Resized to `128 × 800`, normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Mask Handling:** Run-Length Encoding (`rle_encode`) and Decoding (`rle_decode`) for `128 × 800` segmentation masks.
- **Class Imbalance:** Handled via per-sample weighting (`get_sample_weight`) in the segmentation dataloader.
- **Post-Processing:** Morphological mask cleaning (`clean_mask_morphology`) with per-class minimum pixel thresholds to reduce false-positive noise.

---

## 3. Model Architectures

### 3.1 SimpleCNN (Classification Baseline)
A lightweight 3-block convolutional neural network (`32 → 64 → 128` channels) with `BatchNorm2d`, `ReLU`, `MaxPool2d`, and `AdaptiveAvgPool2d((4, 4))`, followed by a fully connected classifier (`Dropout(0.3)`) trained with `BCEWithLogitsLoss`.

### 3.2 ImageLSTM (Sequential Baseline)
A Bidirectional LSTM (`ImageLSTM`) treating spatial image features as a sequence, trained with `BCEWithLogitsLoss`.

### 3.3 U-Net with EfficientNet-B3 + scSE (Segmentation)
Built with `segmentation_models_pytorch.Unet`:
- **Encoder:** `efficientnet-b3` (ImageNet-pretrained)
- **Decoder Attention:** `scse` (Concurrent Spatial and Channel Squeeze & Excitation)
- **Loss Function:** Custom `SurfaceGuardLoss`
- **Training:** Mixed precision (`torch.cuda.amp.GradScaler` & `autocast`), `lr=5e-4`, early stopping (`patience=10`).

---

## 4. Experimental Results

| Model | Validation Loss | Other Metrics |
| :--- | :--- | :--- |
| **SimpleCNN** | `0.3440` | Val Acc: `0.5529`, Val F1: `0.1042` |
| **ImageLSTM** | `0.3690` | Val Acc: `0.5033`, Val F1: `0.0025` |
| **U-Net (`efficientnet-b3` + `scSE`)** | `0.9408` | Comp Score: `0.4946`, FG Dice: `0.5560`, FP: `0.3514`, Empty: `0.3514` |

*(Note: Metrics above reflect the logged 1-epoch runs in `notebook.ipynb`.)*

---

## 5. Deployment
The `SimpleCNN` model (`cnn_model.pth`) is deployed as an interactive **Gradio** web application (`app.py`) on HuggingFace Spaces:  
[https://huggingface.co/spaces/AyusmanSamasi/IITM-Segmentation-Model](https://huggingface.co/spaces/AyusmanSamasi/IITM-Segmentation-Model)

