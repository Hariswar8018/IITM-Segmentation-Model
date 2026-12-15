import spaces
import gradio as gr
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

# 1. Exact SimpleCNN class definition from notebook.ipynb
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# 2. Load trained weights
device = torch.device("cpu")
model = SimpleCNN(num_classes=4)
model.load_state_dict(torch.load("cnn_model.pth", map_location=device))
model.eval()

DEFECT_CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
infer_transform = transforms.Compose([
    transforms.Resize((128, 800)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@spaces.GPU
def predict_defect(image: Image.Image):
    if image is None:
        return {}
    img_tensor = infer_transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.sigmoid(model(img_tensor)).squeeze(0).tolist()
    return {cls: float(prob) for cls, prob in zip(DEFECT_CLASSES, probs)}

# 3. Custom CSS for clean card layout
custom_css = """
.info-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
    margin-bottom: 14px;
}
.info-card h3 {
    margin-top: 0;
    margin-bottom: 10px;
    font-size: 1.05rem;
    font-weight: 600;
}
.info-card ul {
    margin: 0;
    padding-left: 18px;
    font-size: 0.9rem;
    line-height: 1.7;
    color: #374151;
}
.header-box {
    text-align: center;
    margin-bottom: 24px;
}
.footer-box {
    text-align: center;
    margin-top: 24px;
    font-size: 0.85rem;
    color: #6b7280;
}
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    # Header
    gr.HTML("""
    <div class="header-box">
        <h1 style="font-size: 2.2rem; font-weight: 700; margin-bottom: 6px;">🔍 Industrial Surface Defect Detection</h1>
        <p style="font-size: 1rem; color: #4b5563; margin: 0;">
            Steel surface classification using <b>SimpleCNN (PyTorch)</b><br>
            Built as part of the <b>IIT Madras Intro to Deep Learning &amp; GenAI Project</b>
        </p>
    </div>
    """)

    with gr.Row():
        # Left Sidebar (Info Cards)
        with gr.Column(scale=1):
            gr.HTML("""
            <div class="info-card">
                <h3>📌 Model Overview</h3>
                <ul>
                    <li><b>Architecture:</b> 3-Block SimpleCNN</li>
                    <li><b>Input Size:</b> 128 × 800 (RGB)</li>
                    <li><b>Task:</b> Multi-Label Defect Detection</li>
                    <li><b>Classes:</b> 4 Defect Types</li>
                    <li><b>Framework:</b> PyTorch + Gradio</li>
                </ul>
            </div>

            <div class="info-card">
                <h3>🛠️ Defects Detected by Model</h3>
                <ul>
                    <li>🔹 <b>defect_a</b> — Surface Scratch</li>
                    <li>🔸 <b>defect_b</b> — Pitting / Inclusion</li>
                    <li>🔺 <b>defect_c</b> — Crack / Seam</li>
                    <li>🟩 <b>defect_d</b> — Patch / Scale</li>
                </ul>
            </div>

            <div class="info-card">
                <h3>🎓 Project Info</h3>
                <ul>
                    <li><b>Course:</b> Deep Learning &amp; Generative AI</li>
                    <li><b>Institution:</b> IIT Madras</li>
                    <li><b>Student:</b> Ayusman Samasi</li>
                    <li><b>Roll:</b> 22f3001XXX</li>
                    <li><b>Email:</b> 22f3001XXX@ds.study.iitm.ac.in</li>
                </ul>
            </div>
            """)

        # Right Main Panel (Upload + Button + Probabilities)
        with gr.Column(scale=2):
            img_input = gr.Image(type="pil", label="📷 Upload Steel Surface Image")
            predict_btn = gr.Button("🎯 Detect Defect", variant="secondary", size="lg")
            label_output = gr.Label(num_top_classes=4, label="📊 Prediction Probabilities")

    predict_btn.click(fn=predict_defect, inputs=img_input, outputs=label_output)

    # Footer
    gr.HTML("""
    <div class="footer-box">
        Built with ❤️ using PyTorch &amp; Gradio<br>
        <b>Ayusman Samasi • IIT Madras DL &amp; GenAI Project</b>
    </div>
    """)

demo.launch()