# app.py
from flask import Flask, render_template, request
import torch
import torch.nn as nn
import torchvision.utils as vutils
import base64
import io
from PIL import Image, ImageEnhance

app = Flask(__name__)

# --------------------
# GAN Generator Model
# --------------------
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(100, 64 * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(64 * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(64 * 8, 64 * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64 * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(64 * 4, 64 * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64 * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(64 * 2, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, input):
        return self.main(input)


# --------------------
# Load Generator
# --------------------
device = torch.device("cpu")
netG = Generator().to(device)
netG.eval()


def generate_xray(num_images=1, resolution=64, noise_level=1.0):
    """Generate synthetic X-rays and return as list of Base64 strings."""
    images = []
    for _ in range(num_images):
        noise = torch.randn(1, 100, 1, 1, device=device) * noise_level
        fake = netG(noise).detach().cpu()

        # Convert tensor → image
        img = vutils.make_grid(fake, normalize=True).numpy().transpose(1, 2, 0)
        img = (img * 255).astype("uint8")
        pil_img = Image.fromarray(img[:,:,0])  # grayscale

        # Enhance contrast to make it look more like X-ray
        enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = enhancer.enhance(1.5)

        if resolution > 64:
            pil_img = pil_img.resize((resolution, resolution), Image.LANCZOS)

        # Save to memory
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        buf.seek(0)

        # Encode as base64
        img_base64 = base64.b64encode(buf.read()).decode("utf-8")
        images.append(img_base64)
    return images


@app.route("/")
def index():
    img_data_list = generate_xray(1, 64, 1.0)
    return render_template("index.html", img_data_list=img_data_list)


@app.route("/generate", methods=['POST'])
def generate():
    num_images = int(request.form.get('num_images', 1))
    resolution = int(request.form.get('resolution', 64))
    noise_level = float(request.form.get('noise_level', 1.0))
    # Limit for efficiency
    num_images = min(num_images, 10)
    img_data_list = generate_xray(num_images, resolution, noise_level)
    return render_template("index.html", img_data_list=img_data_list)


if __name__ == "__main__":
    app.run(debug=True)
