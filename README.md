# Synthetic X-ray Generator (GAN)

This project is a web application for generating synthetic X-ray images using a simple Generative Adversarial Network (GAN) built with PyTorch and served via Flask.

## Features
- Generate synthetic grayscale X-ray images with customizable resolution and noise level
- User-friendly web interface for image generation
- Adjustable parameters: number of images, resolution, and noise level
- Images are generated on-the-fly and displayed in the browser

## Project Structure
```
app.py                # Flask app and GAN generator logic
static/style.css      # CSS for web UI
templates/index.html  # Main HTML template
```

## Requirements
- Python 3.7+
- Flask
- torch
- torchvision
- Pillow

Install dependencies with:
```bash
pip install flask torch torchvision pillow
```

## Usage
1. Run the Flask app:
   ```bash
   python app.py
   ```
2. Open your browser and go to [http://127.0.0.1:5000/](http://127.0.0.1:5000/)
3. Use the form to generate synthetic X-ray images.

## Notes
- The GAN generator is randomly initialized and does not load a pre-trained model, so images are random noise with X-ray-like contrast.
- For demonstration/educational purposes only.

## License
MIT License
