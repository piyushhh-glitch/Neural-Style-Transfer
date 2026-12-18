# NeuroBrush 🎨

<p align="center">
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python">
  </a>
  <a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  </a>
  <a href="https://flask.palletsprojects.com/">
    <img src="https://img.shields.io/badge/Flask-3.1.3-000000?logo=flask&logoColor=white" alt="Flask">
  </a>
  <a href="https://python-pillow.org/">
    <img src="https://img.shields.io/badge/Pillow-11.3.0-3776AB" alt="Pillow">
  </a>
  <a href="https://getbootstrap.com/">
    <img src="https://img.shields.io/badge/Bootstrap-5.3.0-7952B3?logo=bootstrap&logoColor=white" alt="Bootstrap">
  </a>
  <a href="https://gunicorn.org/">
    <img src="https://img.shields.io/badge/Gunicorn-Production_Server-499848" alt="Gunicorn">
  </a>
</p>

NeuroBrush is a web-based neural style-transfer application that transforms ordinary images into artistic creations using deep learning.

The application combines a content image with a style reference image using Adaptive Instance Normalization (AdaIN), a pretrained VGG feature encoder, and a learned image decoder.

**Live demo:** [neurobrush.duckdns.org](https://neurobrush.duckdns.org)

**Repository:** [Neural-Style-Transfer](https://github.com/piyushhh-glitch/Neural-Style-Transfer)

## Features

- Upload a content image.
- Upload a style reference image.
- Preview images directly in the browser.
- Transfer artistic styles using AdaIN.
- Adjust style strength with an alpha slider from `0.0` to `1.0`.
- Generate stylized images using a pretrained decoder.
- View the generated result inside the application.
- Download the final stylized image.
- Automatically use CUDA when a compatible GPU is available.
- Fall back to CPU execution when CUDA is unavailable.
- Includes sample images and comparison outputs.
- Responsive Flask frontend with Bootstrap styling.

## Screenshots and examples

### AdaIN architecture

![AdaIN architecture](adain_algo.png)

### Style-transfer comparison

![Style-transfer comparison](compare/comparison.png)

### Example stylized output

![Stylized Brad Pitt](examples/stylized_brad_pitt.jpg)

## How it works

1. The user uploads a content image and a style image.
2. The content image is resized and passed through the VGG encoder.
3. The style image is encoded into feature representations.
4. AdaIN aligns the channel-wise mean and variance of the content features with the style features.
5. Alpha blending controls how strongly the style is applied.
6. The decoder reconstructs the stylized image.
7. The generated image is saved in `static/uploads/` and displayed in the browser.

```text
Content Image + Style Image
            ↓
       VGG Encoder
            ↓
          AdaIN
            ↓
      Alpha Blending
            ↓
         Decoder
            ↓
     Stylized Image
```

## Technology stack

| Layer | Technology |
|---|---|
| Programming language | Python |
| Web framework | Flask |
| Forms and validation | Flask-WTF |
| Deep learning framework | PyTorch |
| Computer vision models | VGG encoder and learned decoder |
| Style-transfer method | Adaptive Instance Normalization |
| Image processing | Pillow and torchvision |
| Frontend | HTML, CSS, JavaScript, Bootstrap |
| Production server | Gunicorn |
| Model execution | CUDA when available, otherwise CPU |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/piyushhh-glitch/Neural-Style-Transfer.git
cd Neural-Style-Transfer
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows:

```powershell
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the application

```bash
python app.py
```

Open the application at:

```text
http://127.0.0.1:5000
```

## Project structure

```text
Neural-Style-Transfer/
├── app.py                         # Flask application entry point
├── requirements.txt               # Python dependencies
├── vgg_normalised.pth             # Pretrained VGG encoder weights
├── decoder_final.pth              # Pretrained decoder weights
├── adain_algo.png                 # AdaIN architecture diagram
├── procfile.txt                   # Production server configuration
│
├── templates/
│   └── index.html                 # Web interface
│
├── utils/
│   ├── model.py                   # VGG encoder and decoder definitions
│   └── utils.py                   # AdaIN and image-processing utilities
│
├── examples/                      # Example input and output images
├── compare/                       # Style-transfer comparison results
├── content/                       # Content image samples
├── style/                         # Style image samples
│
└── static/
    └── uploads/                   # Uploaded and generated images
```

## Supported image formats

The web application accepts:

- `.png`
- `.jpg`
- `.jpeg`

Uploaded images are converted to RGB before processing.

## References

- [Arbitrary Style Transfer in Real-Time with Adaptive Instance Normalization](https://arxiv.org/abs/1703.06868)
- [PyTorch](https://pytorch.org/)
- [Flask](https://flask.palletsprojects.com/)
- [Torchvision](https://pytorch.org/vision/stable/index.html)

## Author

Built by [Piyush Thakur](https://github.com/piyushhh-glitch) using Python, PyTorch, Flask, and Adaptive Instance Normalization.