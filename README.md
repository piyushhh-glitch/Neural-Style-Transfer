# NeuroBrush 🎨
### Neural Style Transfer Using Deep Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/AWS-FF9900?style=for-the-badge&logo=amazonaws&logoColor=white" alt="AWS">
</p>

NeuroBrush is a web-based **Neural Style Transfer** application that transforms ordinary images into artistic creations using deep learning.

It combines the content of one image with the artistic style of another using **Adaptive Instance Normalization (AdaIN)**, a pretrained VGG feature encoder, and a trained image decoder.

The application is built using Python, PyTorch, and Flask, and deployed on AWS EC2.

**Live Demo:** https://neurobrush.duckdns.org

**GitHub Repository:** https://github.com/piyushhh-glitch/Neural-Style-Transfer

---

## Application Preview

### 🎨 Artistic Gallery

Explore style-transfer examples and see how different artistic styles transform ordinary images.

<p align="center">
  <img src="docs/screenshots/gallery.webp" width="90%" alt="NeuroBrush Artistic Gallery">
</p>

### 🖌️ Your Artistic Studio

Upload a content image and a style reference, adjust the style strength, and generate your own artistic image.

<p align="center">
  <img src="docs/screenshots/studio.webp" width="90%" alt="NeuroBrush Artistic Studio">
</p>

---

## Features

- Upload content and style reference images.
- Preview uploaded images directly in the browser.
- Drag-and-drop image uploads.
- Transfer artistic styles using AdaIN.
- Adjust style intensity using an alpha slider (`0.0` to `1.0`).
- View and download generated images.
- CUDA GPU support with CPU fallback.
- Explore predefined style-transfer examples.

---

## How It Works

NeuroBrush uses **Adaptive Instance Normalization (AdaIN)** for arbitrary image style transfer.

### AdaIN Architecture

<p align="center">
  <img src="adain_algo.png" width="85%" alt="Adaptive Instance Normalization Architecture">
</p>

### Processing Pipeline

1. **Image Input:** The user uploads a content image and a style reference image.
2. **Preprocessing:** Images are resized and converted into tensors.
3. **Feature Extraction:** A pretrained VGG encoder extracts feature representations.
4. **AdaIN:** Content features are adapted using the channel-wise mean and variance of style features.
5. **Alpha Blending:** The alpha parameter controls the strength of the transferred style.
6. **Decoding:** A trained decoder reconstructs the stylized image.
7. **Output:** The generated image is displayed in the web application.

### Architecture Flow

```text
       Content Image       Style Image
              |                 |
              v                 v
          VGG Encoder       VGG Encoder
              |                 |
              v                 v
       Content Features    Style Features
              |                 |
              +--------+--------+
                       |
                       v
                     AdaIN
                       |
                       v
                Alpha Blending
                       |
                       v
                    Decoder
                       |
                       v
                Stylized Image
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Deep Learning | PyTorch, AdaIN, VGG |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript, Bootstrap |
| Image Processing | Pillow, Torchvision |
| Deployment | AWS EC2, Gunicorn |

---

## Supported Image Formats

- `.jpg`
- `.jpeg`
- `.png`

Uploaded images are converted to RGB before processing.

---

## Deployment

NeuroBrush is deployed on **AWS EC2** using:

- Ubuntu server environment
- Gunicorn as the production WSGI server
- Caddy as a reverse proxy
- DuckDNS for domain configuration
- HTTPS for secure access

**Live Application:** https://neurobrush.duckdns.org

---

## References

- [Arbitrary Style Transfer in Real-Time with Adaptive Instance Normalization](https://arxiv.org/abs/1703.06868)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [AWS EC2 Documentation](https://docs.aws.amazon.com/ec2/)

---

## Author

**Piyush Thakur**

[GitHub](https://github.com/piyushhh-glitch)