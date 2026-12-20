# NeuroBrush 🎨
### Neural Style Transfer Using Deep Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Flask-3.1.3-000000?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/AWS-EC2-FF9900?logo=amazonaws&logoColor=white" alt="AWS EC2">
  <img src="https://img.shields.io/badge/Bootstrap-5.3.0-7952B3?logo=bootstrap&logoColor=white" alt="Bootstrap">
  <img src="https://img.shields.io/badge/Gunicorn-Production_Server-499848" alt="Gunicorn">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

## Overview

**NeuroBrush** is a web-based Neural Style Transfer application that transforms ordinary images into artistic creations using deep learning.

It combines the content of one image with the artistic style of another using **Adaptive Instance Normalization (AdaIN)**, a pretrained VGG feature encoder, and a trained image decoder.

The application is built using Python, PyTorch, and Flask, and is deployed on an AWS EC2 instance.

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

- **Content Image Upload:** Upload an image to preserve its structure and content.
- **Style Reference Upload:** Choose an artistic image to apply its visual style.
- **Image Preview:** Preview uploaded images directly in the browser.
- **Drag and Drop:** Upload images using drag-and-drop or file selection.
- **Adaptive Instance Normalization:** Transfer artistic features from the style image to the content image.
- **Adjustable Style Strength:** Control the intensity of style transfer using an alpha slider from `0.0` to `1.0`.
- **Real-Time Processing:** Generate stylized images through the web application.
- **Output Preview:** View and download the generated image.
- **GPU Support:** Automatically uses CUDA when a compatible GPU is available, with CPU fallback.
- **Example Gallery:** Explore predefined content, style, and output examples.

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
3. **Feature Extraction:** A pretrained VGG encoder extracts feature representations from both images.
4. **AdaIN:** The content features are normalized and adapted using the channel-wise mean and variance of the style features.
5. **Alpha Blending:** The alpha parameter controls the strength of the transferred style.
6. **Decoding:** A trained decoder reconstructs the final stylized image.
7. **Output:** The generated image is saved and displayed in the web application.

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

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Neural Network Architecture | VGG Encoder + Decoder |
| Style Transfer Algorithm | Adaptive Instance Normalization (AdaIN) |
| Image Processing | Pillow, Torchvision |
| Backend | Flask |
| Cloud Deployment | AWS EC2 |
| Domain | DuckDNS |

---

## Supported Image Formats

The application supports:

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
- [Torchvision Documentation](https://pytorch.org/vision/stable/index.html)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [AWS EC2 Documentation](https://docs.aws.amazon.com/ec2/)

---

## Author

**Piyush Thakur**

[GitHub](https://github.com/piyushhh-glitch)

Built using Python, PyTorch, Flask, and Adaptive Instance Normalization.
