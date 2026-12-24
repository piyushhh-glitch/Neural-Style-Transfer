# NeuroBrush 🎨
### Neural Style Transfer Using Deep Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/AWS-FF9900?style=for-the-badge&logo=amazonaws&logoColor=white" alt="AWS">
  <img src="https://img.shields.io/badge/AdaIN-Neural%20Style%20Transfer-8D4942?style=for-the-badge" alt="AdaIN">
</p>

## About NeuroBrush

**NeuroBrush** is a deep learning-powered artistic image transformation application that allows users to turn ordinary photographs into visually expressive artworks by combining the content of one image with the artistic style of another.

Built using **PyTorch, Flask, and Adaptive Instance Normalization (AdaIN)**, the application provides an interactive web interface where users can upload images, experiment with artistic styles, control style intensity, and generate stylized outputs.

### What does NeuroBrush offer?

- **Arbitrary Style Transfer:** Apply different artistic styles to any compatible content image without training a separate model for every style.
- **Deep Feature Extraction:** Uses a pretrained VGG encoder to extract meaningful content and style representations.
- **Adaptive Instance Normalization:** Transfers artistic characteristics by aligning the channel-wise mean and variance of content features with style features.
- **Adjustable Style Strength:** Control the intensity of the artistic transformation using an alpha parameter.
- **Interactive Image Studio:** Upload content and style images through file selection or drag-and-drop.
- **Instant Image Preview:** Preview input images and generated artistic results directly in the browser.
- **Predefined Examples:** Explore sample content images, artistic references, and their corresponding stylized outputs.
- **GPU and CPU Support:** Automatically uses CUDA when a compatible GPU is available, with CPU fallback.

NeuroBrush brings deep learning-based artistic transformation into an accessible web application, making neural style transfer easy to experiment with.

**Live Demo:** [NeuroBrush](https://neurobrush.duckdns.org/)

**GitHub Repository:** [Neural-Style-Transfer](https://github.com/piyushhh-glitch/Neural-Style-Transfer)

---

## 🖥️ Application Preview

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

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

### 🖼️ Content Image Upload

Upload photographs that provide the structure and visual content for the generated artwork.

</td>
<td width="50%" valign="top">

### 🎨 Artistic Style Reference

Choose an artistic reference image to transfer its visual characteristics onto the content image.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🧠 Neural Style Transfer

Use AdaIN-based feature transformation to combine image content with artistic styles.

</td>
<td width="50%" valign="top">

### 🎚️ Adjustable Style Strength

Control the intensity of style transfer using an alpha slider ranging from `0.0` to `1.0`.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📂 Drag-and-Drop Upload

Upload content and style images by dragging files into the preview areas or browsing files.

</td>
<td width="50%" valign="top">

### 🖥️ Generated Image Preview

View the final stylized output directly in the application and download the generated artwork.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### ⚡ GPU Acceleration

Automatically uses CUDA for compatible NVIDIA GPUs and supports CPU-based execution.

</td>
<td width="50%" valign="top">

### 🖼️ Example Gallery

Explore predefined image combinations and compare original content with stylized results.

</td>
</tr>
</table>

---

## ⚙️ How It Works

<table>
<tr>
<td align="center" width="25%">

### 01

🖼️

**Image Input**

</td>
<td align="center" width="25%">

### 02

🧠

**Feature Extraction**

</td>
<td align="center" width="25%">

### 03

🎨

**Style Transfer**

</td>
<td align="center" width="25%">

### 04

✨

**Image Generation**

</td>
</tr>
</table>

1. **Image Input:** The user uploads a content image and a style reference image.
2. **Preprocessing:** Both images are resized and converted into tensors.
3. **Feature Extraction:** A pretrained VGG encoder extracts feature representations from the content and style images.
4. **Adaptive Instance Normalization:** AdaIN aligns the channel-wise mean and variance of content features with the style features.
5. **Alpha Blending:** The alpha parameter controls how strongly the artistic style is applied.
6. **Image Reconstruction:** A trained decoder reconstructs the stylized image from the transformed feature representations.
7. **Output Generation:** The final artwork is displayed in the web application and can be downloaded.

---

## 🧠 AdaIN Architecture

NeuroBrush uses **Adaptive Instance Normalization (AdaIN)** to perform arbitrary image style transfer.

The technique adapts content feature statistics to match the style feature statistics, enabling artistic style transfer without requiring a separately trained model for every style.

<p align="center">
  <img src="adain_algo.png" width="90%" alt="Adaptive Instance Normalization Architecture">
</p>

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

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Deep Learning | PyTorch, AdaIN, VGG |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript, Bootstrap |
| Image Processing | Pillow, Torchvision |
| Deployment | AWS EC2, Gunicorn |

---

## 🖼️ Supported Image Formats

The application supports the following image formats:

- `.jpg`
- `.jpeg`
- `.png`

Uploaded images are converted to RGB before processing.

---

## ☁️ Deployment

NeuroBrush is deployed on **AWS EC2** and publicly accessible through its custom DuckDNS domain.

### Deployment Components

- **AWS EC2:** Cloud infrastructure for hosting the application.
- **Ubuntu:** Server operating system.
- **Gunicorn:** Production WSGI server for the Flask application.
- **Caddy:** Reverse proxy and HTTPS configuration.
- **DuckDNS:** Domain configuration and DNS management.

**Live Application:** [NeuroBrush](https://neurobrush.duckdns.org/)

---

## 📚 References

- [Arbitrary Style Transfer in Real-Time with Adaptive Instance Normalization](https://arxiv.org/abs/1703.06868)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Torchvision Documentation](https://pytorch.org/vision/stable/index.html)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [AWS EC2 Documentation](https://docs.aws.amazon.com/ec2/)

---

## 👨‍💻 Author

**Piyush Thakur**

[GitHub](https://github.com/piyushhh-glitch)
