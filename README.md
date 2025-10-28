# 🧠 VLM-based PDF Layout Analyzer — 2-Pass Refinement

This Streamlit app uses **Qwen2.5-VL** (a Vision-Language Model) via the **Hugging Face Inference API**  
to perform intelligent **PDF layout analysis**. It detects headers, tables, and charts on each page,  
then performs a **second refinement pass** to expand detected regions — ensuring chart titles, legends,  
and axis labels are fully captured.

---

## 🚀 Features

- 📁 **PDF Upload or Selection** – Upload new documents or pick from existing ones.
- 📄 **Page-by-Page Layout Detection** – Detect headers, tables, and charts.
- 🔍 **Two-Pass Refinement** – Expands bounding boxes for charts/tables to include missing elements.
- 🎨 **Visual Overlay** – Bounding boxes are drawn directly on the page image.
- 🔐 **Secure Token Handling** – Uses Hugging Face API token stored via Streamlit Secrets.

---

## 🧩 Tech Stack

| Component | Purpose |
|------------|----------|
| **Streamlit** | Web interface for interactive document analysis |
| **PyMuPDF (`fitz`)** | Converts PDF pages into images |
| **Pillow (PIL)** | Image manipulation and drawing bounding boxes |
| **Hugging Face Hub** | Connects to Qwen2.5-VL for layout reasoning |
| **Qwen/Qwen2.5-VL-72B-Instruct** | Vision-Language Model for figure and text structure understanding |

---

## 🛠️ Installation

Clone this repository and install dependencies:

```bash
git clone https://github.com/MohammadYousufHussain/VLM-PDF-Layout.git
cd vlm-pdf-layout-analyzer
pip install -r requirements.txt
