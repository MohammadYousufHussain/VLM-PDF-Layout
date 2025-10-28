import streamlit as st
import fitz  # PyMuPDF
from PIL import Image, ImageDraw
import io, os, base64, json
from huggingface_hub import InferenceClient

# -------------------------------------------------------------
# Streamlit setup
# -------------------------------------------------------------
st.set_page_config(page_title="VLM-based PDF Layout Analyzer - 2 Pass Refinement", layout="wide")
st.title("🧠 VLM-based PDF Layout Analyzer — 2-Pass Refinement")

# -------------------------------------------------------------
# Hugging Face Token
# -------------------------------------------------------------
hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    st.warning("⚠️ Hugging Face token not found. Please set HF_TOKEN in Streamlit Secrets or your environment.")
    st.stop()

# -------------------------------------------------------------
# Utility Functions
# -------------------------------------------------------------
def pdf_to_images(pdf_bytes, dpi=120):
    imgs = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    for p in doc:
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = p.get_pixmap(matrix=mat)
        im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        im.thumbnail((1000, 1000))
        imgs.append(im)
    return imgs


def pil_to_hf_block(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=40)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def run_qwen(msgs, token, model="Qwen/Qwen2.5-VL-72B-Instruct"):
    client = InferenceClient(provider="auto", token=token)
    out = client.chat.completions.create(model=model, messages=msgs, max_tokens=512)
    return out.choices[0].message["content"]


def parse_json(txt):
    try:
        s, e = txt.find("["), txt.rfind("]") + 1
        if s >= 0 and e > s:
            return json.loads(txt[s:e])
    except Exception:
        pass
    return []


def draw_boxes(img, dets):
    im = img.copy()
    d = ImageDraw.Draw(im)
    colors = {"header": "blue", "table": "green", "chart_area": "red"}
    for det in dets:
        try:
            x1, y1, x2, y2 = det["bbox"]
            t = det.get("type", "region")
            c = colors.get(t.split("_")[0], "red")
            d.rectangle([x1, y1, x2, y2], outline=c, width=3)
            d.text((x1 + 4, y1 + 4), t, fill=c)
        except Exception:
            continue
    return im

# -------------------------------------------------------------
# Qwen Analysis Functions
# -------------------------------------------------------------
def analyze_layout(img, token):
    msg = [{
        "role": "user",
        "content": [
            {"type": "text", "text":
                "Detect headers, tables, and charts on this page. "
                "Return JSON only: "
                "[{\"type\":\"header|table|chart_area\",\"bbox\":[x1,y1,x2,y2]}]."},
            pil_to_hf_block(img)
        ]
    }]
    return run_qwen(msg, token)


def refine_region(img, token):
    msg = [{
        "role": "user",
        "content": [
            {"type": "text", "text":
                "Refine the previously detected chart or table region. "
                "Expand or correct the bounding box to fully include all titles, x/y axis labels, and legends. "
                "Return JSON only: "
                "[{\"type\":\"refined_region\",\"bbox\":[x1,y1,x2,y2]}]."},
            pil_to_hf_block(img)
        ]
    }]
    return run_qwen(msg, token)

# -------------------------------------------------------------
# Document Selection / Upload
# -------------------------------------------------------------
st.sidebar.header("📄 Document Selection")

docs_dir = "docs"
os.makedirs(docs_dir, exist_ok=True)
existing_docs = [f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf")]

source = st.sidebar.radio("Choose document source:", ["Upload new", "Select existing"])

pdf_bytes = None
selected_doc_name = None

if source == "Upload new":
    uploaded_pdf = st.sidebar.file_uploader("📁 Upload a new PDF", type=["pdf"])
    if uploaded_pdf:
        pdf_bytes = uploaded_pdf.read()
        selected_doc_name = uploaded_pdf.name

elif source == "Select existing" and existing_docs:
    selected_doc = st.sidebar.selectbox("📚 Choose an existing document:", existing_docs)
    if st.sidebar.button("📂 Load Document"):
        st.session_state.clear()
        with open(os.path.join(docs_dir, selected_doc), "rb") as f:
            pdf_bytes = f.read()
        selected_doc_name = selected_doc

# -------------------------------------------------------------
# Main App Logic
# -------------------------------------------------------------
if pdf_bytes and hf_token:
    st.success(f"✅ Loaded: {selected_doc_name}")
    pages = pdf_to_images(pdf_bytes)
    st.info(f"Document has {len(pages)} pages.")
    st.markdown("---")

    for i, page in enumerate(pages, start=1):
        st.subheader(f"📄 Page {i}")
        col1, col2 = st.columns([1, 1])

        with col1:
            st.image(page, caption=f"Original Page {i}", use_container_width=True)

        with col2:
            key_dets = f"dets_{i}"

            # Pass 1: Layout detection
            if st.button(f"🎯 Run Pass 1 (Detect Layout) — Page {i}", key=f"p1_{i}"):
                with st.spinner("Running Qwen Pass 1..."):
                    raw = analyze_layout(page, hf_token)
                    dets = parse_json(raw)
                st.session_state[key_dets] = dets

            dets = st.session_state.get(key_dets, [])
            if dets:
                ann1 = draw_boxes(page, dets)
                st.image(ann1, caption="🩵 Pass 1 — Detected Layout", use_container_width=True)
                with st.expander(f"📦 Pass 1 JSON — Page {i}"):
                    st.json(dets)

                figs = [d for d in dets if d.get("type") in ["chart_area", "table"]]
                if figs:
                    opts = {f"{j+1}: {d['type']} {d['bbox']}": j for j, d in enumerate(figs)}
                    choice = st.selectbox("Select a figure to refine (Pass 2):",
                                          opts.keys(), key=f"sel_{i}")

                    if st.button(f"🔍 Run Pass 2 (Refine Selected Figure) — Page {i}", key=f"p2_{i}"):
                        idx = opts[choice]
                        det = figs[idx]
                        x1, y1, x2, y2 = det["bbox"]
                        w, h = page.size

                        # Reduced width padding, increased height padding
                        pad_x = int((x2 - x1) * 0.10)
                        pad_top = int((y2 - y1) * 0.25)
                        pad_bottom = int((y2 - y1) * 0.25)

                        x1 = max(0, x1 - pad_x)
                        x2 = min(w, x2 + pad_x)
                        y1 = max(0, y1 - pad_top)
                        y2 = min(h, y2 + pad_bottom)

                        expanded_bbox = [x1, y1, x2, y2]
                        crop = page.crop(expanded_bbox)

                        with st.spinner("Running Qwen Pass 2 refinement (boundary expansion)…"):
                            fine_raw = refine_region(crop, hf_token)
                            fine = parse_json(fine_raw)

                        if fine and len(fine) > 0 and "bbox" in fine[0]:
                            ref_bbox = fine[0]["bbox"]
                        else:
                            ref_bbox = expanded_bbox

                        refined_det = {
                            "type": det["type"],
                            "bbox": [
                                ref_bbox[0] + expanded_bbox[0],
                                ref_bbox[1] + expanded_bbox[1],
                                ref_bbox[2] + expanded_bbox[0],
                                ref_bbox[3] + expanded_bbox[1],
                            ],
                        }

                        dets.append(refined_det)
                        st.session_state[key_dets] = dets
                        ann2 = draw_boxes(page, dets)
                        st.image(ann2, caption="💚 Pass 2 — Refined Region (Expanded Boundaries)", use_container_width=True)
                        with st.expander(f"📦 Pass 2 JSON — Page {i}"):
                            st.json(dets)
                else:
                    st.info("No charts/tables detected for Pass 2.")
        st.markdown("---")

else:
    st.info("👆 Upload or select a PDF for layout analysis")

st.markdown("""
---
### 🧠 Notes
- Pass 2 uses **reduced width padding (10%)** and **increased height padding (25%)** to capture titles and x-axis labels.  
- “Upload new” appears above “Select existing”.  
- Loading a new document resets previous session data.  
- Hugging Face token must be set securely as `HF_TOKEN` in secrets or environment.
""")
