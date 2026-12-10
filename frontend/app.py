import csv
import io
import logging
import zipfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageColor, ImageOps, UnidentifiedImageError

from model import CLASSES, COLORS, SIZE, Inspector, rle_encode

ASSETS = Path(__file__).with_name("assets")
LABELS = [f"Defect {label[-1].upper()}" for label in CLASSES]
FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}
SAMPLES = {
    "Scratch": "scratch.png",
    "Spots": "spots.png",
    "Band": "band.png",
    "Clean": "clean.png",
}


def sample_pack():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in SAMPLES.values():
            archive.write(ASSETS / "samples" / name, name)
    return buffer.getvalue()

st.set_page_config(page_title="SurfaceGuard", layout="wide")
st.html(ASSETS / "workspace.css")


@st.cache_resource(show_spinner=False)
def load_inspector():
    return Inspector()


def read_strip(data):
    """Return an oriented preview, model input and the fitted image bounds."""
    with Image.open(io.BytesIO(data)) as raw:
        if raw.format not in FORMATS:
            raise ValueError("Use a JPEG, PNG, WebP, BMP or TIFF image.")
        if raw.width * raw.height > 24_000_000:
            raise ValueError("This photo exceeds 24 megapixels. Export a smaller copy and try again.")
        if getattr(raw, "n_frames", 1) != 1:
            raise ValueError("Export a single frame of this image and try again.")
        image = ImageOps.exif_transpose(raw)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, "#808080"), rgba)
        dimensions = image.size
        width, height = SIZE[::-1]
        scale = min(width / image.width, height / image.height)
        fitted_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        fitted = image.convert("L").resize(fitted_size, Image.Resampling.LANCZOS)
        left = (width - fitted.width) // 2
        top = (height - fitted.height) // 2
        right, bottom = left + fitted.width, top + fitted.height
        strip = np.pad(np.asarray(fitted), ((top, height - bottom), (left, width - right)), mode="edge")
        preview = image.convert("RGB")
        preview.thumbnail((1600, 1100), Image.Resampling.LANCZOS)
        return preview, strip, dimensions, (left, top, right, bottom)


def overlay(preview, masks, bounds, visible, opacity):
    left, top, right, bottom = bounds
    frame = np.array(preview, dtype=np.float32)
    for label, mask, color in zip(LABELS, masks, COLORS):
        if label in visible:
            content = Image.fromarray(mask[top:bottom, left:right])
            active = np.asarray(content.resize(preview.size, Image.Resampling.NEAREST)).astype(bool)
            frame[active] = (1 - opacity) * frame[active] + opacity * np.array(ImageColor.getrgb(color))
    return frame.astype(np.uint8)


st.html("""
<header class="sg-masthead">
  <span>IIT Madras</span>
  <span>Deep Learning &amp; GenAI Project</span>
</header>
<section class="sg-intro">
  <h1>SurfaceGuard</h1>
  <p>Inspect metal surfaces and export defect masks.</p>
</section>
""")

workspace = st.container(border=True, key="workbench")
canvas, controls = workspace.columns([2.35, 1], gap="medium")
with controls:
    with st.container(key="intake"):
        st.subheader("Image source")
        upload = st.file_uploader("Upload an inspection image",
                                  type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
                                  label_visibility="collapsed",
                                  key=f"upload-{st.session_state.get('upload_version', 0)}")
        sample = st.radio("Sample strips", list(SAMPLES), horizontal=True)
        if upload is not None and st.button("Use selected sample", width="stretch"):
            st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1
            st.rerun()
        st.download_button("Download sample images · ZIP", sample_pack(), "surfaceguard-samples.zip",
                           "application/zip", width="stretch", on_click="ignore")
        st.caption("Samples are synthetic. Uploads are fitted to 800 × 128 pixels automatically.")

is_sample = upload is None
name = SAMPLES[sample] if is_sample else upload.name
data = (ASSETS / "samples" / name).read_bytes() if is_sample else upload.getvalue()
source_id = f"sample-{name}" if is_sample else upload.file_id
try:
    prepared = st.session_state.get("prepared")
    if prepared is None or prepared[0] != source_id:
        prepared = (source_id, *read_strip(data))
        st.session_state["prepared"] = prepared
        st.session_state.pop("inspection", None)
    _, preview, strip, dimensions, bounds = prepared
except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
    st.error(str(error) if isinstance(error, ValueError) else "Could not read this image. Try exporting it as a JPEG or PNG.")
    st.stop()

with controls:
    with st.container(key="details"):
        st.subheader("Inspection")
        st.text(f"{sample} · Synthetic sample" if is_sample else name)
        st.caption(f"{dimensions[0]:,} × {dimensions[1]:,} px source · 800 × 128 px model input")
        if dimensions != SIZE[::-1]:
            st.caption("The model was trained on wide strips. Other aspect ratios are fitted with edge padding and may be less reliable.")
        if st.button("Inspect sample" if is_sample else "Inspect image", type="primary", width="stretch"):
            with st.spinner("Running defect segmentation…"):
                try:
                    masks = load_inspector().predict(strip, bounds=bounds)
                    st.session_state["inspection"] = (source_id, masks)
                except Exception:
                    logging.exception("Inspection failed")
                    st.error("Inspection failed. Try again with this image or upload a new one.")
        inspection = st.session_state.get("inspection")
        masks = inspection[1] if inspection and inspection[0] == source_id else None
        visible = []
        opacity = .65
        if masks is not None:
            counts = [int(mask.sum()) for mask in masks]
            detected = sum(n > 0 for n in counts)
            st.markdown(f"**{detected} of 4 defect classes detected**" if detected else "**No defects detected**")
            st.markdown("**Mask layers**")
            for label, count, color in zip(LABELS, counts, COLORS):
                label_col, count_col = st.columns([2, 1], vertical_alignment="center")
                with label_col:
                    if st.checkbox(label, value=bool(count), key=f"layer-{source_id}-{label}"):
                        visible.append(label)
                with count_col:
                    st.html(f'<span class="sg-count"><span style="color:{color}">●</span> {count:,} px</span>')
            if detected:
                opacity = st.slider("Overlay opacity", 20, 100, 65, format="%d%%") / 100
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow(("image_id", "defect_type", "mask_rle"))
            # Keep uploaded names as literal text when opened in a spreadsheet.
            stem = Path(name).stem
            if stem.lstrip().startswith(("=", "+", "-", "@")):
                stem = "'" + stem
            writer.writerows((stem, label, rle_encode(mask)) for label, mask in zip(CLASSES, masks))
            st.download_button("Download masks · CSV", buffer.getvalue(), "surfaceguard-masks.csv",
                               "text/csv", width="stretch", on_click="ignore")
            st.caption("Pixel counts and CSV masks use the 800 × 128 model grid.")

with canvas:
    with st.container(key="stage"):
        st.subheader("Image viewer")
        if masks is None:
            original_view, model_view = st.tabs(["Original", "Model input"])
        else:
            overlay_view, original_view, model_view = st.tabs(["Overlay", "Original", "Model input"])
            rendered = overlay(preview, masks, bounds, visible, opacity)
            with overlay_view:
                st.image(rendered, output_format="PNG", width="stretch")
                png = io.BytesIO()
                Image.fromarray(rendered).save(png, format="PNG")
                st.download_button("Save overlay · PNG", png.getvalue(), "surfaceguard-overlay.png",
                                   "image/png", on_click="ignore")
        with original_view:
            st.image(preview, width="stretch")
            if is_sample:
                st.caption(f"{sample} · Synthetic sample · 800 × 128 px")
        with model_view:
            st.image(strip, caption="800 × 128 grayscale model input", width="stretch")
