import os
import tempfile
from pathlib import Path

import streamlit as st

from ecoscan import analyze_image, make_backend
from ecoscan.backends import BackendError

st.set_page_config(page_title="EcoScan | Waste & CO₂ Scanner", page_icon="♻️", layout="wide")

st.markdown("""
<style>
.main {background: #f7faf8;}
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {padding: 1.6rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg,#073b2b,#13835b); color: white; margin-bottom: 1rem;}
.hero h1 {color:white; margin:0; font-size:2.35rem;}
.hero p {color:#e4fff2; margin:.5rem 0 0 0;}
.small-note {color:#60756b; font-size:.9rem;}
</style>
<div class="hero">
<h1>♻️ EcoScan</h1>
<p>Scan a waste item or utility bill. Understand its recycling potential and estimated carbon impact.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("AI provider", ["Google Gemini", "OpenAI"], index=0)
    model_default = "gemini-2.5-flash" if provider == "Google Gemini" else "gpt-4o-mini"
    model = st.text_input("Vision model", value=model_default)
    key_name = "GEMINI_API_KEY" if provider == "Google Gemini" else "OPENAI_API_KEY"
    secret_key = ""
    try:
        secret_key = st.secrets.get(key_name, "")
    except Exception:
        pass
    api_key = st.text_input(f"{key_name}", value=secret_key, type="password", help="For deployment, store this in Streamlit → App settings → Secrets. Never publish your key in GitHub.")
    st.caption("Your image is sent to the selected AI provider for analysis. Avoid uploading bills or documents belonging to someone else.")

st.subheader("Choose what to scan")
mode = st.radio("Image type", ["Auto-detect", "Waste / recyclable item", "Electricity or utility bill"], horizontal=True)
hint = {"Auto-detect": None, "Waste / recyclable item": "waste", "Electricity or utility bill": "bill"}[mode]

left, right = st.columns([1, 1])
with left:
    st.markdown("#### Take a photo")
    camera_image = st.camera_input("Capture with your camera")
with right:
    st.markdown("#### Or upload an image")
    uploaded_image = st.file_uploader("Choose JPG, JPEG, or PNG", type=["jpg", "jpeg", "png"])

image_file = camera_image if camera_image is not None else uploaded_image
if image_file is not None:
    st.image(image_file, caption="Image selected for scanning", use_container_width=True)
    if st.button("🔍 Analyze with EcoScan", type="primary", use_container_width=True):
        if not api_key.strip():
            st.error(f"Add your {key_name} in the sidebar, or configure it in Streamlit Secrets, before scanning.")
        else:
            try:
                backend_name = "gemini" if provider == "Google Gemini" else "openai"
                backend = make_backend(backend_name, model.strip(), api_key=api_key.strip())
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(image_file.name or "upload.jpg").suffix or ".jpg") as tmp:
                    tmp.write(image_file.getvalue())
                    tmp_path = tmp.name
                try:
                    with st.spinner("EcoScan is examining the image and checking the result..."):
                        result = analyze_image(tmp_path, backend=backend, hint=hint)
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                st.session_state["ecoscan_result"] = result.to_dict()
            except BackendError as exc:
                st.error(f"AI provider error: {exc}")
            except Exception as exc:
                st.error(f"Could not analyze this image: {exc}")

result = st.session_state.get("ecoscan_result")
if result:
    st.divider()
    st.header("Scan result")
    st.write(result.get("summary") or "Analysis completed.")
    if result.get("needs_review"):
        st.warning("Please review this result. EcoScan found something uncertain or could not verify all details.")
        for reason in result.get("review_reasons", []):
            st.write(f"• {reason}")
    kind = result.get("kind")
    if kind == "waste":
        waste = result.get("waste") or {}
        items = waste.get("items", [])
        if items:
            st.subheader("Items identified")
            for item in items:
                with st.expander(f"{item.get('name','Item')} — {item.get('category','unknown')}", expanded=True):
                    st.write(f"**Material:** {item.get('material_detail') or 'Not identified'}")
                    st.write(f"**Condition:** {item.get('condition') or 'Not specified'}")
                    st.write(f"**Suggested end-of-life disposal:** {item.get('disposal','Not specified').replace('_',' ').title()}")
                    st.write(f"**State:** {item.get('waste_state','unclear').replace('_',' ').title()}")
                    st.write(f"**Estimated mass per item:** {item.get('estimated_mass_g') if item.get('estimated_mass_g') is not None else 'Unavailable'} g")
                    st.write(f"**Confidence:** {float(item.get('confidence',0))*100:.0f}%")
                    if item.get("evidence"):
                        st.caption(item["evidence"])
        impact = result.get("impact") or {}
        st.subheader("Estimated recycling benefit")
        a, b = st.columns(2)
        a.metric("Potential CO₂e saved", f"{impact.get('total_co2e_saved_kg',0):.3f} kg")
        b.metric("Potential energy saved", f"{impact.get('total_energy_saved_kwh',0):.3f} kWh")
        for entry in impact.get("items", []):
            st.write(f"**{entry.get('name','Item')}** — {entry.get('verdict') or entry.get('status','No estimate').replace('_',' ')}")
            if entry.get("note"):
                st.caption(entry["note"])
        st.caption("These are estimates, not measurements. Recycling benefits depend on local collection and processing. The project uses EPA WARM material factors, which are US averages and may differ from Indian conditions.")
    elif kind == "utility_bill":
        bill = result.get("bill") or {}
        st.subheader("Bill details read")
        c1, c2, c3 = st.columns(3)
        c1.metric("Bill type", str(bill.get("bill_type") or "Unknown").title())
        c2.metric("Units consumed", str(bill.get("units_consumed") if bill.get("units_consumed") is not None else "Not readable"))
        c3.metric("Amount due", str(bill.get("total_amount_due") if bill.get("total_amount_due") is not None else "Not readable"))
        footprint = result.get("footprint")
        if footprint:
            st.metric("Estimated electricity CO₂", f"{footprint.get('kg_co2',0):.2f} kg CO₂")
            st.caption(f"Calculated using {footprint.get('grid_kg_co2_per_kwh')} kg CO₂/kWh. {footprint.get('source','')}")
        else:
            st.info(result.get("footprint_reason") or "A carbon estimate was not available for this bill type.")
    else:
        st.info("This image was not identified as a waste item or utility bill. Try a clearer photo of one object or a bill.")
    with st.expander("Technical result (JSON)"):
        st.json(result)
    st.download_button("Download scan report (JSON)", data=__import__("json").dumps(result, indent=2), file_name="ecoscan_report.json", mime="application/json")

st.divider()
st.markdown("<p class='small-note'>EcoScan is an educational estimation tool, not a certified carbon audit or official waste-disposal authority. Always follow your local municipality's recycling rules.</p>", unsafe_allow_html=True)
