"""Demo client of the API. Run: streamlit run demo/streamlit_app.py"""
import os

import requests
import streamlit as st

API_URL = os.getenv("VQA_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="VQA demo")
st.title("Visual question answering")
st.caption("The model chooses among 70 answers (colors, numbers, objects, ...). "
           "Anything outside this list cannot be answered correctly.")

upload = st.file_uploader("Image (JPEG, PNG or WEBP, at most 5 MB)", type=["jpg", "jpeg", "png", "webp"])
question = st.text_input("Question in English", "What color is the car?", max_chars=200)
if upload:
    st.image(upload, width=400)

if st.button("Ask", disabled=upload is None or not question.strip()):
    try:
        reply = requests.post(f"{API_URL}/v1/vqa/predict", data={"question": question},
                              files={"image": (upload.name, upload.getvalue())}, timeout=60)
        body = reply.json()
    except (requests.RequestException, ValueError):
        st.error("The API is not available.")
    else:
        if reply.ok:
            st.subheader(body["answers"][0]["answer"])
            for item in body["answers"]:
                st.progress(item["probability"], text=f'{item["answer"]}: {item["probability"]:.1%}')
            st.caption(f'{body["model"]}, {body["latency_ms"]} ms')
        else:
            st.error(body.get("detail", "The request failed."))
