import streamlit as st
from PIL import Image
from model.preprocess import preprocess_image
from model.predict import inference

st.set_page_config(page_title="Hand Gesture Recognition", page_icon="✋", layout="centered")

st.title("Hand Gesture Recognition")
st.write("Upload a hand image or take a photo to recognize the gesture (thumbs_up, open_palm, close_palm, peace).")

input_mode = st.radio("Choose input method:", ["Upload Image", "Use Camera"], horizontal=True)

if input_mode == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
else:
    uploaded_file = st.camera_input("Take a picture of your hand")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    features, annotated_img = preprocess_image(image)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Original Image", use_container_width=True)
    with col2:
        st.image(annotated_img, caption="Detected Hand Landmarks", use_container_width=True)

    if features is None:
        st.warning("No hand detected. Please try a clearer image with your hand visible.")
    else:
        gesture, confidence, probs, classes = inference(features)
        st.success(f"Predicted Gesture: {gesture.replace('_', ' ').title()}")
        st.info(f"Confidence: {confidence * 100:.2f}%")