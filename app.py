import streamlit as st
import cv2
import numpy as np
from PIL import Image
from src.detector import EmotionDetector

# Page config
st.set_page_config(page_title="EmoPro - Emotion Detection", page_icon="😊", layout="wide")

# Title and Description
st.title("😊 EmoPro: Emotion Detection with YOLO")
st.markdown("""
Upload an image to detect faces and identify emotions using **YOLO** (for detection) and **DeepFace** (for analysis).
""")

# Initialize detector
@st.cache_resource
def get_detector():
    return EmotionDetector()

detector = get_detector()

# Sidebar
st.sidebar.header("Settings")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)

# Main Interface
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Convert the file to an opencv image.
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    
    # Convert BGR to RGB for display
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image_rgb, channels="RGB", use_container_width=True)
        
    if st.button("Analyze Emotion"):
        with st.spinner("Detecting emotions..."):
            results = detector.detect_emotion(image)
            
            # Draw results on image
            output_image = image.copy()
            
            if results:
                st.success(f"Detected {len(results)} face(s)!")
                
                for res in results:
                    # DeepFace result structure:
                    # {'emotion': {'angry': ..., ...}, 'dominant_emotion': 'happy', 'region': {'x':, 'y':, 'w':, 'h':, ...}}
                    
                    region = res['region']
                    emotion = res['dominant_emotion']
                    score = res['emotion'][emotion]
                    
                    x, y, w, h = region['x'], region['y'], region['w'], region['h']
                    
                    # Draw rectangle
                    cv2.rectangle(output_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    
                    # Draw label
                    label = f"{emotion} ({score:.1f}%)"
                    cv2.putText(output_image, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                # Convert BGR to RGB for display
                output_image_rgb = cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB)
                
                with col2:
                    st.subheader("Result")
                    st.image(output_image_rgb, channels="RGB", use_container_width=True)
                    
                    # Display detailed stats
                    st.markdown("### Detailed Analysis")
                    for i, res in enumerate(results):
                        with st.expander(f"Person {i+1} - {res['dominant_emotion']}"):
                            st.write(res['emotion'])
            else:
                st.warning("No faces detected.")

st.markdown("---")
st.markdown("Built with Streamlit, YOLO, and DeepFace.")
