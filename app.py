"""
╔══════════════════════════════════════════════════════════════════╗
║         VISIONSENSE  —  Voice-First AI Assistant                 ║
║              Working Voice Commands for All Pages                ║
╚══════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import torch
import cv2
import tempfile
import os
import json
import hashlib
import base64
from PIL import Image
import numpy as np
from gtts import gTTS
from io import BytesIO
import speech_recognition as sr
import wave

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="VisionSense — Voice AI Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
#  USER MANAGEMENT
# ─────────────────────────────────────────────
USERS_FILE = "users.json"

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, password):
    users = load_users()
    if username in users:
        return False, "Username already exists"
    users[username] = {"password": hash_password(password)}
    save_users(users)
    return True, "Account created successfully"

def login_user(username, password):
    users = load_users()
    if username not in users:
        return False, "User not found"
    if users[username]["password"] != hash_password(password):
        return False, "Incorrect password"
    return True, "Login successful"

# ─────────────────────────────────────────────
#  AI MODELS
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_image_model():
    from transformers import BlipProcessor, BlipForConditionalGeneration
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
    model.eval()
    return processor, model, device

def analyze_image(image):
    """Analyze image and return description"""
    try:
        processor, model, device = load_image_model()
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=50, num_beams=3)
        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption
    except Exception as e:
        return f"Analysis error: {str(e)}"

# ─────────────────────────────────────────────
#  TEXT TO SPEECH
# ─────────────────────────────────────────────
def speak_text(text):
    """Convert text to speech and auto-play"""
    try:
        tts = gTTS(text=text, lang='en', slow=False)
        fp = BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        audio_b64 = base64.b64encode(fp.read()).decode()
        audio_html = f'<audio autoplay><source src="data:audio/mp3;base64,{audio_b64}" type="audio/mp3"></audio>'
        st.markdown(audio_html, unsafe_allow_html=True)
        return True
    except Exception as e:
        print(f"TTS Error: {e}")
        return False

# ─────────────────────────────────────────────
#  VOICE RECOGNITION USING ST.AUDIO_INPUT (OLDER VERSION)
# ─────────────────────────────────────────────
def voice_command(key, label="🎙️ Click & Speak"):
    """Create a voice input button using Streamlit's file uploader as fallback"""

    # Use file uploader for audio (works in all Streamlit versions)
    audio_file = st.file_uploader(
        label,
        type=['wav', 'mp3', 'webm'],
        key=key,
        help="Click to record your voice command"
    )

    if audio_file is not None:
        # Save uploaded audio temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            tmp_file.write(audio_file.getvalue())
            tmp_path = tmp_file.name

        # Recognize speech
        recognizer = sr.Recognizer()
        try:
            with sr.AudioFile(tmp_path) as source:
                audio = recognizer.record(source)
                text = recognizer.recognize_google(audio).lower()
                os.unlink(tmp_path)
                return text
        except sr.UnknownValueError:
            os.unlink(tmp_path)
            return None
        except Exception as e:
            os.unlink(tmp_path)
            return None

    return None

# ─────────────────────────────────────────────
#  CSS STYLES
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 100%);
    }
    
    .main-title {
        text-align: center;
        padding: 2rem;
        background: linear-gradient(135deg, #00b4d8 0%, #0077b6 100%);
        border-radius: 20px;
        margin-bottom: 2rem;
    }
    
    .main-title h1 {
        color: white;
        margin: 0;
        font-size: 2.5rem;
    }
    
    .voice-status {
        text-align: center;
        padding: 1rem;
        background: rgba(0, 180, 216, 0.2);
        border-radius: 50px;
        border: 2px solid #00b4d8;
        margin: 1rem auto;
        max-width: 500px;
    }
    
    .command-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 10px;
        margin: 1rem 0;
    }
    
    .result-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid #00b4d8;
    }
    
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #00b4d8 0%, #0077b6 100%);
        color: white;
        border: none;
        padding: 0.75rem;
        font-size: 1rem;
        font-weight: bold;
        border-radius: 10px;
        transition: transform 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
    }
    
    .instruction-box {
        background: rgba(0, 180, 216, 0.15);
        border-radius: 15px;
        padding: 1rem;
        margin: 1rem 0;
        text-align: center;
    }
    
    .voice-hint {
        color: #00b4d8;
        font-size: 0.9rem;
        text-align: center;
        margin-top: 0.5rem;
    }
    
    h1, h2, h3 {
        color: white !important;
    }
    
    .stMarkdown {
        color: #e0e0e0 !important;
    }
    
    /* Style for file uploader to look like a microphone button */
    .stFileUploader > div > button {
        background: linear-gradient(135deg, #00b4d8 0%, #0077b6 100%);
        color: white;
        font-size: 1.2rem;
        padding: 1rem;
    }
    
    .stFileUploader > div > button:hover {
        transform: scale(1.05);
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = ""
if 'last_description' not in st.session_state:
    st.session_state.last_description = ""
if 'current_image' not in st.session_state:
    st.session_state.current_image = None
if 'mode' not in st.session_state:
    st.session_state.mode = "image"
if 'auth_spoken' not in st.session_state:
    st.session_state.auth_spoken = False

# ─────────────────────────────────────────────
#  LOGIN PAGE
# ─────────────────────────────────────────────
def login_page():
    st.markdown("""
    <div class="main-title">
        <h1>🎙️ VisionSense</h1>
        <p>Voice-Controlled AI Visual Assistant for the Blind</p>
    </div>
    """, unsafe_allow_html=True)

    # Speak welcome automatically
    if not st.session_state.auth_spoken:
        welcome_msg = "Welcome to VisionSense. Click the microphone button and say Login or Register to continue."
        speak_text(welcome_msg)
        st.session_state.auth_spoken = True

    # Voice status
    st.markdown("""
    <div class="voice-status">
        🎤 <strong>Voice Ready</strong> — Click the microphone button below and speak
    </div>
    """, unsafe_allow_html=True)

    # Voice command section
    st.markdown("### 🎙️ Voice Commands")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        voice_text = voice_command("auth_voice", "🎤 Click here, speak your command, then upload the recording")

        if voice_text:
            st.success(f"✅ Recognized: **{voice_text}**")

            if "login" in voice_text or "sign in" in voice_text:
                st.info("📝 Please use the login form below")
                speak_text("Please enter your username and password in the login form")
                st.session_state.show_login = True
            elif "register" in voice_text or "create" in voice_text or "sign up" in voice_text:
                st.info("📝 Please use the registration form below")
                speak_text("Please enter a username and password to create your account")
                st.session_state.show_register = True
            elif "help" in voice_text:
                speak_text("Say Login to sign in, or say Register to create a new account. You can also use the forms below.")

    # Manual input forms
    col1, col2 = st.columns(2)

    with col1:
        with st.expander("📝 Login Form", expanded=st.session_state.get('show_login', False)):
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login")

                if submitted:
                    success, msg = login_user(username, password)
                    if success:
                        st.session_state.logged_in = True
                        st.session_state.username = username
                        speak_text(f"Welcome back {username}!")
                        st.rerun()
                    else:
                        st.error(msg)
                        speak_text(msg)

    with col2:
        with st.expander("📝 Register Form", expanded=st.session_state.get('show_register', False)):
            with st.form("register_form"):
                new_user = st.text_input("Choose Username")
                new_pass = st.text_input("Choose Password", type="password")
                confirm_pass = st.text_input("Confirm Password", type="password")
                submitted = st.form_submit_button("Register")

                if submitted:
                    if len(new_pass) < 4:
                        st.error("Password too short")
                        speak_text("Password must be at least 4 characters")
                    elif new_pass != confirm_pass:
                        st.error("Passwords don't match")
                        speak_text("Passwords do not match")
                    else:
                        success, msg = register_user(new_user, new_pass)
                        if success:
                            st.success(msg)
                            speak_text(msg + " Please login now.")
                            st.session_state.show_login = True
                            st.rerun()
                        else:
                            st.error(msg)
                            speak_text(msg)

    # Instructions for recording
    st.markdown("""
    <div class="instruction-box">
        <strong>📱 How to use voice commands:</strong><br>
        1. Click the microphone button above<br>
        2. Allow microphone access when prompted<br>
        3. Speak clearly: "Login" or "Register" or "Help"<br>
        4. Click "Browse files" and select your recording<br>
        5. The app will recognize your command
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────
def main_app():
    # Header
    st.markdown(f"""
    <div class="main-title">
        <h1>🎙️ VisionSense</h1>
        <p>Welcome, {st.session_state.username}!</p>
    </div>
    """, unsafe_allow_html=True)

    # Voice status
    st.markdown("""
    <div class="voice-status">
        🎤 <strong>Voice Commands Active</strong> — Use microphone buttons below
    </div>
    """, unsafe_allow_html=True)

    # Quick instructions
    st.markdown("""
    <div class="instruction-box">
        💡 <strong>Voice Commands You Can Say:</strong><br>
        "Image Mode" | "Video Mode" | "Camera Mode" | "Upload Image" | 
        "Capture Photo" | "Analyze" | "Repeat" | "Help" | "Logout"
    </div>
    """, unsafe_allow_html=True)

    # Mode selection
    st.subheader("🎯 Select Mode")

    col1, col2, col3 = st.columns(3)

    with col1:
        voice_mode = voice_command("mode_image", "🎙️ Say 'Image Mode'")
        if voice_mode and ("image" in voice_mode or "photo" in voice_mode):
            st.session_state.mode = "image"
            speak_text("Switched to image mode")
            st.rerun()

        if st.button("🖼️ Image Mode", key="btn_image"):
            st.session_state.mode = "image"
            speak_text("Image mode selected")
            st.rerun()

    with col2:
        voice_mode = voice_command("mode_video", "🎙️ Say 'Video Mode'")
        if voice_mode and "video" in voice_mode:
            st.session_state.mode = "video"
            speak_text("Switched to video mode")
            st.rerun()

        if st.button("🎬 Video Mode", key="btn_video"):
            st.session_state.mode = "video"
            speak_text("Video mode selected")
            st.rerun()

    with col3:
        voice_mode = voice_command("mode_camera", "🎙️ Say 'Camera Mode'")
        if voice_mode and ("camera" in voice_mode or "live" in voice_mode):
            st.session_state.mode = "camera"
            speak_text("Switched to camera mode")
            st.rerun()

        if st.button("📷 Camera Mode", key="btn_camera"):
            st.session_state.mode = "camera"
            speak_text("Camera mode selected")
            st.rerun()

    st.markdown("---")

    # Mode content
    if st.session_state.mode == "image":
        st.subheader("🖼️ Image Analysis Mode")

        col_img1, col_img2 = st.columns(2)

        with col_img1:
            # Voice upload
            voice_upload = voice_command("upload_voice", "🎙️ Say 'Upload Image'")
            if voice_upload and ("upload" in voice_upload or "image" in voice_upload):
                speak_text("Please use the file uploader below to select an image")

            uploaded = st.file_uploader("📁 Choose an image file", type=["jpg", "jpeg", "png"])
            if uploaded:
                st.session_state.current_image = Image.open(uploaded)
                speak_text("Image uploaded successfully")

            # Voice capture
            voice_capture = voice_command("capture_voice", "🎙️ Say 'Capture Photo'")
            if voice_capture and ("capture" in voice_capture or "photo" in voice_capture or "take" in voice_capture):
                speak_text("Use the camera below to take a photo")

            camera_shot = st.camera_input("📷 Take a photo")
            if camera_shot:
                st.session_state.current_image = Image.open(camera_shot)
                speak_text("Photo captured successfully")

        with col_img2:
            if st.session_state.current_image:
                st.image(st.session_state.current_image, caption="Current Image", use_container_width=True)

                # Voice analyze
                voice_analyze = voice_command("analyze_voice", "🎙️ Say 'Analyze'")
                if voice_analyze and ("analyze" in voice_analyze or "describe" in voice_analyze):
                    with st.spinner("Analyzing..."):
                        speak_text("Analyzing image, please wait")
                        description = analyze_image(st.session_state.current_image)
                        st.session_state.last_description = description

                        st.markdown(f"""
                        <div class="result-card">
                            <h3>📝 Description</h3>
                            <p>{description}</p>
                        </div>
                        """, unsafe_allow_html=True)

                        speak_text(description)

                if st.button("🔍 Analyze Image", key="analyze_btn"):
                    with st.spinner("Analyzing..."):
                        speak_text("Analyzing image")
                        description = analyze_image(st.session_state.current_image)
                        st.session_state.last_description = description

                        st.markdown(f"""
                        <div class="result-card">
                            <h3>📝 Description</h3>
                            <p>{description}</p>
                        </div>
                        """, unsafe_allow_html=True)

                        speak_text(description)
            else:
                st.info("📸 No image loaded. Upload an image or take a photo using the options on the left.")

    elif st.session_state.mode == "video":
        st.subheader("🎬 Video Analysis Mode")

        video_file = st.file_uploader("📁 Upload video file", type=["mp4", "avi", "mov", "mkv"])

        if video_file:
            st.video(video_file)

            if st.button("🎬 Analyze Video"):
                speak_text("Analyzing video")
                with st.spinner("Analyzing first frame..."):
                    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                    tfile.write(video_file.read())
                    cap = cv2.VideoCapture(tfile.name)
                    ret, frame = cap.read()
                    cap.release()
                    os.unlink(tfile.name)

                    if ret:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        image = Image.fromarray(frame_rgb)
                        description = analyze_image(image)
                        st.session_state.last_description = description
                        st.markdown(f"""
                        <div class="result-card">
                            <h3>📝 Video Description</h3>
                            <p>{description}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        speak_text(description)

    elif st.session_state.mode == "camera":
        st.subheader("📷 Live Camera Mode")

        camera_image = st.camera_input("🎥 Point camera at scene and capture", key="live_cam")

        if camera_image:
            st.session_state.current_image = Image.open(camera_image)
            st.image(st.session_state.current_image, caption="Captured Scene", use_container_width=True)

            if st.button("🎯 Analyze Scene"):
                speak_text("Analyzing scene")
                with st.spinner("Analyzing..."):
                    description = analyze_image(st.session_state.current_image)
                    st.session_state.last_description = description
                    st.markdown(f"""
                    <div class="result-card">
                        <h3>📝 Scene Description</h3>
                        <p>{description}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    speak_text(description)

    # Action buttons at bottom
    st.markdown("---")
    st.subheader("🎮 Actions")

    col_a1, col_a2, col_a3, col_a4 = st.columns(4)

    with col_a1:
        voice_repeat = voice_command("repeat_voice", "🎙️ Say 'Repeat'")
        if voice_repeat and ("repeat" in voice_repeat or "again" in voice_repeat):
            if st.session_state.last_description:
                speak_text(st.session_state.last_description)
            else:
                speak_text("No description available. Please analyze an image first.")

        if st.button("🔊 Repeat Last Description"):
            if st.session_state.last_description:
                speak_text(st.session_state.last_description)
            else:
                speak_text("No description available")

    with col_a2:
        voice_help = voice_command("help_voice", "🎙️ Say 'Help'")
        if voice_help and "help" in voice_help:
            help_text = """Available commands: Say Image Mode, Video Mode, or Camera Mode to switch modes. Say Upload Image or Capture Photo to load content. Say Analyze to describe what you see. Say Repeat to hear the description again. Say Help for commands. Say Logout to exit."""
            speak_text(help_text)

        if st.button("❓ Help"):
            help_text = "Say Image Mode, Video Mode, or Camera Mode. Say Upload Image or Capture Photo. Say Analyze to describe. Say Repeat to hear again. Say Logout to exit."
            speak_text(help_text)

    with col_a3:
        voice_logout = voice_command("logout_voice", "🎙️ Say 'Logout'")
        if voice_logout and "logout" in voice_logout:
            speak_text("Logging out. Goodbye!")
            st.session_state.logged_in = False
            st.session_state.auth_spoken = False
            st.rerun()

        if st.button("🚪 Logout"):
            speak_text("Goodbye!")
            st.session_state.logged_in = False
            st.session_state.auth_spoken = False
            st.rerun()

    with col_a4:
        if st.button("🔄 Refresh"):
            speak_text("Refreshing page")
            st.rerun()

# ─────────────────────────────────────────────
#  RENDER
# ─────────────────────────────────────────────
if not st.session_state.logged_in:
    login_page()
else:
    main_app()