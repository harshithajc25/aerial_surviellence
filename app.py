import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import os
import tempfile

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(page_title="Aerial Object Detection", page_icon="🛰️", layout="centered")

# -------------------------------
# USER AUTHENTICATION
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(BASE_DIR, "users.csv")

def load_users():
    """Load or create users.csv"""
    if not os.path.exists(USERS_FILE):
        df = pd.DataFrame([{"username": "admin", "password": "1234"}])
        df.to_csv(USERS_FILE, index=False)
    return pd.read_csv(USERS_FILE)

def save_user(username, password):
    """Register a new user"""
    users = load_users()
    users["username"] = users["username"].str.strip()
    if username.strip() in users["username"].values:
        return False
    users.loc[len(users)] = [username.strip(), password.strip()]
    users.to_csv(USERS_FILE, index=False)
    return True

def check_login(username, password):
    """Verify login credentials"""
    users = load_users()
    users["username"] = users["username"].astype(str).str.strip()
    users["password"] = users["password"].astype(str).str.strip()
    return ((users["username"] == username.strip()) & (users["password"] == password.strip())).any()

# -------------------------------
# APP MAIN LOGIC
# -------------------------------
def main():
    st.title("🛰️ Aerial Object Detection System")

    # Session state to persist login
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
        st.session_state.username = ""

    # --- LOGIN / SIGNUP SCREEN ---
    if not st.session_state.logged_in:
        menu = ["Login", "Sign Up"]
        choice = st.sidebar.selectbox("Menu", menu)

        if choice == "Login":
            st.subheader("🔐 Login to Continue")
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.button("Login"):
                if check_login(username, password):
                    st.session_state.logged_in = True
                    st.session_state.username = username
                    st.success(f"Welcome back, {username} 👋")
                    st.rerun()
                else:
                    st.error("Invalid username or password. Please try again.")

        elif choice == "Sign Up":
            st.subheader("📝 Create a New Account")
            new_user = st.text_input("New Username")
            new_pass = st.text_input("New Password", type="password")
            if st.button("Sign Up"):
                if save_user(new_user, new_pass):
                    st.success("Account created successfully! You can now log in.")
                else:
                    st.warning("Username already exists. Please choose another.")

    # --- MAIN APP (AFTER LOGIN) ---
    else:
        st.sidebar.success(f"Logged in as: {st.session_state.username}")
        if st.sidebar.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.username = ""
            st.rerun()

        st.subheader("📸 Upload an Image for Detection")

        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)

            # Save to temp file (convert if needed)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                if image.mode in ("RGBA", "P"):
                    image = image.convert("RGB")
                image.save(tmp_file.name, format="JPEG")
                temp_path = tmp_file.name

            # Load trained YOLO model
            model_path = os.path.join(BASE_DIR, "runs", "detect", "train4", "weights", "best.pt")
            if not os.path.exists(model_path):
                st.error("Model weights not found! Place 'best.pt' in runs/detect/train4/weights/")
                return

            model = YOLO(model_path)

            if st.button("🚀 Detect Objects"):
                with st.spinner("Running detection... Please wait..."):
                    results = model.predict(source=temp_path, save=True, conf=0.5)

                output_dir = results[0].save_dir
                output_img_path = os.path.join(output_dir, os.path.basename(temp_path))

                if os.path.exists(output_img_path):
                    st.success("✅ Detection complete!")
                    st.image(output_img_path, caption="Detected Image", use_column_width=True)
                else:
                    st.error("❌ Could not generate output image. Please check model predictions.")


# -------------------------------
# RUN APP
# -------------------------------
if __name__ == "__main__":
    main()
