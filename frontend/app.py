import os
import io
import requests
import pandas as pd
import streamlit as st
import cv2
import numpy as np
from streamlit_webrtc import VideoTransformerBase, webrtc_streamer, RTCConfiguration

API_URL = os.getenv("API_URL", "http://localhost:8000/api")
HEADERS = {"accept": "application/json"}
RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})


def api_request(method: str, path: str, token: str | None = None, **kwargs):
    url = f"{API_URL}{path}"
    headers = HEADERS.copy()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return requests.request(method, url, headers=headers, **kwargs)


def ensure_session_state():
    if "token" not in st.session_state:
        st.session_state.token = None
    if "current_user" not in st.session_state:
        st.session_state.current_user = None


def load_custom_css():
    st.markdown(
        """
        <style>
        :root {
            --bg: #0b0b0d;
            --panel: #121215;
            --panel2: #16161a;
            --border: #2a2a30;
            --text: #f2f2f3;
            --muted: #b7b7bd;
            --shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
        }

        /* Global */
        html, body, [data-testid="stAppViewContainer"], .main {
            background: var(--bg) !important;
            color: var(--text) !important;
        }
        h1, h2, h3, h4 {
            font-family: "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
            color: var(--text) !important;
            font-weight: 650;
            letter-spacing: 0.2px;
        }
        p, li, label, span {
            color: var(--text);
        }
        .stCaption, .stMarkdown small {
            color: var(--muted) !important;
        }

        /* Panels / cards */
        div[data-testid="stForm"], div[data-testid="stExpander"], div[data-testid="stContainer"], section.main > div {
            border-radius: 14px;
        }
        div[data-testid="stForm"] {
            background: var(--panel) !important;
            border: 1px solid var(--border) !important;
            box-shadow: var(--shadow);
            padding: 1.75rem;
        }

        /* Inputs */
        div[data-baseweb="input"] input,
        div[data-baseweb="textarea"] textarea,
        div[data-baseweb="select"] > div {
            background: var(--panel2) !important;
            color: var(--text) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
        }

        /* Buttons */
        .stButton > button {
            background: var(--text) !important;
            color: var(--bg) !important;
            border: 1px solid var(--text) !important;
            border-radius: 10px;
            font-weight: 700;
            transition: all 0.15s ease;
        }
        .stButton > button:hover {
            background: transparent !important;
            color: var(--text) !important;
            border-color: var(--text) !important;
            transform: translateY(-1px);
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: #070708 !important;
            border-right: 1px solid var(--border);
        }
        section[data-testid="stSidebar"] * {
            color: var(--text) !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.75rem;
        }

        /* Alerts -> monochrome */
        div[data-testid="stAlert"], div[role="alert"] {
            background: var(--panel) !important;
            border: 1px solid var(--border) !important;
            color: var(--text) !important;
            box-shadow: none !important;
        }
        div[data-testid="stAlert"] p, div[role="alert"] p {
            color: var(--text) !important;
        }

        /* Dataframes */
        div[data-testid="stDataFrame"], div[data-testid="stTable"] {
            background: var(--panel) !important;
            border: 1px solid var(--border) !important;
            border-radius: 14px;
            overflow: hidden;
        }

        /* Metrics */
        div[data-testid="stMetric"] {
            background: var(--panel) !important;
            border: 1px solid var(--border) !important;
            border-radius: 14px;
            padding: 0.75rem 1rem;
        }
        div[data-testid="stMetricLabel"] {
            color: var(--muted) !important;
        }
        div[data-testid="stMetricValue"] {
            color: var(--text) !important;
            font-size: 1.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


class FaceRecognitionTransformer(VideoTransformerBase):
    def __init__(self, token: str):
        self.token = token
        self.frame_count = 0
        self.last_label = ""
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x + w, y + h), (245, 245, 245), 2)
            label = self.last_label or "Scanning..."
            cv2.putText(
                img,
                label,
                (x, max(0, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (245, 245, 245),
                2,
            )

        self.frame_count += 1
        if self.frame_count % 10 == 0 and len(faces) > 0:
            ret, buffer = cv2.imencode(".jpg", img)
            if ret:
                try:
                    resp = api_request(
                        "post",
                        "/face/recognize",
                        token=self.token,
                        files={"file": ("frame.jpg", io.BytesIO(buffer.tobytes()), "image/jpeg")},
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        if data.get("matched"):
                            self.last_label = f"MATCH: {data.get('name')} (id: {data.get('user_id')})"
                        else:
                            self.last_label = "NO MATCH"
                    else:
                        self.last_label = "ERROR"
                except Exception:
                    self.last_label = "ERROR"
        return img


def fetch_users(token: str):
    try:
        resp = api_request("get", "/users/", token=token)
        if resp.status_code == 200:
            return resp.json()
    except:
        pass
    return []


def delete_user_by_id(token: str, user_id: int) -> bool:
    resp = api_request("delete", f"/users/{user_id}", token=token)
    return resp.status_code == 200


def fetch_attendance(token: str, admin: bool):
    try:
        resp = api_request("get", "/attendance/", token=token)
        if resp.status_code == 200:
            data = resp.json()
            df = pd.DataFrame(data)
            if not admin and not df.empty:
                df = df[df["user_id"] == st.session_state.current_user["id"]]
            return df
    except:
        pass
    return pd.DataFrame()


def page_live_recognition():
    st.markdown("## Live Recognition")
    st.markdown("Position yourself in front of the camera for automatic attendance logging.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Camera Feed")
        token = st.session_state.token
        webrtc_streamer(
            key="face-recognizer",
            video_processor_factory=lambda: FaceRecognitionTransformer(token),
            rtc_configuration=RTC_CONFIG,
            media_stream_constraints={"video": True, "audio": False},
        )
    
    with col2:
        st.markdown("### Instructions")
        st.info("""
        1. Ensure good lighting.
        2. Remove face coverings.
        3. Look directly at the camera.
        4. Wait for the green box and name label.
        """)
        st.markdown("### System Status")
        st.info("System online")
        st.info(f"User: {st.session_state.current_user['name']}")


def page_verify():
    st.markdown("## Verify")
    st.caption("Verify a person using face recognition (live camera or image upload).")

    token = st.session_state.token

    mode = st.radio("Verification method", ["Live camera", "Upload image"], horizontal=True)
    if mode == "Live camera":
        page_live_recognition()
        return

    st.markdown("### Upload image")
    file = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
    if not file:
        return

    if st.button("Verify", type="primary", use_container_width=True):
        with st.spinner("Verifying..."):
            resp = api_request(
                "post",
                "/face/recognize",
                token=token,
                files={"file": (file.name, file, file.type)},
            )
            if resp.status_code != 200:
                st.error(resp.json().get("detail", "Verification failed"))
                return
            data = resp.json()
            if data.get("matched"):
                st.success(f"Match: {data.get('name')} (id: {data.get('user_id')})")

                col1, col2 = st.columns(2)
                with col1:
                    if st.button("Check in", use_container_width=True):
                        payload = {"user_id": data.get("user_id"), "type": "check_in"}
                        a = api_request("post", "/attendance/check-in", token=token, json=payload)
                        if a.status_code == 200:
                            st.toast("Checked in")
                        else:
                            st.error(a.json().get("detail", "Check-in failed"))
                with col2:
                    if st.button("Check out", use_container_width=True):
                        payload = {"user_id": data.get("user_id"), "type": "check_out"}
                        a = api_request("post", "/attendance/check-out", token=token, json=payload)
                        if a.status_code == 200:
                            st.toast("Checked out")
                        else:
                            st.error(a.json().get("detail", "Check-out failed"))
            else:
                st.warning("No match found")


def page_attendance():
    st.markdown("## Attendance Dashboard")
    token = st.session_state.token
    user = st.session_state.current_user
    
    # Actions
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        if st.button("Check in", type="primary", use_container_width=True):
            payload = {"user_id": user["id"], "type": "check_in"}
            resp = api_request("post", "/attendance/check-in", token=token, json=payload)
            if resp.status_code == 200:
                st.toast("Checked in")
                st.rerun()
            else:
                st.error(resp.json().get("detail", "Check-in failed"))
    with col2:
        if st.button("Check out", use_container_width=True):
            payload = {"user_id": user["id"], "type": "check_out"}
            resp = api_request("post", "/attendance/check-out", token=token, json=payload)
            if resp.status_code == 200:
                st.toast("Checked out")
                st.rerun()
            else:
                st.error(resp.json().get("detail", "Check-out failed"))

    st.divider()

    # Data
    df = fetch_attendance(token, admin=user["role"] == "admin")
    
    if not df.empty:
        # Metrics
        m1, m2, m3 = st.columns(3)
        today = pd.Timestamp.now().normalize()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        today_recs = df[df['timestamp'].dt.normalize() == today]
        
        with m1:
            st.metric("Total Records", len(df))
        with m2:
            st.metric("Today's Activity", len(today_recs))
        with m3:
            if user["role"] == "admin":
                st.markdown(f"[Export CSV]({API_URL}/attendance/export)")

        st.markdown("### Recent Activity")
        st.dataframe(
            df.sort_values(by="timestamp", ascending=False),
            use_container_width=True,
            column_config={
                "timestamp": st.column_config.DatetimeColumn("Time", format="D MMM YYYY, h:mm a"),
                "type": st.column_config.TextColumn("Action"),
                "name": "User",
                "note": "Notes"
            }
        )
    else:
        st.info("No attendance records found.")


def page_users():
    st.markdown("## Add / Remove Users")
    token = st.session_state.token
    
    with st.expander("Add user", expanded=True):
        with st.form("add_user"):
            c1, c2 = st.columns(2)
            with c1:
                name = st.text_input("Full Name")
                username = st.text_input("Username")
                enroll_now = st.checkbox("Enroll face now (upload below)")
            with c2:
                password = st.text_input("Password", type="password")
                role = st.selectbox("Role", ["user", "admin"])
            file = st.file_uploader("Optional face image", type=["jpg", "jpeg", "png"])
            
            submitted = st.form_submit_button("Create User", type="primary")
            if submitted:
                payload = {"name": name, "username": username, "password": password, "role": role}
                resp = api_request("post", "/users/", token=token, json=payload)
                if resp.status_code == 200:
                    created = resp.json()
                    st.success("User created successfully!")
                    # Optionally enroll immediately
                    if enroll_now and file is not None:
                        with st.spinner("Enrolling face..."):
                            files = {"file": (file.name, file, file.type)}
                            params = {"user_id": created["id"]}
                            e = api_request("post", "/face/enroll", token=token, files=files, params=params)
                            if e.status_code == 200:
                                st.success("User enrolled successfully.")
                            else:
                                st.error(e.json().get("detail", "Enrollment failed"))
                    st.rerun()
                else:
                    try:
                        detail = resp.json().get("detail", "Failed to create user")
                    except Exception:
                        detail = resp.text or "Failed to create user"
                    st.error(detail)

    st.markdown("### Registered Users")
    users = fetch_users(token)
    if users:
        df_users = pd.DataFrame(users)

        st.dataframe(
            df_users[["id", "name", "username", "role", "created_at"]],
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.markdown("### Remove user")
        user_map = {f"{u['name']} ({u['username']}) [id={u['id']}]": u["id"] for u in users}
        selected = st.selectbox("Select user", list(user_map.keys()))
        confirm = st.checkbox("I understand this will delete the user")
        if st.button("Remove", type="primary", use_container_width=True, disabled=not confirm):
            ok = delete_user_by_id(token, user_map[selected])
            if ok:
                st.success("User removed")
                st.rerun()
            else:
                st.error("Failed to remove user")

        st.divider()
        st.markdown("### Remove face embeddings")
        selected_face = st.selectbox("Select user for face removal", list(user_map.keys()), key="face_remove")
        confirm_face = st.checkbox("I understand this will remove face embeddings", key="face_remove_confirm")
        if st.button("Remove Faces", type="primary", use_container_width=True, disabled=not confirm_face):
            user_id = user_map[selected_face]
            resp = api_request("delete", f"/face/enroll/{user_id}", token=token)
            if resp.status_code == 200:
                st.success("Face embeddings removed")
            else:
                st.error(resp.json().get("detail", "Failed to remove embeddings"))
    else:
        st.info("No users found.")


def page_enroll():
    st.markdown("## Face Enrollment")
    token = st.session_state.token
    users = fetch_users(token)
    
    if not users:
        st.warning("No users available. Please add users in the Admin tab first.")
        return

    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 1. Select User")
        user_map = {f"{u['name']} ({u['username']})": u["id"] for u in users}
        selection = st.selectbox("Choose user to enroll", list(user_map.keys()))
        
    with col2:
        st.markdown("### 2. Upload Photo")
        file = st.file_uploader("Choose a clear face image", type=["jpg", "jpeg", "png"])
        
    if st.button("Start Enrollment", type="primary", use_container_width=True):
        if file is None:
            st.warning("Please upload an image first.")
        else:
            with st.spinner("Processing face embedding..."):
                files = {"file": (file.name, file, file.type)}
                params = {"user_id": user_map[selection]}
                resp = api_request("post", "/face/enroll", token=token, files=files, params=params)
                if resp.status_code == 200:
                    st.balloons()
                    st.success("Enrollment successful. The user can now use live recognition.")
                else:
                    st.error(f"❌ {resp.json().get('detail', 'Enrollment failed')}")


def main():
    st.set_page_config(
        page_title="Face Recognition Attendance",
        page_icon="⬛",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    load_custom_css()
    ensure_session_state()

    # No-auth mode: use a synthetic admin identity in session state
    if not st.session_state.current_user:
        st.session_state.current_user = {"id": 0, "name": "Admin", "role": "admin"}
    user = st.session_state.current_user
    
    # Sidebar
    with st.sidebar:
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem 0;">
            <h2 style="margin-bottom: 0.25rem;">{user['name']}</h2>
            <p style="color: #b7b7bd; margin-top: 0;">{user['role'].upper()}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        options = ["Verify", "Add/Remove Users", "Enroll Face", "Attendance Logs"]
        selection = st.radio("Navigation", options, label_visibility="collapsed")
        
        st.markdown("---")
        st.caption("Authentication is disabled.")

    # Routing
    if selection == "Verify":
        page_verify()
    elif selection == "Attendance Logs":
        page_attendance()
    elif selection == "Enroll Face":
        page_enroll()
    elif selection == "Add/Remove Users":
        page_users()


if __name__ == "__main__":
    main()
