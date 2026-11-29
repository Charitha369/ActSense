import sys
import threading
import time
from pathlib import Path

import av
import pandas as pd
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

ROOT = Path(__file__).resolve().parent.parent  # the ActSense folder
sys.path.append(str(ROOT))

from computer_vision.pose_detection import PoseDetector
from machine_learning.predict import ActivityPredictor

MODEL_FILE = ROOT / "machine_learning" / "models" / "activity_rf.pkl"

st.set_page_config(page_title="ActSense AI", layout="wide")
st.title("ActSense AI - Human Activity Recognition")


@st.cache_resource
def load_models():
    detector = PoseDetector(num_poses=1, enable_hands=False)
    predictor = ActivityPredictor(model_path=str(MODEL_FILE))
    return detector, predictor


@st.cache_resource
def get_state():
    return {
        "lock": threading.Lock(),
        "activity": None,
        "confidence": 0.0,
        "status": "Click START and allow the camera.",
        "history": [],
        "last_log": 0.0,
    }


try:
    detector, predictor = load_models()
except Exception as e:
    st.error(f"Could not load the models: {e}")
    st.stop()

state = get_state()


def flatten(landmarks):
    # 33 landmarks -> 132 values [x, y, z, visibility, ...]
    return [v for p in landmarks for v in (p["x"], p["y"], p["z"], p["visibility"])]


def video_frame_callback(frame):
    img = frame.to_ndarray(format="bgr24")
    img, data = detector.process_frame(img)
    people = data["people"]

    with state["lock"]:
        if not people:
            predictor.reset()
            state["status"] = "No person detected. Stand in front of the camera."
        else:
            person = next((p for p in people if p["full_body_visible"]), people[0])
            activity, conf = predictor.predict_frame(flatten(person["landmarks"]))
            if activity.startswith("Collecting"):
                state["status"] = "Collecting frames... keep moving in view"
            else:
                state["status"] = ""
                state["activity"] = activity
                state["confidence"] = round(conf * 100, 1)
                if time.time() - state["last_log"] >= 1.0:
                    state["history"].append(
                        {"Activity": activity, "Confidence (%)": state["confidence"]}
                    )
                    state["last_log"] = time.time()

    return av.VideoFrame.from_ndarray(img, format="bgr24")


left, right = st.columns(2)

with left:
    st.subheader("Webcam")
    ctx = webrtc_streamer(
        key="actsense",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True,
    )

with right:
    st.subheader("Prediction")
    status_box = st.empty()
    activity_box = st.empty()
    conf_box = st.empty()
    bar_box = st.empty()


def show_prediction():
    with state["lock"]:
        status = state["status"]
        activity = state["activity"]
        conf = state["confidence"]
    if status:
        status_box.info(status)
    else:
        status_box.empty()
    if activity:
        activity_box.metric("Activity", activity.upper())
        conf_box.metric("Confidence", f"{conf}%")
        bar_box.progress(min(int(conf), 100))


# Live update while the camera is playing
if ctx.state.playing:
    with state["lock"]:
        state["history"] = []
        state["activity"] = None
    predictor.reset()
    while ctx.state.playing:
        show_prediction()
        time.sleep(0.3)
else:
    show_prediction()

st.divider()
if state["history"]:
    df = pd.DataFrame(state["history"])
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Activity History")
        st.dataframe(df, use_container_width=True)
    with c2:
        st.subheader("Activity Graph")
        st.bar_chart(df["Activity"].value_counts())
    st.subheader("Confidence Over Time")
    st.line_chart(df["Confidence (%)"])