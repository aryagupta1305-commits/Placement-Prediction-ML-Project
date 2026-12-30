import pickle
import time
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_lottie import st_lottie

st.set_page_config(page_title="Placement Prediction", page_icon="🎓", layout="wide")


@st.cache_resource
def load_model(path: str = "Placement_EDA_XGB.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data(ttl=3600)
def load_lottie(url: str):
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


model = load_model()

with st.sidebar:
    page = st.radio("Navigation", ["Home", "Prediction", "About"])

if page == "Home":
    st.title("PLACEMENT PREDICTION")
    st.markdown("## :orange[Your Future Is Our Aim]\nYour dedication and our guidance 💫")
    st.image("https://www.xanikainfotech.com/assets/images/shapes/Careersgif.gif", use_container_width=True)
    st.caption("Your dedication matters the most")

elif page == "Prediction":
    st.header("Enter details of the candidate")

    with st.form("Placement Prediction Form"):
        c1, c2 = st.columns(2)
        with c1:
            CGPA = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.7, step=0.1)
            Internships = st.number_input("Number of Internships Completed", min_value=0, max_value=10, value=0, step=1)
            Projects = st.number_input("Project Count", min_value=0, max_value=10, value=0, step=1)
            Workshops = st.number_input("Workshops/Certifications", min_value=0, max_value=10, value=0, step=1)
            AptitudeTestScore = st.number_input("Aptitude Test Score", min_value=0, max_value=100, value=75, step=1)
        with c2:
            SoftSkillsRating = st.number_input("Soft Skills Rating", min_value=0.0, max_value=5.0, value=4.0, step=0.1)
            ExtracurricularActivities = st.selectbox("Extracurricular Activities", ["Yes", "No"])
            PlacementTraining = st.selectbox("Placement Training", ["Yes", "No"])
            SSC_Marks = st.number_input("SSC Marks", min_value=0, max_value=100, value=70, step=1)
            HSC_Marks = st.number_input("HSC Marks", min_value=0, max_value=100, value=75, step=1)

        submit = st.form_submit_button("PREDICT")

    if submit:
        details = pd.DataFrame({
            "CGPA": [CGPA],
            "Internships": [Internships],
            "Projects": [Projects],
            "Workshops/Certifications": [Workshops],
            "AptitudeTestScore": [AptitudeTestScore],
            "SoftSkillsRating": [SoftSkillsRating],
            "ExtracurricularActivities": [1 if ExtracurricularActivities == "Yes" else 0],
            "PlacementTraining": [1 if PlacementTraining == "Yes" else 0],
            "SSC_Marks": [SSC_Marks],
            "HSC_Marks": [HSC_Marks],
        })

        progress = st.progress(0)
        status = st.empty()
        for i in range(100):
            progress.progress(i + 1)
            status.write(f"Analysing profile of candidate... {i + 1}%")
            time.sleep(0.01)
        status.success("Analysis Complete ✅")

        pred = int(model.predict(details)[0])
        if pred == 1:
            anim = load_lottie("https://assets9.lottiefiles.com/packages/lf20_jbrw3hcz.json")
            if anim:
                st_lottie(anim, height=220)
            st.success("✨ Hurray!! You have got placement! ✨")
            st.markdown("### :orange[Best wishes for your future 🪷🪷]")
        else:
            st.warning("Oh no! Not likely to get placed with these inputs. Keep working hard 🪷")

else:
    st.title("About")
    st.write(
        "This project is created by Arya Gupta and predicts whether a candidate "
        "is likely to get placed based on academic and skill-related factors. "
        "The algorithm used is XGBClassifier trained on 10,000 student records."
    )