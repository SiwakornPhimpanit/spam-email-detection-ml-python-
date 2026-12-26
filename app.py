import pandas as pd
import streamlit as st
from config import MODELS, FIG, REPORTS
from utils.file_manager import read

st.set_page_config(page_title="MailCheck • Spam detection", page_icon="✉️")
st.caption("MAILCHECK  /  ENGLISH EMAIL CLASSIFIER")
st.title("ตรวจอีเมลขยะ")
if not (MODELS / "model_config.json").exists():
    st.info("ฝึกโมเดลก่อนด้วย python -m src.train --demo")
    st.stop()


@st.cache_resource
def detector(version):
    from src.predict import Detector
    return Detector()


model = detector((MODELS / "model_config.json").stat().st_mtime_ns)
if model.config["demo"]:
    st.warning("โหมดทดลอง • ฝึกด้วยข้อความจำลอง 240 รายการ ผลนี้ใช้เพื่อการศึกษาเท่านั้น")
one, many, results = st.tabs(["ตรวจข้อความ", "ตรวจไฟล์ CSV", "ผลทดสอบ"])
with one:
    text = st.text_area("วางข้อความภาษาอังกฤษ", height=150,
                        placeholder="เช่น Team meeting tomorrow at ten")
    if st.button("ตรวจอีเมล", type="primary"):
        try:
            names, scores = model.predict([text])
            if names[0] == "spam":
                st.error("Spam · อีเมลขยะ")
            else:
                st.success("Ham · อีเมลปกติ")
            st.metric("คะแนน Spam", f"{scores[0]:.2%}")
            st.progress(float(scores[0]))
        except ValueError as exc:
            st.warning(str(exc))
    st.caption("ระบบอ่านสูงสุด 100 คำหลังทำความสะอาดข้อความ เกณฑ์ Spam อยู่ที่ 50%")
with many:
    upload = st.file_uploader("เลือก CSV แบบ UTF-8 ที่มีคอลัมน์ text", type="csv")
    if upload:
        try:
            output = model.batch(pd.read_csv(upload, keep_default_na=False))
            st.dataframe(output, hide_index=True)
            st.download_button("ดาวน์โหลดผล", output.to_csv(index=False).encode("utf-8-sig"),
                               "predictions.csv", "text/csv")
        except (ValueError, UnicodeError) as exc:
            st.warning(str(exc))
with results:
    if (REPORTS / "metrics.json").exists():
        data = read(REPORTS / "metrics.json")
        st.caption(data["source"])
        for col, (key, value) in zip(st.columns(3), [
            ("Accuracy", data["accuracy"]), ("Spam precision", data["spam"]["precision"]),
            ("Spam recall", data["spam"]["recall"])]):
            col.metric(key, f"{value:.1%}")
        for name in ["confusion_matrix", "accuracy", "loss", "spam_wordcloud", "ham_wordcloud"]:
            if (FIG / (name+".png")).exists():
                st.image(str(FIG / (name+".png")))
