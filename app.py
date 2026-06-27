"""Streamlit 主界面

启动：streamlit run app.py
"""
import os
import tempfile

import streamlit as st

from modules.handwritten import predict_with_ml, predict_with_cnn
from modules.ocr import recognize_text
from modules.speech import transcribe_audio, transcribe_from_microphone
from modules.translator import TASK_MAP
from config import DASHSCOPE_API_KEY

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="英文翻译润色辅助系统",
    page_icon="🌐",
    layout="wide",
)
st.title("基于多源输入与大语言模型的英文翻译润色辅助系统")

# ============================================================
# 侧边栏
# ============================================================
input_method = st.sidebar.radio(
    "选择输入方式",
    ["手写汉字识别", "图片文字识别", "语音输入", "手动输入"],
)

# session state 初始化
if "recognized_text" not in st.session_state:
    st.session_state.recognized_text = ""

# ============================================================
# 输入区域
# ============================================================
st.header("输入")

if input_method == "手写汉字识别":
    st.info("上传手写汉字图片，系统将识别图片中的汉字字符。")
    uploaded = st.file_uploader("上传手写汉字图片", type=["png", "jpg", "jpeg"])
    model_choice = st.radio("选择识别模型", ["CNN", "SVM", "KNN", "随机森林"])

    if uploaded and st.button("识别汉字"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f:
            f.write(uploaded.read())
            temp_path = f.name
        try:
            if model_choice == "CNN":
                result, conf = predict_with_cnn(temp_path)
                st.success(f"识别结果：**{result}**（置信度：{conf:.2%}）")
            else:
                ml_map = {"SVM": "svm", "KNN": "knn", "随机森林": "rf"}
                result = predict_with_ml(temp_path, ml_map[model_choice])
                st.success(f"识别结果：**{result}**")
            st.session_state.recognized_text = result
        except Exception as e:
            st.error(f"识别失败：{e}")
        finally:
            os.unlink(temp_path)

elif input_method == "图片文字识别":
    st.info("上传包含文字的图片（英文句子截图、中文段落照片、PPT 截图等），系统将识别其中的文字。")
    uploaded = st.file_uploader("上传图片", type=["png", "jpg", "jpeg"])

    if uploaded and st.button("识别文字"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f:
            f.write(uploaded.read())
            temp_path = f.name
        try:
            with st.spinner("正在识别中..."):
                results = recognize_text(temp_path)
            if results:
                st.subheader("识别结果")
                all_text = []
                for item in results:
                    st.write(f"**{item['text']}** （置信度：{item['confidence']:.2%}）")
                    all_text.append(item["text"])
                st.session_state.recognized_text = " ".join(all_text)
            else:
                st.warning("未识别到文字，请尝试更清晰的图片。")
        except Exception as e:
            st.error(f"识别失败：{e}")
        finally:
            os.unlink(temp_path)

elif input_method == "语音输入":
    st.info("通过麦克风录音或上传音频文件，系统将识别语音内容。")
    tab1, tab2 = st.tabs(["麦克风录音", "上传音频文件"])

    with tab1:
        duration = st.slider("录音时长（秒）", 1, 15, 5)
        if st.button("开始录音"):
            try:
                with st.spinner(f"正在录音（{duration} 秒）..."):
                    text = transcribe_from_microphone(duration)
                st.success(f"识别结果：**{text}**")
                st.session_state.recognized_text = text
            except ImportError as e:
                st.error(f"缺少依赖：{e}")
            except Exception as e:
                st.error(f"录音识别失败：{e}")

    with tab2:
        audio_file = st.file_uploader("上传音频文件", type=["wav", "mp3", "m4a", "flac"])
        if audio_file and st.button("识别音频"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                f.write(audio_file.read())
                temp_path = f.name
            try:
                with st.spinner("正在识别中..."):
                    text = transcribe_audio(temp_path)
                st.success(f"识别结果：**{text}**")
                st.session_state.recognized_text = text
            except Exception as e:
                st.error(f"识别失败：{e}")
            finally:
                os.unlink(temp_path)

elif input_method == "手动输入":
    text = st.text_area("请输入中文或英文文本", height=150)
    if text:
        st.session_state.recognized_text = text

# ============================================================
# 翻译润色区域
# ============================================================
st.divider()
st.header("翻译与润色")

current_text = st.session_state.recognized_text
if current_text:
    st.code(current_text, language=None)
else:
    st.warning("请先通过上方输入方式获取文本。")

task_type = st.selectbox("选择任务", ["翻译", "语法纠错", "表达润色", "商务优化"])

if st.button("执行", disabled=not current_text):
    if not DASHSCOPE_API_KEY:
        st.error("请在 .env 文件或环境变量中设置 DASHSCOPE_API_KEY")
    else:
        try:
            with st.spinner(f"正在{task_type}..."):
                result = TASK_MAP[task_type](current_text)
            st.subheader(f"{task_type}结果")
            st.write(result)
        except RuntimeError as e:
            st.error(f"处理失败：{e}")
        except ValueError as e:
            st.warning(str(e))
