# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import datetime
import os
import requests
import json
import re

# ================= 1. 配置区 =================
API_KEY = "请输入你的API"
API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

# 👇 加上这一行，让全网都可以用这个请求头
headers = {
    "Authorization": f"Bearer {API_KEY.strip()}",
    "Content-Type": "application/json; charset=utf-8"
}

st.set_page_config(page_title="机器视觉导学", page_icon="👁️", layout="wide")
st.title("👁️ 《机器视觉》多智能体协同导学系统")

# ================= 2. 自动读取本地知识库 =================
if "chunks" not in st.session_state:
    st.session_state.chunks = []

if not st.session_state.chunks:
    with st.spinner("正在自动加载本地知识库..."):
        folder_path = "knowledge_base"
        all_text = ""

        if os.path.exists(folder_path):
            for filename in os.listdir(folder_path):
                if filename.endswith((".md", ".txt")):
                    with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as f:
                        all_text += f.read() + "\n"

            all_text = all_text.encode("utf-8", "ignore").decode("utf-8")

            # 智能切块
            sentences = re.split(r'(?<=[。！？\n])', all_text)
            current_chunk = ""
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence: continue
                if len(current_chunk) + len(sentence) <= 600:
                    current_chunk += sentence
                else:
                    if current_chunk: st.session_state.chunks.append(current_chunk)
                    current_chunk = sentence
            if current_chunk: st.session_state.chunks.append(current_chunk)

            st.success(f"✅ 知识库加载成功！共读取了 {len(st.session_state.chunks)} 个知识块。")
        else:
            st.error("❌ 找不到 knowledge_base 文件夹，请检查！")
# ================= 3. 多智能体协同区 =================
st.markdown("---")
st.header("🤖 智能体协同工作流")

if "tutor_answer" not in st.session_state:
    st.session_state.tutor_answer = ""
if "exam_question" not in st.session_state:
    st.session_state.exam_question = ""
if "exam_answer_key" not in st.session_state:
    st.session_state.exam_answer_key = ""

user_input = st.text_input("1. 向主讲助教提问：", placeholder="例：什么是缺陷检测技术？")

if st.button("启动协同：解答 + 出题", type="primary"):
    if not st.session_state.chunks or not user_input:
        st.warning("⚠️ 请确保知识库已加载，并输入了问题！")
    else:
        with st.spinner("Agent 1 (主讲助教) 正在检索并解答..."):
            # 检索逻辑
            relevant_chunks = []
            for chunk in st.session_state.chunks:
                if user_input in chunk or any(word in chunk for word in user_input.split()):
                    relevant_chunks.append(chunk)
                if len(relevant_chunks) >= 3: break
            if not relevant_chunks: relevant_chunks = st.session_state.chunks[:2]
            context = "\n\n".join(relevant_chunks)

            # 智能体 1：主讲助教
            prompt_tutor = f"你是一个助教。请根据资料回答学生问题。\n资料：{context}\n问题：{user_input}"
            try:
                data_tutor = {"model": "glm-4-flash", "messages": [{"role": "user", "content": prompt_tutor}],
                              "temperature": 0.1}
                response_tutor = requests.post(API_URL, headers=headers,
                                               data=json.dumps(data_tutor, ensure_ascii=False).encode('utf-8'))

                if response_tutor.status_code == 200:
                    st.session_state.tutor_answer = response_tutor.json()["choices"][0]["message"]["content"]

                    with st.spinner("Agent 2 (出题考官) 正在根据解答出题..."):
                        # 智能体 2：出题考官（强制分离题目和答案）
                        prompt_examiner = f"""你是一个考官。请出一道单选题（包含 A/B/C/D 选项）。
请严格按以下格式输出，绝对不要把答案写在题目里：
【题目】
（这里只放题目和ABCD选项）
【答案及解析】
（这里放正确答案和解析）

知识点：{st.session_state.tutor_answer}"""

                        data_examiner = {"model": "glm-4-flash",
                                         "messages": [{"role": "user", "content": prompt_examiner}], "temperature": 0.7}
                        response_examiner = requests.post(API_URL, headers=headers,
                                                          data=json.dumps(data_examiner, ensure_ascii=False).encode(
                                                              'utf-8'))

                        full_exam_text = response_examiner.json()["choices"][0]["message"]["content"]

                        if "【答案及解析】" in full_exam_text:
                            parts = full_exam_text.split("【答案及解析】")
                            st.session_state.exam_question = parts[0].replace("【题目】", "").strip()
                            st.session_state.exam_answer_key = parts[1].strip()
                        else:
                            st.session_state.exam_question = full_exam_text
                            st.session_state.exam_answer_key = "见题目末尾"
            except Exception as e:
                st.error(f"报错：{e}")

# 展示智能体 1 的结果
if st.session_state.tutor_answer:
    st.success("🧑‍🏫 智能体 1 (主讲助教) 回答：")
    st.info(st.session_state.tutor_answer)

# 展示智能体 2 的结果（已经藏起答案了）
if st.session_state.exam_question:
    st.warning("🧑‍💻 智能体 2 (出题考官) 随堂测验：")
    st.write(st.session_state.exam_question)

    student_answer = st.text_area("✍️ 你的答案（输入选项或解析）：")

    if st.button("提交答案给评审专家"):
        if student_answer:
            with st.spinner("Agent 3 (批改专家) 正在评价你的答案..."):
                # 智能体 3：批改专家
                prompt_grader = f"""你是一个批改专家。请根据标准答案，评价学生的作答。
如果答对了，给予鼓励；如果答错了，指出错误原因并给出复习建议。

题目：{st.session_state.exam_question}
标准答案：{st.session_state.exam_answer_key}
学生作答：{student_answer}"""

                data_grader = {"model": "glm-4-flash", "messages": [{"role": "user", "content": prompt_grader}],
                               "temperature": 0.3}

                try:
                    response_grader = requests.post(API_URL, headers=headers,
                                                    data=json.dumps(data_grader, ensure_ascii=False).encode('utf-8'))
                    grader_feedback = response_grader.json()["choices"][0]["message"]["content"]
                    st.error("🧑‍⚖️ 智能体 3 (批改专家) 评价：")
                    st.write(grader_feedback)
                except Exception as e:
                    st.error("批改调用失败")