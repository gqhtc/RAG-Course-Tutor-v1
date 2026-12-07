# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import datetime
import os
import requests
import json
import re
import plotly.express as px  # 导入画图库

# ================= 1. 配置区 =================
API_KEY = "sk-请输入你的API"  # ⚠️⚠️⚠️ 请在这里填入你真实的智谱 API Key！（注意保留双引号）
API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
headers = {"Authorization": f"Bearer {API_KEY.strip()}", "Content-Type": "application/json; charset=utf-8"}

st.set_page_config(page_title="机器视觉智慧课堂", page_icon="👁️", layout="wide")
st.title("👁️ 《机器视觉》师-机-生协同导学系统")

# ================= 2. 初始化状态与日志 =================
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "messages" not in st.session_state:
    st.session_state.messages = []

LOG_FILE = "student_records.csv"
if not os.path.exists(LOG_FILE):
    pd.DataFrame(columns=["时间", "学生ID", "交互类型", "提问/主题", "回答摘要", "评测结果"]).to_csv(LOG_FILE,index=False,encoding='utf-8-sig')

# ================= 3. 自动读取本地知识库 =================
if not st.session_state.chunks:
    folder_path = "knowledge_base"
    all_text = ""
    if os.path.exists(folder_path):
        for filename in os.listdir(folder_path):
            if filename.endswith((".md", ".txt")):
                with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as f:
                    all_text += f.read() + "\n"

        sentences = re.split(r'(?<=[。！？\n])', all_text.encode("utf-8", "ignore").decode("utf-8"))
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
# ================= 4. 界面布局与身份切换 =================
role = st.sidebar.radio("切换身份", ["学生端 (AI学伴)", "教师端 (AI助教)"])

# ================= 5. 学生端功能 =================
if role == "学生端 (AI学伴)":

    # 🔐 登录验证机制
    if "student_id" not in st.session_state:
        st.info("👋 欢迎使用《机器视觉》AI学伴，请先登记你的信息：")
        # 使用 st.form 将输入框和按钮绑定
        with st.form(key='login_form'):
            col1, col2 = st.columns(2)
            with col1:
                input_id = st.text_input("请输入学号：")
            with col2:
                input_name = st.text_input("请输入姓名：")

            # 注意这里必须用 st.form_submit_button
            submit_button = st.form_submit_button(label='进入系统', type="primary")

            if submit_button:
                if input_id and input_name:
                    st.session_state.student_id = input_id
                    st.session_state.student_name = input_name
                    st.rerun()
                else:
                    st.warning("⚠️ 学号和姓名不能为空！")
        st.stop()

    st.success(f"🎓 欢迎你，{st.session_state.student_name} 同学！(学号: {st.session_state.student_id})")
    if st.sidebar.button("退出当前账号"):
        del st.session_state.student_id
        del st.session_state.student_name
        st.rerun()

    # 📥 接收老师布置的任务
    st.markdown("### 📋 你的待办任务")
    if os.path.exists("assignments.json"):
        import json

        try:
            with open("assignments.json", "r", encoding="utf-8") as f:
                assignments = json.load(f)

            if not assignments:
                st.info("暂时没有老师布置的新任务哦，你可以自由向学伴提问。")
            else:
                for idx, task in enumerate(assignments):
                    with st.expander(f"📌 {task['topic']} - 发布于 {task['time']}"):
                        st.write(task['content'])

                        ans_key = f"ans_{idx}"
                        student_ans = st.text_input("在此输入你的答案或解题思路：", key=ans_key)

                        if st.button("提交给老师", key=f"submit_{idx}"):
                            if student_ans:
                                with st.spinner("提交并批改中..."):
                                    prompt_grade = f"题目：{task['content']}\n学生作答：{student_ans}\n请判断对错，并给出简短评语。"
                                    data = {"model": "glm-4-flash",
                                            "messages": [{"role": "user", "content": prompt_grade}], "temperature": 0.1}
                                    res = requests.post(API_URL, headers=headers,
                                                        data=json.dumps(data, ensure_ascii=False).encode('utf-8'))
                                    grade_res = res.json()["choices"][0]["message"]["content"]
                                    st.success(grade_res)

                                    is_correct = "正确" if "错误" not in grade_res and "不对" not in grade_res else "错误"
                                    pd.DataFrame([{
                                        "时间": datetime.datetime.now().strftime("%H:%M:%S"),
                                        "学号": st.session_state.student_id,
                                        "姓名": st.session_state.student_name,
                                        "交互类型": "完成作业",
                                        "提问/主题": task['topic'],
                                        "回答摘要": student_ans[:30] + "...",
                                        "评测结果": is_correct
                                    }]).to_csv(LOG_FILE, mode='a', header=False, index=False, encoding='utf-8-sig')
                            else:
                                st.warning("答案不能为空哦！")
        except Exception as e:
            st.error("读取任务失败，可能是文件格式损坏。")
    else:
        st.info("暂时没有老师布置的新任务哦。")

    st.markdown("---")
    # 💬 自由答疑部分
    st.markdown("### 💬 自由提问")
    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    user_input = st.chat_input("向学伴提问（学伴会引导你思考）")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.chat_message("user").write(user_input)

        with st.spinner("学伴正在检索知识库..."):
            # RAG 检索
            relevant_chunks = [chunk for chunk in st.session_state.chunks if user_input in chunk][:2]
            if not relevant_chunks:
                relevant_chunks = st.session_state.chunks[:2]
            context = "\n\n".join([f"【资料块{i + 1}】：{chunk}" for i, chunk in enumerate(relevant_chunks)])

            prompt = f"""你是一个引导型AI学伴。请严格根据【参考资料】回答，但【绝对不要直接给出完整答案】。
    请先指出相关知识点在哪，然后反问学生一个问题引导思考。
    在回答时，必须使用引用标记，标明信息来源于哪一块。例如：“根据【资料块1】所述……”

    【参考资料】：{context}
    【学生提问】：{user_input}"""

            data = {"model": "glm-4-flash", "messages": [{"role": "user", "content": prompt}], "temperature": 0.5}
            try:
                response = requests.post(API_URL, headers=headers,
                                         data=json.dumps(data, ensure_ascii=False).encode('utf-8'))
                answer = response.json()["choices"][0]["message"]["content"]
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.chat_message("assistant").write(answer)

                pd.DataFrame([{
                    "时间": datetime.datetime.now().strftime("%H:%M:%S"),
                    "学号": st.session_state.student_id,
                    "姓名": st.session_state.student_name,
                    "交互类型": "提问答疑",
                    "提问/主题": user_input,
                    "回答摘要": answer[:30] + "...",
                    "评测结果": "待跟踪"
                }]).to_csv(LOG_FILE, mode='a', header=False, index=False, encoding='utf-8-sig')
            except Exception as e:
                st.error(f"请求失败: {e}")
# ================= 6. 教师端功能 =================
elif role == "教师端 (AI助教)":
    st.header("👨‍🏫 AI助教 (教学辅助与学情诊断)")

    # 定义三个标签页
    tab1, tab2, tab3 = st.tabs(["📝 智能备课", "📊 班级学情诊断", "📢 布置随堂任务"])

    # ---------- 模块1：智能备课 ----------
    with tab1:
        st.subheader("生成高质量教案")
        topic = st.text_input("请输入备课主题", placeholder="例：缺陷检测", key="lesson_topic")
        if st.button("生成教案", type="primary"):
            if topic:
                with st.spinner("AI正在结合教材生成深度教案..."):
                    relevant_chunks = [chunk for chunk in st.session_state.chunks if topic in chunk][:3]
                    context = "\n\n".join([f"【教材片段{i + 1}】：{chunk}" for i, chunk in
                                           enumerate(relevant_chunks)]) if relevant_chunks else "本地未找到，请通用生成。"
                    prompt_teacher = f"你是一位工科教授。请根据资料为“{topic}”写教案。包含：教学目标、重难点、导入案例、课堂互动问题。\n资料：{context}"
                    data = {"model": "glm-4-flash", "messages": [{"role": "user", "content": prompt_teacher}],
                            "temperature": 0.4}
                    try:
                        res = requests.post(API_URL, headers=headers,
                                            data=json.dumps(data, ensure_ascii=False).encode('utf-8'))
                        st.markdown(res.json()["choices"][0]["message"]["content"])
                    except Exception as e:
                        st.error("生成失败，请稍后重试")

    # ---------- 模块2：布置随堂任务 ----------
    with tab3:
        st.subheader("发布随堂练习 / 课后任务")
        task_topic = st.text_input("请输入任务主题/要求：", placeholder="例：关于 Canny 边缘检测的 2 道选择题")

        if st.button("让 AI 生成题目草稿"):
            if task_topic:
                with st.spinner("AI 正在出题..."):
                    prompt_gen = f"你是一个机器视觉课程的老师。请针对主题：'{task_topic}'，生成具体的随堂练习题（包含题目和选项）。"
                    data = {"model": "glm-4-flash", "messages": [{"role": "user", "content": prompt_gen}],
                            "temperature": 0.7}
                    try:
                        res = requests.post(API_URL, headers=headers,
                                            data=json.dumps(data, ensure_ascii=False).encode('utf-8'))
                        st.session_state.task_draft = res.json()["choices"][0]["message"]["content"]
                        st.info(st.session_state.task_draft)
                    except Exception as e:
                        st.error("生成失败，请重试")

        # 确认发布逻辑
        if "task_draft" in st.session_state:
            st.markdown("---")
            st.write("如果你觉得上面的题目合适，请点击下方按钮正式发布：")
            if st.button("✅ 确认发布任务给全班", type="primary"):
                import json

                try:
                    assignments = []
                    if os.path.exists("assignments.json"):
                        with open("assignments.json", "r", encoding="utf-8") as f:
                            assignments = json.load(f)

                    new_task = {
                        "topic": task_topic,
                        "content": st.session_state.task_draft,
                        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
                    }
                    assignments.append(new_task)

                    with open("assignments.json", "w", encoding="utf-8") as f:
                        json.dump(assignments, f, ensure_ascii=False, indent=2)

                    st.success("🎉 任务已成功发布！学生端刷新网页即可看到。")
                    del st.session_state.task_draft
                except Exception as e:
                    st.error(f"任务发布失败: {e}")
    # ---------- 模块3：班级学情诊断 ----------
    with tab2:
        st.subheader("📈 班级学情诊断")

        if os.path.exists(LOG_FILE):
            try:
                # 使用 on_bad_lines='skip' 防止脏数据导致整个页面崩溃
                df = pd.read_csv(LOG_FILE, on_bad_lines='skip')
                st.dataframe(df.tail(5))  # 展示最近5条记录

                if st.button("生成学情雷达图", type="primary"):
                    with st.spinner("AI 认知诊断专家正在分析数据..."):
                        data_str = df.to_string(index=False)
                        prompt_analysis = f"""根据以下学习日志：
{data_str}

请对学生在以下几个维度的掌握度打分（0-100分）：图像基础、边缘提取、缺陷检测、三维重构。
请【严格】只输出一个 JSON 格式，不要有其他废话，格式如下：
{{"图像基础": 80, "边缘提取": 60, "缺陷检测": 45, "三维重构": 30}}"""

                        data = {"model": "glm-4-flash", "messages": [{"role": "user", "content": prompt_analysis}],
                                "temperature": 0.1}

                        try:
                            res = requests.post(API_URL, headers=headers,
                                                data=json.dumps(data, ensure_ascii=False).encode('utf-8'))
                            result_text = res.json()["choices"][0]["message"]["content"]

                            # 防御性解析：只截取大括号里面的内容
                            json_str = result_text[result_text.find('{'):result_text.rfind('}') + 1]
                            scores = json.loads(json_str)

                            import plotly.express as px

                            # 画雷达图
                            fig = px.line_polar(r=list(scores.values()), theta=list(scores.keys()), line_close=True,
                                                range_r=[0, 100], title="班级知识点掌握度雷达图")
                            fig.update_traces(fill='toself')
                            st.plotly_chart(fig, use_container_width=True)

                        except Exception as json_e:
                            st.error("AI 返回的数据格式有误，无法绘制图表，请重新点击生成。")
            except Exception as e:
                st.error("读取数据表失败，可能是文件格式损坏。")
        else:
            st.info("暂无学生数据，请让学生端先进行几次提问和测验。")