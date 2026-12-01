# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import datetime
import os
import fitz
import requests
import json

# ================= 配置区 =================
# ⚠️ 这里必须纯英文、无空格！不要带中文！
API_KEY ="sk-你的API_KEY填在这里"
API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
# ==========================================

st.set_page_config(page_title="RAG 导学系统", page_icon="📚", layout="wide")
st.title("📚 基于 RAG 的智能课程导学系统")
st.markdown("**当前测试：上传你的PDF，让 AI 根据 PDF 内容回答！**")

uploaded_file = st.file_uploader("第一步：请上传你的课程 PDF 资料", type=["pdf"])
pdf_text = ""

if uploaded_file is not None:
    with st.spinner("正在读取 PDF 资料，请稍候..."):
        try:
            with open("temp.pdf", "wb") as f:
                f.write(uploaded_file.getbuffer())
            doc = fitz.open("temp.pdf")
            for page in doc:
                pdf_text += page.get_text()
            doc.close()

            # 彻底清洗非标准字符
            pdf_text = pdf_text.encode("utf-8", "ignore").decode("utf-8")
            st.success(f"✅ 资料读取成功！共提取了 {len(pdf_text)} 个字符。")
        except Exception as e:
            st.error(f"读取 PDF 失败，报错：{e}")

user_input = st.text_input("第二步：输入你的问题", placeholder="例：根据这份资料，什么是Canny边缘检测？")

if st.button("一键生成回答（RAG 模式）", type="primary"):
    if not pdf_text:
        st.warning("⚠️ 请先在上方上传一份 PDF 资料哦！")
    elif not user_input:
        st.warning("⚠️ 请输入你想问的问题！")
    else:
        with st.spinner("智能体正在查阅资料并思考..."):
            prompt = f"""你是一个严谨的助教。
请严格根据我提供的【参考资料】来回答【用户问题】。
如果参考资料中没有提及，请直接回答“资料中未提及”，绝对不要自己编造。

【参考资料】：
{pdf_text[:10000]}

【用户问题】：
{user_input}
"""
            try:
                headers = {
                    "Authorization": f"Bearer {API_KEY.strip()}",  # .strip() 去掉两边可能隐藏的空格
                    "Content-Type": "application/json; charset=utf-8"
                }
                data = {
                    "model": "glm-4-flash",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1
                }

                # 🚨 终极修复：手动将数据转为 UTF-8 编码的 JSON 字符串，绕开一切编码 Bug
                json_data = json.dumps(data, ensure_ascii=False).encode('utf-8')

                response = requests.post(API_URL, headers=headers, data=json_data)

                if response.status_code == 200:
                    result = response.json()
                    answer = result["choices"][0]["message"]["content"]

                    st.success("✅ 查阅完毕，回答如下：")
                    st.markdown(f"**回答：**\n\n{answer}")

                    if not os.path.exists("rag_log.csv"):
                        pd.DataFrame(columns=["时间", "提问", "回答"]).to_csv("rag_log.csv", index=False,
                                                                              encoding='utf-8-sig')
                    new_data = pd.DataFrame([{
                        "时间": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "提问": user_input,
                        "回答": answer[:50] + "..."
                    }])
                    new_data.to_csv("rag_log.csv", mode='a', header=False, index=False, encoding='utf-8-sig')
                else:
                    st.error(f"调用失败，返回：{response.status_code} - {response.text}")

            except Exception as e:
                st.error(f"运行报错：{e}")