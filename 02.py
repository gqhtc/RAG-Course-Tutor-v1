# -*- coding: utf-8 -*-
"""《机器视觉》师-机-生协同导学系统 —— 大模型平台风格界面（Streamlit）"""

import datetime
import html
import json
import os
import re

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# ================= 1. 配置区 =================
API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"


def load_api_key() -> str:
    """密钥不写入源码：优先环境变量，其次 .streamlit/secrets.toml。"""
    key = os.environ.get("ZHIPU_API_KEY", "")
    if not key:
        try:
            key = st.secrets["ZHIPU_API_KEY"]
        except Exception:
            key = ""
    return str(key).strip()


API_KEY = load_api_key()
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json; charset=utf-8",
}

st.set_page_config(
    page_title="机器视觉智慧课堂",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= 2. 全局样式 =================
st.markdown("""
<style>
/* ---------- 基础 ---------- */
html, body, .stApp, [class*="st-"] {
    font-family: "Inter", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei",
                 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}
.stApp { background-color: #ffffff !important; color: #111111; }
[data-testid="stAppViewContainer"] { background-color: #ffffff; }
[data-testid="stMain"] { background-color: #ffffff; }

/* ---------- 移除 Streamlit 原生痕迹 ---------- */
#MainMenu,
[data-testid="stMainMenu"],
footer,
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stDeployButton"],
[data-testid="stAppDeployButton"],
.stDeployButton,
[data-testid="stSidebarNav"],
[data-testid="stSidebarNavItems"] {
    display: none !important;
    visibility: hidden !important;
}

/* ---------- 左侧历史会话侧边栏 ---------- */
[data-testid="stSidebar"] {
    background: #f9f9f9 !important;
    border-right: 1px solid #eaeaea !important;
    width: 268px !important;
    min-width: 268px !important;
    z-index: 999000 !important;
}
[data-testid="stSidebarContent"] {
    background: #f9f9f9 !important;
    padding-top: 68px !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: 8px 14px 20px 14px !important;
}
[data-testid="stSidebar"] .block-container,
[data-testid="stSidebar"] [data-testid="stMainBlockContainer"] {
    padding: 0 !important;
}
/* 侧边栏折叠按钮：极简化 */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"] button {
    color: #8c8c8c !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stSidebarCollapsedControl"] button:hover {
    background: #f0f0f0 !important;
    color: #111111 !important;
}
/* 侧边栏按钮：整行幽灵按钮 */
[data-testid="stSidebar"] .stButton {
    width: 100% !important;
    display: block !important;
}
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] [data-testid^="stBaseButton"] {
    width: 100% !important;
    display: flex !important;
    justify-content: flex-start !important;
    text-align: left !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #3d3d3d !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 8px 10px !important;
    border-radius: 8px !important;
    min-height: 0 !important;
    line-height: 1.5 !important;
    transition: background .16s ease, color .16s ease !important;
}
[data-testid="stSidebar"] [data-testid^="stBaseButton"] > div {
    width: 100% !important;
    display: flex !important;
    justify-content: flex-start !important;
}
[data-testid="stSidebar"] .stButton > button p,
[data-testid="stSidebar"] [data-testid^="stBaseButton"] p,
[data-testid="stSidebar"] [data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"] {
    color: inherit !important;
    font-size: 13px !important;
    font-weight: inherit !important;
    text-align: left !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}
[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stSidebar"] [data-testid^="stBaseButton"]:hover {
    background: #efefef !important;
    color: #111111 !important;
}
/* 当前会话高亮 */
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: #ededed !important;
    color: #111111 !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
    color: #111111 !important;
    font-weight: 600 !important;
}
/* 新建对话按钮 */
.st-key-sb_new [data-testid^="stBaseButton"] {
    color: #111111 !important;
    font-weight: 500 !important;
    background: #efefef !important;
    border: 1px solid #e6e6e6 !important;
}
.st-key-sb_new [data-testid^="stBaseButton"]:hover {
    background: #e8e8e8 !important;
}
/* 分组标题 */
.sb-label {
    font-size: 11.5px;
    font-weight: 500;
    color: #9a9a9a;
    letter-spacing: 0.04em;
    padding: 18px 10px 8px 10px;
    margin: 0;
}
.sb-empty {
    font-size: 12.5px;
    color: #a0a0a0;
    line-height: 1.7;
    padding: 4px 10px 12px 10px;
    margin: 0;
}

/* ---------- 内容区：900px 绝对居中 ---------- */
.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 900px !important;
    padding: 92px 24px 140px 24px !important;
    margin: 0 auto !important;
}

/* ---------- 顶部导航（HTML 部分）：深色全宽导航栏 ---------- */
.topnav {
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    height: 60px;
    background: #161718;
    border-bottom: 1px solid #262728;
    z-index: 1000001;
    pointer-events: none;
}
.topnav-inner {
    height: 100%;
    max-width: 1440px;
    margin: 0 auto;
    padding: 0 28px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.topnav-logo {
    width: 26px;
    height: 26px;
    border-radius: 7px;
    background: #0055ff;
    color: #ffffff;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.06em;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 auto;
}
.topnav-name {
    font-size: 14.5px;
    font-weight: 600;
    color: #ffffff !important;
    letter-spacing: -0.01em;
}
.topnav-sep {
    width: 1px;
    height: 14px;
    background: rgba(255, 255, 255, 0.16);
    margin: 0 4px;
}
.topnav-sub {
    font-size: 12.5px;
    color: #e0e0e0 !important;
    letter-spacing: 0.02em;
}
/* 深色导航栏内所有文字强制浅色，避免被全局正文颜色覆盖 */
.topnav,
.topnav *,
.topnav-inner,
[data-testid="stMarkdownContainer"] .topnav-name,
[data-testid="stMarkdownContainer"] .topnav-sub {
    color: #ffffff !important;
}
.topnav-sub,
[data-testid="stMarkdownContainer"] .topnav-sub {
    color: #e0e0e0 !important;
}

/* ---------- 幽灵按钮（全局：无背景、无边框） ---------- */
.stButton > button,
.stFormSubmitButton > button,
[data-testid^="stBaseButton"] {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #3d3d3d !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.05rem !important;
    border-radius: 8px !important;
    transition: background .16s ease, color .16s ease !important;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover,
[data-testid^="stBaseButton"]:hover {
    background: #f5f5f5 !important;
    color: #111111 !important;
}
.stButton > button:focus,
.stFormSubmitButton > button:focus,
[data-testid^="stBaseButton"]:focus {
    box-shadow: none !important;
    outline: none !important;
}

/* ---------- 顶部导航按钮：深色背景上的分段控制器 ---------- */
.st-key-nav_switch {
    position: fixed !important;
    top: 13px !important;
    right: 24px !important;
    height: 34px !important;
    width: auto !important;
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-end !important;
    gap: 4px !important;
    background: transparent !important;
    z-index: 1000002 !important;
}
.st-key-nav_switch .stButton { width: auto; }
.st-key-nav_switch .stButton > button,
.st-key-nav_switch [data-testid^="stBaseButton"] {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    color: #e0e0e0 !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 6px 12px !important;
    border-radius: 7px !important;
    min-height: 0 !important;
    line-height: 1.4 !important;
}
/* 按钮文字包在 markdown 容器里，必须显式覆盖，否则会继承正文深色 */
.st-key-nav_switch [data-testid^="stBaseButton"] p,
.st-key-nav_switch [data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"] {
    color: #e0e0e0 !important;
    font-weight: 500 !important;
}
.st-key-nav_switch .stButton > button:hover,
.st-key-nav_switch [data-testid^="stBaseButton"]:hover {
    background: rgba(255, 255, 255, 0.08) !important;
    color: #ffffff !important;
}
.st-key-nav_switch [data-testid^="stBaseButton"]:hover p {
    color: #ffffff !important;
}
.st-key-nav_switch button[data-testid="stBaseButton-primary"] {
    background: rgba(255, 255, 255, 0.14) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
.st-key-nav_switch button[data-testid="stBaseButton-primary"] p,
.st-key-nav_switch button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] {
    color: #ffffff !important;
    font-weight: 600 !important;
}
.st-key-nav_switch button[data-testid="stBaseButton-primary"]:hover {
    background: rgba(255, 255, 255, 0.2) !important;
    color: #ffffff !important;
}
.st-key-nav_switch button[data-testid="stBaseButton-primary"]:hover p {
    color: #ffffff !important;
}

/* ---------- 学生端二级导航：分段控制器（Segmented Control） ---------- */
.st-key-subnav {
    width: fit-content !important;
    margin: 4px auto 10px auto !important;
    padding: 4px !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    gap: 2px !important;
    background: #f1f1f1 !important;
    border-radius: 8px !important;
}
.st-key-subnav > div {
    display: flex !important;
    align-items: center !important;
    gap: 2px !important;
}
.st-key-subnav .stButton > button,
.st-key-subnav [data-testid^="stBaseButton"] {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    color: #666666 !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 6px 18px !important;
    border-radius: 6px !important;
    min-height: 0 !important;
    line-height: 1.5 !important;
    transition: background .16s ease, color .16s ease !important;
}
.st-key-subnav [data-testid^="stBaseButton"] p,
.st-key-subnav [data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"] {
    color: #666666 !important;
    font-weight: 500 !important;
}
.st-key-subnav .stButton > button:hover,
.st-key-subnav [data-testid^="stBaseButton"]:hover {
    background: rgba(0, 0, 0, 0.04) !important;
    color: #111111 !important;
}
.st-key-subnav [data-testid^="stBaseButton"]:hover p {
    color: #111111 !important;
}
.st-key-subnav button[data-testid="stBaseButton-primary"] {
    background: #ffffff !important;
    color: #111111 !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06), 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}
.st-key-subnav button[data-testid="stBaseButton-primary"] p,
.st-key-subnav button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] {
    color: #111111 !important;
    font-weight: 600 !important;
}
.st-key-subnav button[data-testid="stBaseButton-primary"]:hover {
    background: #ffffff !important;
    color: #111111 !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06), 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}

/* ---------- 首屏欢迎语 ---------- */
.hero {
    text-align: center;
    padding: 122px 0 34px 0;
}
.hero-title {
    font-size: 28px;
    font-weight: 700;
    color: #0a0a0a;
    letter-spacing: -0.025em;
    line-height: 1.3;
    margin: 0;
}
.hero-note {
    font-size: 13.5px;
    color: #6b6b6b;
    margin-top: 12px;
    line-height: 1.7;
}

/* ---------- 输入区 ---------- */
.st-key-composer,
.st-key-auth,
.st-key-thread,
.st-key-taskcard {
    max-width: 760px !important;
    margin: 0 auto !important;
    width: 100% !important;
}
.st-key-composer { margin-top: 6px !important; }

[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 1px solid #e5e5e5 !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 28px rgba(17, 24, 39, 0.06) !important;
    padding: 10px 12px 10px 18px !important;
    min-height: 64px;
    transition: border-color .2s ease, box-shadow .2s ease;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #d8d8d8 !important;
    box-shadow: 0 10px 34px rgba(17, 24, 39, 0.10) !important;
}
[data-testid="stChatInput"] > div {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInputTextArea"] {
    font-size: 15px !important;
    color: #111111 !important;
    background: transparent !important;
    line-height: 1.6 !important;
}
[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stChatInputTextArea"]::placeholder {
    color: #b5b5b5 !important;
}

/* 发送按钮：透明图标 + 悬浮浅灰 */
[data-testid="stChatInputSubmitButton"],
[data-testid="stChatInputSubmitButton"] button {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 10px !important;
    color: #9a9a9a !important;
}
[data-testid="stChatInputSubmitButton"]:hover,
[data-testid="stChatInputSubmitButton"] button:hover {
    background: #f5f5f5 !important;
    color: #111111 !important;
}
[data-testid="stChatInputSubmitButton"]:disabled,
[data-testid="stChatInputSubmitButton"] button:disabled {
    background: transparent !important;
    color: #cfcfcf !important;
}
[data-testid="stChatInputSubmitButton"] svg { color: inherit !important; }
[data-testid="stBottom"] { background: transparent !important; }

.quick-row {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 0;
    margin-top: 16px;
    font-size: 12.5px;
    color: #8a8a8a;
}
.quick-item { white-space: nowrap; }
.quick-item + .quick-item::before {
    content: "·";
    margin: 0 10px;
    color: #d4d4d4;
}

/* ---------- 对话流 ---------- */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 20px 2px !important;
    gap: 0 !important;
    border-bottom: 1px solid #f5f5f5;
}
[data-testid^="stChatMessageAvatar"],
[class*="stChatMessageAvatar"] {
    display: none !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: #f7f7f8 !important;
    border-radius: 14px !important;
    padding: 16px 18px !important;
    border-bottom: none !important;
    margin-bottom: 6px;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
    font-size: 15px;
    line-height: 1.85;
    color: #232323;
    margin-bottom: 0.55rem;
}

/* ---------- 提示条 ---------- */
.note {
    font-size: 13px;
    line-height: 1.72;
    padding: 12px 16px;
    border-radius: 10px;
    background: #fafafa;
    border: 1px solid #ececec;
    color: #333333 !important;
    margin: 0 0 16px 0;
}
.note-ok { background: #f5faf6; border-color: #e0efe4; color: #1f5130 !important; }
.note-warn { background: #fdfaf3; border-color: #efe4cd; color: #6b4a0a !important; }
.note-error { background: #fdf6f6; border-color: #f2dfdf; color: #8f2f2f !important; }

/* ---------- 列表标题 ---------- */
.list-title {
    font-size: 17px;
    font-weight: 600;
    color: #1a1a1a !important;
    letter-spacing: -0.01em;
    margin: 0 0 4px 0;
}
.list-sub {
    font-size: 12.5px;
    color: #666666 !important;
    margin-bottom: 4px;
}

/* ---------- 待办任务卡片 ---------- */
.st-key-taskcard,
[data-testid="stMainBlockContainer"] .st-key-taskcard {
    background: #ffffff !important;
    border: 1px solid #eaeaea !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.02) !important;
    padding: 26px 26px 30px 26px !important;
}
.st-key-taskcard [data-testid="stExpander"] {
    border-top: 1px solid #f2f2f2 !important;
}
.st-key-taskcard [data-testid="stTextInputRootElement"] {
    background: #fafafa !important;
    border-color: #ececec !important;
}

/* ---------- 空状态 ---------- */
.empty {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 64px 24px 68px 24px;
}
.empty-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: #f6f6f7;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 16px;
}
.empty-icon svg { width: 21px; height: 21px; stroke: #b4b4b8; }
.empty-title {
    font-size: 14.5px;
    font-weight: 600;
    color: #1a1a1a !important;
    letter-spacing: -0.01em;
}
.empty-desc {
    font-size: 13px;
    color: #666666 !important;
    line-height: 1.75;
    margin-top: 8px;
    max-width: 360px;
}

/* ---------- 任务折叠列表 ---------- */
[data-testid="stExpander"] {
    border: none !important;
    border-top: 1px solid #f0f0f0 !important;
    border-radius: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}
[data-testid="stExpander"] details { border: none !important; }
[data-testid="stExpander"] summary {
    padding: 16px 2px !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    color: #222222 !important;
    transition: color .16s ease;
}
[data-testid="stExpander"] summary:hover { color: #0055ff !important; background: transparent !important; }
[data-testid="stExpander"] summary svg { color: #b8b8b8 !important; }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    padding: 0 2px 18px 2px !important;
}

/* ---------- 教师端分区标题 ---------- */
.section {
    display: flex;
    align-items: baseline;
    gap: 10px;
    margin: 40px 0 10px 0;
}
.section-index {
    font-size: 11.5px;
    font-weight: 600;
    color: #c7c7c7;
    letter-spacing: 0.06em;
}
.section-name {
    font-size: 16px;
    font-weight: 600;
    color: #111111;
    letter-spacing: -0.01em;
}
.section-desc {
    font-size: 13px;
    color: #666666;
    line-height: 1.7;
    margin: 0 0 16px 0;
}
.hairline {
    border: none !important;
    border-top: 1px solid #f0f0f0 !important;
    margin: 8px 0 0 0 !important;
}

/* ---------- 输入框 ---------- */
[data-testid="stTextInputRootElement"],
[data-baseweb="input"] {
    border: 1px solid #e5e5e5 !important;
    border-radius: 10px !important;
    background: #ffffff !important;
    transition: border-color .18s ease, box-shadow .18s ease;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-baseweb="input"]:focus-within {
    border-color: #0055ff !important;
    box-shadow: 0 0 0 3px rgba(0, 85, 255, 0.08) !important;
}
[data-testid="stTextInputField"],
[data-baseweb="input"] input {
    background: transparent !important;
    color: #111111 !important;
    font-size: 14px !important;
}
[data-testid="stTextInput"] label p,
[data-testid="stTextArea"] label p {
    font-size: 12.5px !important;
    font-weight: 500 !important;
    color: #666666 !important;
}

/* ---------- 表单 ---------- */
[data-testid="stForm"] {
    border: none !important;
    border-radius: 0 !important;
    padding: 0 !important;
    background: transparent !important;
}

/* ---------- 正文排版 ---------- */
[data-testid="stMarkdownContainer"] { font-size: 14px; color: #232323; }
[data-testid="stMarkdownContainer"] p { font-size: 14px; line-height: 1.8; }
/* 按钮文字：不套用正文深色，改为继承按钮自身颜色，避免浅色文字被覆盖成深灰 */
[data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"],
[data-testid^="stBaseButton"] p,
[data-testid="stChatInputSubmitButton"] [data-testid="stMarkdownContainer"] {
    color: inherit !important;
}
[data-testid="stMarkdownContainer"] h1 { font-size: 19px; font-weight: 600; color: #111111; }
[data-testid="stMarkdownContainer"] h2 { font-size: 17px; font-weight: 600; color: #111111; }
[data-testid="stMarkdownContainer"] h3 { font-size: 15px; font-weight: 600; color: #111111; }
[data-testid="stMarkdownContainer"] code {
    background: #f5f6f7;
    color: #0055ff;
    border-radius: 5px;
    padding: 1px 5px;
    font-size: 12.5px;
}
[data-testid="stMarkdownContainer"] blockquote {
    border-left: 2px solid #ececec;
    color: #6b6b6b;
    padding-left: 14px;
}
hr {
    border: none !important;
    border-top: 1px solid #f2f2f2 !important;
    margin: 32px 0 !important;
}

/* ---------- 使用说明弹窗 ---------- */
[data-testid="stDialog"] {
    background-color: rgba(15, 23, 42, 0.45) !important;
    backdrop-filter: blur(2px) !important;
    -webkit-backdrop-filter: blur(2px) !important;
}
[data-testid="stDialog"] > div {
    background: #ffffff !important;
    border: 1px solid #f0f0f0 !important;
    border-radius: 16px !important;
    box-shadow: 0 24px 80px rgba(0, 0, 0, 0.18) !important;
}
[data-testid="stDialog"] h2 {
    font-size: 17px !important;
    font-weight: 600 !important;
    color: #111111 !important;
    letter-spacing: -0.01em;
}
[data-testid="stDialog"] [data-testid="stMarkdownContainer"] p {
    font-size: 13.5px !important;
    line-height: 1.85 !important;
    color: #4a4a4a !important;
}
[data-testid="stDialog"] [data-testid="stMarkdownContainer"] h3 {
    font-size: 14px !important;
    font-weight: 600 !important;
    color: #111111 !important;
    margin: 22px 0 8px 0 !important;
}
[data-testid="stDialog"] [data-testid="stMarkdownContainer"] li {
    font-size: 13.5px !important;
    line-height: 1.85 !important;
    color: #4a4a4a !important;
    margin-bottom: 6px;
}
[data-testid="stDialog"] [data-testid="stMarkdownContainer"] strong {
    color: #111111 !important;
    font-weight: 600 !important;
}

/* ---------- 提示块 / 表格 ---------- */
[data-testid="stAlert"] {
    border: 1px solid #eaeaea !important;
    border-radius: 10px !important;
    background: #fafafa !important;
    box-shadow: none !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {
    font-size: 13.5px !important;
    line-height: 1.75 !important;
    color: #333333 !important;
}
[data-testid="stAlert"] svg { color: #666666 !important; }
[data-testid="stSpinner"] p { font-size: 13px !important; color: #666666 !important; }

/* ---------- 响应式 ---------- */
@media (max-width: 768px) {
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding: 84px 16px 110px 16px !important;
    }
    .st-key-nav_switch { right: 8px !important; }
    .topnav-inner { padding: 0 14px; }
    .topnav-sub, .topnav-sep { display: none; }
    .hero { padding: 84px 0 26px 0; }
    .hero-title { font-size: 23px; }
}
</style>
""", unsafe_allow_html=True)


# ================= 3. 通用小组件 =================
def notice(text: str, tone: str = "info") -> None:
    st.markdown(f'<div class="note note-{tone}">{text}</div>', unsafe_allow_html=True)


def hero(title: str, note: str = "") -> None:
    note_html = f'<div class="hero-note">{note}</div>' if note else ""
    st.markdown(
        f'<div class="hero"><div class="hero-title">{title}</div>{note_html}</div>',
        unsafe_allow_html=True,
    )


def quick_hints() -> None:
    st.markdown(
        """
        <div class="quick-row">
            <span class="quick-item">极速模型</span>
            <span class="quick-item">文档总结</span>
            <span class="quick-item">知识库</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state(title: str, desc: str = "") -> None:
    desc_html = f'<div class="empty-desc">{desc}</div>' if desc else ""
    st.markdown(
        f"""
        <div class="empty">
            <div class="empty-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke-width="1.7"
                     stroke-linecap="round" stroke-linejoin="round">
                    <path d="M3 8.5 12 4l9 4.5v7L12 20l-9-4.5z"/>
                    <path d="M3 8.5 12 13l9-4.5"/>
                    <path d="M12 13v7"/>
                </svg>
            </div>
            <div class="empty-title">{title}</div>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_head(index: str, name: str, desc: str) -> None:
    st.markdown(
        f'<div class="section"><span class="section-index">{index}</span>'
        f'<span class="section-name">{name}</span></div>'
        f'<div class="section-desc">{desc}</div>',
        unsafe_allow_html=True,
    )


@st.dialog("使用说明", width="medium")
def show_help_dialog() -> None:
    st.markdown("""
### 学生端使用指南

1. **登录**：在首屏填写学号与姓名，点击「开始对话」进入系统。
2. **提问**：在输入框中描述你的问题，AI 学伴会先定位知识点，再用提问引导你思考，不会直接给出答案。
3. **完成任务**：切换到「我的任务」，展开老师布置的题目，填写答案后提交，即可获得即时批改。

### 教师端使用指南

1. **智能备课**：输入备课主题，系统会结合本地知识库生成教学目标、重难点、导入案例与课堂互动问题。
2. **发布随堂任务**：输入任务要求，先让 AI 生成题目草稿，确认无误后一键发布给全班。
3. **学情诊断**：在学习日志基础上生成班级知识点掌握度雷达图，用于定位薄弱环节。

### 温馨提示

- 系统回答基于本地 RAG 知识库，请确保 `knowledge_base` 文件夹内已放置 `.md` 或 `.txt` 课程资料，否则检索结果会退化为通用回答。
- 对话与作业记录会保存至 `student_records.csv`，请勿在多人共用环境中随意删除。
- API Key 通过环境变量 `ZHIPU_API_KEY` 或 `.streamlit/secrets.toml` 读取，不会写入源码。
""")


# ================= 4. 初始化状态与日志 =================
if "chunks" not in st.session_state:
    st.session_state.chunks = []


def new_session() -> str:
    """创建并切换到新的空会话。"""
    seq = st.session_state.get("session_seq", 1) + 1
    st.session_state.session_seq = seq
    sid = f"session_{seq}"
    st.session_state.sessions[sid] = []
    st.session_state.session_titles[sid] = "新对话"
    st.session_state.current_session = sid
    return sid


if "sessions" not in st.session_state:
    st.session_state.sessions = {"session_1": []}
    st.session_state.session_titles = {"session_1": "新对话"}
    st.session_state.current_session = "session_1"
    st.session_state.session_seq = 1
if "view" not in st.session_state:
    st.session_state.view = "student"
if "student_tab" not in st.session_state:
    st.session_state.student_tab = "chat"

LOG_FILE = "student_records.csv"
if not os.path.exists(LOG_FILE):
    pd.DataFrame(columns=["时间", "学生ID", "交互类型", "提问/主题", "回答摘要", "评测结果"]).to_csv(
        LOG_FILE, index=False, encoding="utf-8-sig"
    )

# ================= 5. 自动读取本地知识库 =================
if not st.session_state.chunks:
    folder_path = "knowledge_base"
    all_text = ""
    if os.path.exists(folder_path):
        for filename in os.listdir(folder_path):
            if filename.endswith((".md", ".txt")):
                with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as f:
                    all_text += f.read() + "\n"

        sentences = re.split(r"(?<=[。！？\n])", all_text.encode("utf-8", "ignore").decode("utf-8"))
        current_chunk = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(current_chunk) + len(sentence) <= 600:
                current_chunk += sentence
            else:
                if current_chunk:
                    st.session_state.chunks.append(current_chunk)
                current_chunk = sentence
        if current_chunk:
            st.session_state.chunks.append(current_chunk)

# ================= 6. 顶部导航栏 =================
st.markdown(
    """
    <div class="topnav">
        <div class="topnav-inner">
            <div class="topnav-logo">MV</div>
            <div class="topnav-name">机器视觉智慧课堂</div>
            <div class="topnav-sep"></div>
            <div class="topnav-sub">AI 导学平台</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(key="nav_switch", horizontal=True):
    if st.button("学生端", key="nav_student", type="primary" if st.session_state.view == "student" else "secondary"):
        st.session_state.view = "student"
        st.rerun()
    if st.button("教师端", key="nav_teacher", type="primary" if st.session_state.view == "teacher" else "secondary"):
        st.session_state.view = "teacher"
        st.rerun()
    if st.session_state.get("student_id"):
        if st.button("退出", key="nav_logout"):
            del st.session_state.student_id
            del st.session_state.student_name
            st.rerun()
    if st.button("使用说明", key="nav_help"):
        show_help_dialog()

if not API_KEY:
    notice("未检测到 API Key，请设置环境变量 ZHIPU_API_KEY 或写入 .streamlit/secrets.toml。", "warn")

# ================= 7. 学生端 =================
if st.session_state.view == "student":

    # ---------- 登录 ----------
    if "student_id" not in st.session_state:
        hero("欢迎使用机器视觉智慧课堂", "请填写学号与姓名，学伴将基于课程知识库为你答疑")

        with st.container(key="auth"):
            with st.form(key="login_form"):
                col1, col2 = st.columns(2)
                with col1:
                    input_id = st.text_input("学号", placeholder="请输入学号")
                with col2:
                    input_name = st.text_input("姓名", placeholder="请输入姓名")

                submit_button = st.form_submit_button(label="开始对话", type="primary")

                if submit_button:
                    if input_id and input_name:
                        st.session_state.student_id = input_id
                        st.session_state.student_name = input_name
                        st.rerun()
                    else:
                        notice("学号和姓名不能为空，请补充后重试。", "warn")
        st.stop()

    # ---------- 二级切换 ----------
    with st.container(key="subnav", horizontal=True):
        if st.button("对话", key="tab_chat", type="primary" if st.session_state.student_tab == "chat" else "secondary"):
            st.session_state.student_tab = "chat"
            st.rerun()
        if st.button("我的任务", key="tab_tasks", type="primary" if st.session_state.student_tab == "tasks" else "secondary"):
            st.session_state.student_tab = "tasks"
            st.rerun()

    # ---------- 对话 ----------
    if st.session_state.student_tab == "chat":
        sid = st.session_state.current_session
        msgs = st.session_state.sessions[sid]
        stage = st.empty()

        with st.container(key="composer"):
            user_input = st.chat_input("给学伴发送消息，例如：Canny 为什么要先高斯滤波？")
            if not msgs:
                quick_hints()

        if user_input:
            is_first = len(msgs) == 0
            msgs.append({"role": "user", "content": user_input})
            if is_first:
                title = user_input[:10] + ("…" if len(user_input) > 10 else "")
                st.session_state.session_titles[sid] = title

            with st.spinner("学伴正在检索知识库..."):
                # RAG 检索
                relevant_chunks = [chunk for chunk in st.session_state.chunks if user_input in chunk][:2]
                if not relevant_chunks:
                    relevant_chunks = st.session_state.chunks[:2]
                context = "\n\n".join(
                    [f"【资料块{i + 1}】：{chunk}" for i, chunk in enumerate(relevant_chunks)]
                )

                prompt = f"""你是一个引导型AI学伴。请严格根据【参考资料】回答，但【绝对不要直接给出完整答案】。
    请先指出相关知识点在哪，然后反问学生一个问题引导思考。
    在回答时，必须使用引用标记，标明信息来源于哪一块。例如：“根据【资料块1】所述……”

    【参考资料】：{context}
    【学生提问】：{user_input}"""

                data = {"model": "glm-4-flash", "messages": [{"role": "user", "content": prompt}], "temperature": 0.5}
                try:
                    response = requests.post(
                        API_URL,
                        headers=headers,
                        data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
                    )
                    answer = response.json()["choices"][0]["message"]["content"]
                    msgs.append({"role": "assistant", "content": answer})

                    pd.DataFrame(
                        [
                            {
                                "时间": datetime.datetime.now().strftime("%H:%M:%S"),
                                "学号": st.session_state.student_id,
                                "姓名": st.session_state.student_name,
                                "交互类型": "提问答疑",
                                "提问/主题": user_input,
                                "回答摘要": answer[:30] + "...",
                                "评测结果": "待跟踪",
                            }
                        ]
                    ).to_csv(LOG_FILE, mode="a", header=False, index=False, encoding="utf-8-sig")
                except Exception as e:
                    notice(f"请求失败：{e}", "error")

        with stage.container():
            if not msgs:
                hero("有什么可以帮您？")
            else:
                with st.container(key="thread"):
                    for msg in msgs:
                        st.chat_message(msg["role"]).write(msg["content"])

    # ---------- 我的任务 ----------
    else:
        with st.container(key="taskcard"):
            tasks = []
            if os.path.exists("assignments.json"):
                try:
                    with open("assignments.json", "r", encoding="utf-8") as f:
                        tasks = json.load(f)
                except Exception:
                    notice("读取任务失败，可能是文件格式损坏。", "error")

            st.markdown(
                f'<div class="list-title">待办任务</div>'
                f'<div class="list-sub">共 {len(tasks)} 项 · 提交后可获得即时批改</div>',
                unsafe_allow_html=True,
            )

            if not tasks:
                empty_state("暂无新任务", "老师还没有布置新的随堂任务，你可以回到对话页自由提问。")
            else:
                for idx, task in enumerate(tasks):
                    with st.expander(f"{task['topic']} · 发布于 {task['time']}"):
                        st.write(task["content"])

                        ans_key = f"ans_{idx}"
                        student_ans = st.text_input("在此输入你的答案或解题思路", key=ans_key)

                        if st.button("提交给老师", key=f"submit_{idx}"):
                            if student_ans:
                                with st.spinner("提交并批改中..."):
                                    prompt_grade = (
                                        f"题目：{task['content']}\n学生作答：{student_ans}\n"
                                        "请判断对错，并给出简短评语。"
                                    )
                                    data = {
                                        "model": "glm-4-flash",
                                        "messages": [{"role": "user", "content": prompt_grade}],
                                        "temperature": 0.1,
                                    }
                                    res = requests.post(
                                        API_URL,
                                        headers=headers,
                                        data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
                                    )
                                    grade_res = res.json()["choices"][0]["message"]["content"]
                                    st.success(grade_res)

                                    is_correct = (
                                        "正确" if "错误" not in grade_res and "不对" not in grade_res else "错误"
                                    )
                                    pd.DataFrame(
                                        [
                                            {
                                                "时间": datetime.datetime.now().strftime("%H:%M:%S"),
                                                "学号": st.session_state.student_id,
                                                "姓名": st.session_state.student_name,
                                                "交互类型": "完成作业",
                                                "提问/主题": task["topic"],
                                                "回答摘要": student_ans[:30] + "...",
                                                "评测结果": is_correct,
                                            }
                                        ]
                                    ).to_csv(LOG_FILE, mode="a", header=False, index=False, encoding="utf-8-sig")
                            else:
                                notice("答案不能为空，请先填写再提交。", "warn")

# ================= 8. 教师端 =================
else:
    st.markdown(
        '<div class="list-title" style="margin-top:6px">教师工作台</div>'
        '<div class="list-sub">备课、出题与学情诊断</div>',
        unsafe_allow_html=True,
    )

    # ---------- 智能备课 ----------
    section_head("01", "智能备课", "基于本地知识库片段，生成教学目标、重难点、导入案例与课堂互动问题。")

    topic = st.text_input("备课主题", placeholder="例：缺陷检测", key="lesson_topic", label_visibility="collapsed")
    if st.button("生成教案"):
        if topic:
            with st.spinner("AI 正在结合教材生成深度教案..."):
                relevant_chunks = [chunk for chunk in st.session_state.chunks if topic in chunk][:3]
                context = (
                    "\n\n".join([f"【教材片段{i + 1}】：{chunk}" for i, chunk in enumerate(relevant_chunks)])
                    if relevant_chunks
                    else "本地未找到，请通用生成。"
                )
                prompt_teacher = (
                    f"你是一位工科教授。请根据资料为“{topic}”写教案。"
                    f"包含：教学目标、重难点、导入案例、课堂互动问题。\n资料：{context}"
                )
                data = {
                    "model": "glm-4-flash",
                    "messages": [{"role": "user", "content": prompt_teacher}],
                    "temperature": 0.4,
                }
                try:
                    res = requests.post(
                        API_URL,
                        headers=headers,
                        data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
                    )
                    st.markdown(res.json()["choices"][0]["message"]["content"])
                except Exception:
                    notice("生成失败，请稍后重试。", "error")
        else:
            notice("请先输入备课主题。", "warn")

    st.markdown('<hr class="hairline">', unsafe_allow_html=True)

    # ---------- 布置随堂任务 ----------
    section_head("02", "布置随堂任务", "先让 AI 生成题目草稿，确认无误后一键发布给全班学生。")

    task_topic = st.text_input(
        "任务主题 / 要求",
        placeholder="例：关于 Canny 边缘检测的 2 道选择题",
        label_visibility="collapsed",
    )

    if st.button("让 AI 生成题目草稿"):
        if task_topic:
            with st.spinner("AI 正在出题..."):
                prompt_gen = (
                    f"你是一个机器视觉课程的老师。请针对主题：'{task_topic}'，"
                    "生成具体的随堂练习题（包含题目和选项）。"
                )
                data = {
                    "model": "glm-4-flash",
                    "messages": [{"role": "user", "content": prompt_gen}],
                    "temperature": 0.7,
                }
                try:
                    res = requests.post(
                        API_URL,
                        headers=headers,
                        data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
                    )
                    st.session_state.task_draft = res.json()["choices"][0]["message"]["content"]
                    st.info(st.session_state.task_draft)
                except Exception:
                    notice("生成失败，请重试。", "error")
        else:
            notice("请先输入任务主题。", "warn")

    if "task_draft" in st.session_state:
        if st.button("确认发布任务给全班"):
            try:
                assignments = []
                if os.path.exists("assignments.json"):
                    with open("assignments.json", "r", encoding="utf-8") as f:
                        assignments = json.load(f)

                new_task = {
                    "topic": task_topic,
                    "content": st.session_state.task_draft,
                    "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                }
                assignments.append(new_task)

                with open("assignments.json", "w", encoding="utf-8") as f:
                    json.dump(assignments, f, ensure_ascii=False, indent=2)

                notice("任务已成功发布，学生端刷新页面即可看到。", "ok")
                del st.session_state.task_draft
            except Exception as e:
                notice(f"任务发布失败：{e}", "error")

    st.markdown('<hr class="hairline">', unsafe_allow_html=True)

    # ---------- 班级学情诊断 ----------
    section_head("03", "班级学情诊断", "基于学生学习日志，生成知识点掌握度雷达图。")

    if os.path.exists(LOG_FILE):
        try:
            df = pd.read_csv(LOG_FILE, on_bad_lines="skip")
            st.dataframe(df.tail(5))

            if st.button("生成学情雷达图"):
                with st.spinner("AI 认知诊断专家正在分析数据..."):
                    data_str = df.to_string(index=False)
                    prompt_analysis = f"""根据以下学习日志：
{data_str}

请对学生在以下几个维度的掌握度打分（0-100分）：图像基础、边缘提取、缺陷检测、三维重构。
请【严格】只输出一个 JSON 格式，不要有其他废话，格式如下：
{{"图像基础": 80, "边缘提取": 60, "缺陷检测": 45, "三维重构": 30}}"""

                    data = {
                        "model": "glm-4-flash",
                        "messages": [{"role": "user", "content": prompt_analysis}],
                        "temperature": 0.1,
                    }

                    try:
                        res = requests.post(
                            API_URL,
                            headers=headers,
                            data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
                        )
                        result_text = res.json()["choices"][0]["message"]["content"]

                        # 防御性解析：只截取大括号里面的内容
                        json_str = result_text[result_text.find("{"):result_text.rfind("}") + 1]
                        scores = json.loads(json_str)

                        fig = px.line_polar(
                            r=list(scores.values()),
                            theta=list(scores.keys()),
                            line_close=True,
                            range_r=[0, 100],
                            title="班级知识点掌握度雷达图",
                        )
                        fig.update_traces(
                            fill="toself",
                            line_color="#0055ff",
                            fillcolor="rgba(0, 85, 255, 0.12)",
                        )
                        fig.update_layout(
                            template="plotly_white",
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(
                                family="Inter, PingFang SC, Microsoft YaHei, sans-serif",
                                size=12,
                                color="#4a4a4a",
                            ),
                            title=dict(
                                text="班级知识点掌握度雷达图",
                                font=dict(size=14, color="#111111"),
                            ),
                            polar=dict(
                                radialaxis=dict(
                                    range=[0, 100],
                                    gridcolor="#ececec",
                                    tickfont=dict(size=10, color="#9b9b9b"),
                                ),
                                angularaxis=dict(gridcolor="#ececec"),
                            ),
                            margin=dict(l=40, r=40, t=56, b=30),
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    except Exception:
                        notice("AI 返回的数据格式有误，无法绘制图表，请重新点击生成。", "error")
        except Exception:
            notice("读取数据表失败，可能是文件格式损坏。", "error")
    else:
        notice("暂无学生数据，请让学生端先进行几次提问和测验。")

# ================= 9. 左侧历史会话侧边栏（最后渲染，保证标题实时更新） =================
if st.session_state.get("student_id"):
    with st.sidebar:
        with st.container(key="sb_new"):
            if st.button("＋ 新建对话", key="sb_new_btn", use_container_width=True):
                new_session()
                st.session_state.view = "student"
                st.session_state.student_tab = "chat"
                st.rerun()

        st.markdown('<div class="sb-label">历史对话</div>', unsafe_allow_html=True)

        for sid in reversed(list(st.session_state.sessions.keys())):
            title = st.session_state.session_titles.get(sid, "新对话")
            if title == "新对话" and st.session_state.sessions.get(sid):
                first_msg = next(
                    (m["content"] for m in st.session_state.sessions[sid] if m["role"] == "user"),
                    "",
                )
                if first_msg:
                    title = first_msg[:10] + ("…" if len(first_msg) > 10 else "")
                    st.session_state.session_titles[sid] = title
            is_current = sid == st.session_state.current_session
            if st.button(
                title,
                key=f"sb_{sid}",
                use_container_width=True,
                type="primary" if is_current else "secondary",
            ):
                st.session_state.current_session = sid
                st.session_state.view = "student"
                st.session_state.student_tab = "chat"
                st.rerun()
