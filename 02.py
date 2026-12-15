# -*- coding: utf-8 -*-
"""《机器视觉》师-机-生协同导学系统 —— 大模型平台风格界面（Streamlit）"""

import datetime
import html
import json
import os
import re

import pandas as pd
import requests
import streamlit as st

try:
    import plotly.express as px

    PX_OK = True
except Exception:  # 缺少 plotly 时雷达图退化为本地条形图，其余功能不受影响
    px = None
    PX_OK = False

try:
    import cv2
    import numpy as np

    CV_OK = True
except Exception:  # 缺少 OpenCV 时页面仍可运行，实验台给出提示
    cv2 = None
    np = None
    CV_OK = False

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
.stApp {
    background-color: #ffffff !important;
    color: #111111;
    line-height: 1.7;
    letter-spacing: 0.01em;
}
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
/* 当前会话 / 新建对话高亮：白底浅灰边，明确可点 */
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: #ededed !important;
    color: #111111 !important;
    font-weight: 600 !important;
    border: 1px solid #e0e0e0 !important;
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

/* ---------- 按钮：白底 + 极淡边框，明确可点击 ---------- */
.stButton > button,
.stFormSubmitButton > button,
[data-testid^="stBaseButton"] {
    background: #ffffff !important;
    background-color: #ffffff !important;
    border: 1px solid #dcdcdc !important;
    box-shadow: none !important;
    color: #1a1a1a !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.05rem !important;
    border-radius: 8px !important;
    min-height: 38px;
    line-height: 1.5 !important;
    transition: background .16s ease, border-color .16s ease, color .16s ease !important;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover,
[data-testid^="stBaseButton"]:hover {
    background: #f7f7f7 !important;
    border-color: #cfcfcf !important;
    color: #111111 !important;
}
.stButton > button:focus,
.stFormSubmitButton > button:focus,
[data-testid^="stBaseButton"]:focus {
    box-shadow: none !important;
    outline: none !important;
    border-color: #bdbdbd !important;
}
/* 主按钮：同样保持白底，用蓝色边框与文字区分层级 */
.stButton > button[data-testid="stBaseButton-primary"],
.stFormSubmitButton > button[data-testid="stBaseButton-primary"] {
    background: #ffffff !important;
    border-color: #0055ff !important;
    color: #0055ff !important;
    font-weight: 600 !important;
}
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stFormSubmitButton > button[data-testid="stBaseButton-primary"]:hover {
    background: #f5f8ff !important;
    border-color: #0055ff !important;
    color: #0044d0 !important;
}
/* 按钮内文字跟随按钮颜色 */
.stButton > button p,
.stFormSubmitButton > button p,
[data-testid^="stBaseButton"] p {
    color: inherit !important;
    line-height: 1.5 !important;
    letter-spacing: 0.01em !important;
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
[data-testid="stBottom"] {
    background: #ffffff !important;
    border-top: 1px solid #f5f5f5 !important;
}

/* 对话记录区：独立内滚动，避免整页无限拉长 */
.st-key-thread {
    max-height: calc(100vh - 320px) !important;
    overflow-y: auto !important;
    overscroll-behavior: contain !important;
    padding: 4px 8px 4px 2px !important;
    scrollbar-width: thin;
    scrollbar-color: #e4e4e4 transparent;
}
.st-key-thread::-webkit-scrollbar { width: 6px; }
.st-key-thread::-webkit-scrollbar-thumb {
    background: #e4e4e4;
    border-radius: 3px;
}
.st-key-thread::-webkit-scrollbar-track { background: transparent; }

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
    letter-spacing: 0;
    line-height: 1.55;
    margin: 0 0 6px 0;
}
.list-sub {
    font-size: 12.5px;
    color: #666666 !important;
    line-height: 1.8;
    letter-spacing: 0.012em;
    margin-bottom: 6px;
}

/* ---------- 待办任务卡片 ---------- */
.st-key-taskcard,
[data-testid="stMainBlockContainer"] .st-key-taskcard {
    background: #ffffff !important;
    border: 1px solid #eaeaea !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.02) !important;
    padding: 30px 30px 34px 30px !important;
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
    margin: 46px 0 9px 0;
}
.section-index {
    font-size: 11.5px;
    font-weight: 600;
    color: #c7c7c7;
    letter-spacing: 0.08em;
    line-height: 1.5;
}
.section-name {
    font-size: 16px;
    font-weight: 600;
    color: #111111;
    letter-spacing: 0;
    line-height: 1.5;
}
.section-desc {
    font-size: 13px;
    color: #666666;
    line-height: 1.9;
    letter-spacing: 0.012em;
    margin: 0 0 20px 0;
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
[data-testid="stMarkdownContainer"] { font-size: 14px; color: #232323; line-height: 1.85; }
[data-testid="stMarkdownContainer"] p {
    font-size: 14px;
    line-height: 1.85;
    letter-spacing: 0.012em;
}
/* 按钮文字：不套用正文深色，改为继承按钮自身颜色，避免浅色文字被覆盖成深灰 */
[data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"],
[data-testid^="stBaseButton"] p,
[data-testid="stChatInputSubmitButton"] [data-testid="stMarkdownContainer"] {
    color: inherit !important;
}
[data-testid="stMarkdownContainer"] h1 { font-size: 19px; font-weight: 600; color: #111111; line-height: 1.6; letter-spacing: 0.01em; }
[data-testid="stMarkdownContainer"] h2 { font-size: 17px; font-weight: 600; color: #111111; line-height: 1.6; letter-spacing: 0.01em; }
[data-testid="stMarkdownContainer"] h3 { font-size: 15px; font-weight: 600; color: #111111; line-height: 1.65; letter-spacing: 0.01em; margin: 26px 0 10px 0; }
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

/* ---------- 五步导学步骤指示条 ---------- */
.stagebar {
    display: flex;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
    gap: 6px;
    margin: 2px 0 6px 0;
}
.stage-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11.5px;
    font-weight: 500;
    color: #b0b0b0;
    background: #fafafa;
    border: 1px solid #f0f0f0;
    border-radius: 999px;
    padding: 5px 11px;
    letter-spacing: 0.01em;
}
.stage-item .dot {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: #d8d8d8;
    flex: 0 0 auto;
}
.stage-item.done {
    color: #4a4a4a;
    background: #f5f7fb;
    border-color: #e6ebf3;
}
.stage-item.done .dot { background: #9db4e0; }
.stage-item.active {
    color: #0055ff;
    background: #eef4ff;
    border-color: #d6e4ff;
    font-weight: 600;
}
.stage-item.active .dot {
    background: #0055ff;
    box-shadow: 0 0 0 3px rgba(0, 85, 255, 0.12);
}
.stage-arrow {
    font-size: 11px;
    color: #dcdcdc;
    line-height: 1;
}
.stage-caption {
    text-align: center;
    font-size: 11.5px;
    color: #a5a5a5;
    margin: 0 0 14px 0;
}

/* ---------- 图像实验台 ---------- */
.st-key-lab {
    max-width: 760px !important;
    margin: 0 auto !important;
    width: 100% !important;
}
.st-key-algoseg {
    width: fit-content !important;
    margin: 2px auto 12px auto !important;
    padding: 4px !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    gap: 2px !important;
    background: #f1f1f1 !important;
    border-radius: 8px !important;
}
.st-key-algoseg > div {
    display: flex !important;
    align-items: center !important;
    gap: 2px !important;
}
.st-key-algoseg .stButton > button,
.st-key-algoseg [data-testid^="stBaseButton"] {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    color: #666666 !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
    padding: 6px 14px !important;
    border-radius: 6px !important;
    min-height: 0 !important;
    line-height: 1.5 !important;
    transition: background .16s ease, color .16s ease !important;
}
.st-key-algoseg [data-testid^="stBaseButton"] p,
.st-key-algoseg [data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"] {
    color: #666666 !important;
    font-weight: 500 !important;
}
.st-key-algoseg [data-testid^="stBaseButton"]:hover {
    background: rgba(0, 0, 0, 0.04) !important;
}
.st-key-algoseg [data-testid^="stBaseButton"]:hover p { color: #111111 !important; }
.st-key-algoseg button[data-testid="stBaseButton-primary"] {
    background: #ffffff !important;
    color: #111111 !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06), 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}
.st-key-algoseg button[data-testid="stBaseButton-primary"] p,
.st-key-algoseg button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] {
    color: #111111 !important;
    font-weight: 600 !important;
}
.lab-cap {
    font-size: 11.5px;
    font-weight: 500;
    color: #8a8a8a;
    letter-spacing: 0.02em;
    margin: 4px 0 8px 2px;
}
.stImage img {
    border-radius: 10px;
    border: 1px solid #ececec;
}
.lab-block-title {
    font-size: 13px;
    font-weight: 600;
    color: #1a1a1a;
    letter-spacing: -0.01em;
    margin: 26px 0 10px 0;
}
.lab-steps {
    display: flex;
    align-items: stretch;
    flex-wrap: wrap;
    gap: 8px;
}
.lab-steps > .stage-arrow { align-self: center; }
.lab-step {
    flex: 1 1 120px;
    background: #fafafa;
    border: 1px solid #efefef;
    border-radius: 10px;
    padding: 10px 12px 12px 12px;
}
.lab-step-no {
    font-size: 10.5px;
    font-weight: 600;
    color: #bcbcbc;
    letter-spacing: 0.06em;
}
.lab-step-name {
    font-size: 12.5px;
    font-weight: 600;
    color: #1a1a1a;
    margin-top: 4px;
}
.lab-step-desc {
    font-size: 11.5px;
    color: #7a7a7a;
    line-height: 1.62;
    margin-top: 4px;
}
.lab-step-eff {
    font-size: 11px;
    color: #8f8f8f;
    line-height: 1.62;
    margin-top: 7px;
    padding-top: 7px;
    border-top: 1px dashed #ececec;
}
.lab-auto-log {
    font-size: 12px;
    color: #8a8a8a;
    line-height: 1.7;
    margin: 6px 0 2px 2px;
}
.stage-mini {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 12px 0 4px 0;
}
.stage-mini-item {
    flex: 1 1 100px;
    background: #fafafa;
    border: 1px solid #efefef;
    border-radius: 10px;
    padding: 10px 12px 11px 12px;
}
.stage-mini-name {
    font-size: 11.5px;
    color: #8a8a8a;
    letter-spacing: 0.01em;
}
.stage-mini-value {
    font-size: 18px;
    font-weight: 600;
    color: #1a1a1a;
    margin-top: 4px;
    letter-spacing: -0.02em;
}
.lab-principle {
    background: #fafafa;
    border: 1px solid #efefef;
    border-radius: 12px;
    padding: 16px 18px;
    font-size: 13px;
    color: #3d3d3d !important;
    line-height: 1.85;
}
[data-testid="stFileUploader"] { width: 100% !important; }

/* 上传区说明文案（由 Python 渲染，真实 DOM，不依赖伪元素） */
.lab-upload-hint {
    font-size: 13px;
    font-weight: 500;
    color: #1a1a1a;
    line-height: 1.7;
    letter-spacing: 0.01em;
    margin: 2px 0 10px 2px;
}
.lab-upload-hint span {
    font-weight: 400;
    color: #9a9a9a;
}
.lab-file {
    font-size: 12.5px;
    color: #4a4a4a;
    line-height: 1.7;
    letter-spacing: 0.01em;
    margin: 8px 0 0 2px;
}

/* 还原成一个干净的虚线拖拽框：先重置容器 */
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0 !important;
    min-height: 104px !important;
    padding: 20px !important;
    background: #ffffff !important;
    border: 1px dashed #d6d6d6 !important;
    border-radius: 12px !important;
    cursor: pointer !important;
    transition: border-color .18s ease, background .18s ease;
}
[data-testid="stFileUploader"] section:hover,
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #0055ff !important;
    background: #fbfcff !important;
}
/* 原生按钮（图标字体缺失会露出 upload 字样）、说明文字、文件条、拖拽遮罩全部移除 */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] button,
[data-testid="stFileUploader"] section div,
[data-testid="stFileUploader"] section span,
[data-testid="stFileUploader"] section svg,
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzoneInstructions"] {
    display: none !important;
}
/* 用纯 CSS 画一个“＋”图标，不依赖任何图标字体 */
[data-testid="stFileUploader"] section::before {
    content: "";
    display: block !important;
    width: 30px;
    height: 30px;
    margin-bottom: 4px;
    border-radius: 50%;
    background-color: #f4f4f5;
    background-image: linear-gradient(#c4c4c4, #c4c4c4), linear-gradient(#c4c4c4, #c4c4c4);
    background-size: 12px 2px, 2px 12px;
    background-position: center center, center center;
    background-repeat: no-repeat;
}
[data-testid="stSlider"] label p {
    font-size: 12.5px !important;
    color: #666666 !important;
    font-weight: 500 !important;
}
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: #a8a8a8 !important;
    font-size: 10.5px !important;
}

/* ---------- 教师端多维度统计 ---------- */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 12px;
    margin: 4px 0 18px 0;
}
.stat-card {
    background: #ffffff;
    border: 1px solid #f0f0f0;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.02);
    padding: 16px 18px 17px 18px;
}
.stat-label {
    font-size: 11.5px;
    color: #8a8a8a;
    letter-spacing: 0.02em;
}
.stat-value {
    font-size: 23px;
    font-weight: 700;
    color: #111111 !important;
    letter-spacing: -0.02em;
    line-height: 1.25;
    margin-top: 5px;
}
.stat-note {
    font-size: 11px;
    color: #a5a5a5;
    margin-top: 3px;
}
.advice-card {
    background: #ffffff;
    border: 1px solid #f0f0f0;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.02);
    padding: 20px 22px 18px 22px;
    margin-bottom: 14px;
}
.advice-name {
    font-size: 14px;
    font-weight: 600;
    color: #111111 !important;
    letter-spacing: -0.01em;
}
.advice-meta {
    font-size: 12px;
    color: #7a7a7a !important;
    margin: 4px 0 10px 0;
}
.advice-list {
    margin: 10px 0 0 0;
    padding-left: 18px;
}
.advice-list li {
    font-size: 12.5px;
    color: #3d3d3d !important;
    line-height: 1.85;
    margin-bottom: 3px;
}
.tag {
    display: inline-block;
    font-size: 11.5px;
    color: #8a4b00 !important;
    background: #fdf7ec;
    border: 1px solid #f0e4cd;
    border-radius: 999px;
    padding: 2px 10px;
    margin: 0 6px 0 0;
}
.tag-ok {
    color: #1f5130 !important;
    background: #f5faf6;
    border-color: #e0efe4;
}

/* ---------- 掌握度条形图（plotly 缺失时的本地兜底） ---------- */
.score-list {
    max-width: 720px;
    margin: 4px 0 20px 0;
}
.score-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 11px;
}
.score-name {
    flex: 0 0 88px;
    font-size: 12.5px;
    color: #4a4a4a;
    text-align: right;
}
.score-bar {
    flex: 1;
    height: 8px;
    background: #f2f2f2;
    border-radius: 999px;
    overflow: hidden;
}
.score-bar span {
    display: block;
    height: 100%;
    background: #0055ff;
    border-radius: 999px;
}
.score-val {
    flex: 0 0 34px;
    font-size: 12px;
    font-weight: 600;
    color: #666666;
}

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
/* ---------- 按钮可见边界（最终覆盖，防止被其它规则撤销） ---------- */
.stButton > button,
.stFormSubmitButton > button,
button[data-testid^="stBaseButton"] {
    border: 1px solid #dcdcdc !important;
    background-color: #ffffff !important;
    border-radius: 8px !important;
    color: #1a1a1a !important;
    box-shadow: none !important;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover,
button[data-testid^="stBaseButton"]:hover {
    background-color: #f7f7f7 !important;
    border-color: #cfcfcf !important;
}
/* 侧边栏“新建对话”与当前会话：浅灰底 + 淡灰边框，优先于全局主按钮样式 */
.st-key-sb_new [data-testid^="stBaseButton"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    border: 1px solid #e0e0e0 !important;
    background-color: #ededed !important;
    color: #111111 !important;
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


# ================= 3.5 日志、导学策略与算法资料 =================
LOG_FILE = "student_records.csv"
LOG_COLUMNS = ["时间", "学号", "姓名", "交互类型", "提问/主题", "回答摘要", "评测结果"]


def ensure_log_schema() -> None:
    """统一日志字段，兼容旧版 学生ID 列，避免追加写时错列。"""
    if not os.path.exists(LOG_FILE):
        pd.DataFrame(columns=LOG_COLUMNS).to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
        return
    try:
        df = pd.read_csv(LOG_FILE, on_bad_lines="skip")
    except Exception:
        return
    if "学生ID" in df.columns and "学号" not in df.columns:
        df = df.rename(columns={"学生ID": "学号"})
    if "姓名" not in df.columns:
        df["姓名"] = ""
    changed = list(df.columns) != LOG_COLUMNS
    df = df.reindex(columns=LOG_COLUMNS)
    if changed:
        try:
            df.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
        except Exception:
            pass


def log_record(kind: str, topic: str, summary: str, result: str) -> None:
    """统一写入学习日志，字段固定，便于教师端统计。"""
    sid = st.session_state.get("student_id", "")
    if not sid:
        return
    row = {
        "时间": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "学号": sid,
        "姓名": st.session_state.get("student_name", ""),
        "交互类型": kind,
        "提问/主题": str(topic or "")[:120],
        "回答摘要": str(summary or "")[:80],
        "评测结果": result,
    }
    try:
        pd.DataFrame([row], columns=LOG_COLUMNS).to_csv(
            LOG_FILE, mode="a", header=False, index=False, encoding="utf-8-sig"
        )
    except Exception:
        pass


def api_chat(prompt: str, temperature: float = 0.4, timeout: int = 45):
    """统一的大模型调用，失败或无 Key 时返回 None，由调用方使用本地兜底。"""
    if not API_KEY:
        return None
    data = {
        "model": "glm-4-flash",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    try:
        res = requests.post(
            API_URL,
            headers=headers,
            data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
            timeout=timeout,
        )
        res.raise_for_status()
        return str(res.json()["choices"][0]["message"]["content"]).strip()
    except Exception:
        return None


# 知识点关键词规则：先匹配到的优先
TOPIC_RULES = [
    ("边缘提取", ["canny", "边缘", "梯度", "sobel", "非极大", "双阈值", "轮廓"]),
    ("滤波去噪", ["高斯", "滤波", "噪声", "模糊", "平滑", "卷积核"]),
    ("阈值分割", ["阈值", "二值", "分割", "otsu", "自适应"]),
    ("缺陷检测", ["缺陷", "瑕疵", "划痕", "检测", "连通域", "形态学"]),
    ("三维重构", ["三维", "重建", "标定", "点云", "相机", "极线"]),
    ("图像基础", ["像素", "灰度", "通道", "色彩", "直方图", "rgb", "hsv", "分辨率"]),
]

TOPIC_NOTES = {
    "图像基础": "像素表示、彩色通道与灰度转换等图像表示基础",
    "滤波去噪": "空域滤波：均值、高斯、中值滤波与核大小对结果的影响",
    "边缘提取": "梯度计算、Sobel 算子、非极大值抑制与 Canny 双阈值滞后",
    "阈值分割": "全局阈值、Otsu 自动阈值与二值化后处理",
    "缺陷检测": "阈值分割、形态学处理、连通域分析与特征判别",
    "三维重构": "相机标定、针孔模型、极线约束与点云重建",
}

TOPIC_TERMS = {name: keys for name, keys in TOPIC_RULES}

# 每个知识点必须命中的核心要点（判定通过与补救清单共用）
TOPIC_CORE = {
    "边缘提取": ["噪声", "梯度", "假边缘", "伪边缘", "双阈值", "非极大", "平滑", "sobel", "高频"],
    "滤波去噪": ["噪声", "平滑", "邻域", "平均", "权重", "模糊", "核"],
    "阈值分割": ["阈值", "亮度", "前景", "背景", "二值", "目标"],
    "图像基础": ["亮度", "通道", "灰度", "像素", "颜色"],
    "缺陷检测": ["分割", "形态学", "连通域", "面积", "缺陷", "噪声"],
    "三维重构": ["标定", "视差", "极线", "匹配", "深度", "点云"],
}

# 判定通过前必须覆盖的关键要点（用于给大模型与本地判定同一把尺子）
TOPIC_KEYPOINTS = {
    "边缘提取": [
        "噪声是高频跳变",
        "Sobel 求梯度会把噪声放大",
        "非极大值抑制后仍残留假边缘",
        "双阈值滞后会误纳入弱噪声边缘",
    ],
    "滤波去噪": ["噪声是高频跳变", "邻域加权平均能抵消随机跳变", "核越大越平滑但边缘越糊"],
    "阈值分割": ["目标与背景亮度有差异", "阈值把像素分成两类", "阈值过低混入背景、过高丢失暗目标"],
    "图像基础": ["三通道加权得到亮度", "颜色不同亮度可能相同", "灰度图只保留亮度信息"],
    "缺陷检测": ["先分割出候选区域", "形态学去掉噪点", "连通域统计面积形状后判别"],
    "三维重构": ["标定得到相机参数", "极线约束完成匹配", "视差三角测量得到深度"],
}

# 反馈补救：先给出简明正确答案与完整因果链，再让学生复述或回实验台验证
TOPIC_REMEDY = {
    "边缘提取": [
        "不做高斯滤波，图像里的高频噪声就原样保留下来；",
        "Sobel 求梯度本质是做差分，噪声造成的灰度跳变会被导数放大；",
        "非极大值抑制只保留局部最大值，被放大的噪声点照样能活下来，形成假边缘；",
        "双阈值滞后会把与强边缘相连的弱噪声边缘一并纳入，边缘图出现大量毛刺与伪轮廓；",
        "所以 Canny 必须先去噪再求梯度，顺序不能颠倒。",
    ],
    "滤波去噪": [
        "噪声是随机的高频跳变，表现为像素值忽大忽小；",
        "高斯滤波对邻域做加权平均，随机跳变在平均中相互抵消，幅度被压小；",
        "核越大参与平均的像素越多，去噪越彻底，但真实边缘也被一起抹平；",
        "所以核大小是在去噪和保边之间取平衡，不是越大越好。",
    ],
    "阈值分割": [
        "阈值分割的前提是目标与背景在亮度上有明显差异；",
        "选定阈值 T 后，每个像素只需与 T 比较一次就能分成前景和背景；",
        "T 偏低会把偏暗的背景算成目标，T 偏高会把偏暗的目标漏掉；",
        "所以阈值要卡在两类像素亮度分布的中间，必要时用 Otsu 自动选取。",
    ],
    "图像基础": [
        "彩色图有 B、G、R 三个通道，每个像素是三个数值；",
        "灰度化按 0.299R + 0.587G + 0.114B 加权求和，只保留亮度；",
        "不同颜色可能加权后亮度相同，此时灰度图无法区分它们；",
        "所以需要靠颜色区分目标时，不能先转灰度。",
    ],
    "缺陷检测": [
        "先用阈值分割把疑似缺陷的亮（或暗）区域提出来；",
        "再用形态学开运算去掉细小噪点，保留真正的缺陷形状；",
        "最后用连通域统计面积、长宽比等特征，与阈值比较完成判别；",
        "所以缺陷检测是分割、去噪、特征判别三步串联，缺一不可。",
    ],
    "三维重构": [
        "先做相机标定，得到内参和两相机之间的外参；",
        "再用极线约束把左右视图中的同名点匹配起来；",
        "同名点的位置差就是视差，视差越大物体越近；",
        "最后由视差和基线做三角测量，得到每个点的深度并拼成点云。",
    ],
}

TOPIC_REMEDY_TASK = {
    "边缘提取": "用一句话复述上面的因果链（不超过 40 字），或回实验台把 Canny 的高斯核从 1 调到 9，对比假边缘的变化。",
    "滤波去噪": "用一句话说明“核越大为什么既去噪又糊边”，或回实验台把高斯核从 3 调到 15 观察字符笔画。",
    "阈值分割": "用一句话说明“阈值调低为什么会把背景算成目标”，或回实验台把阈值从 90 调到 190 对比结果。",
    "图像基础": "用一句话说明“颜色不同为什么灰度可能相同”，或回实验台对同一张图分别看彩色与灰度结果。",
    "缺陷检测": "用一句话说出缺陷检测的三步顺序，或回实验台对分割结果做一次形态学处理。",
    "三维重构": "用一句话说明视差与深度的关系，或对照标定板图片复盘一次极线约束。",
}

CHALLENGE_QUESTIONS = {
    "边缘提取": "如果只把高阈值调低、其他参数不动，边缘会变多还是变少？为什么？",
    "滤波去噪": "如果既要保留 2 像素宽的字符笔画又要去噪，高斯核最大能取多大？",
    "阈值分割": "如果目标比背景更暗，二值化条件要怎么改？",
    "图像基础": "如果红、绿两个区域在灰度图里亮度几乎一样，说明它们的哪个量相等？",
    "缺陷检测": "如果划痕只有 1 像素宽，开运算的结构元素最大能取多大？",
    "三维重构": "如果点云整体分层很厚，你最先怀疑标定、匹配还是重建？",
}

# 明显无效回答，直接判未通过
NONSENSE_ANSWERS = {
    "不知道", "不清楚", "不懂", "不会", "没学过", "忘了", "忘记了", "随便", "嗯", "哦", "啊",
    "无", "没有", "不知道啊", "不清楚啊", "答不上来", "说不上来", "不知道呢", "不清楚呢", "??",
}

# 因果说明标记：缺少这些词说明只是罗列名词，没有讲清机制
MECHANISM_MARKERS = ["因为", "由于", "所以", "因此", "导致", "进而", "从而", "使得", "否则", "会被", "放大", "避免", "为了", "如果不", "若"]

CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")


def locate_topic(text: str, default: str = "图像基础") -> str:
    """用课程关键词把学生问题定位到知识点。"""
    low = str(text or "").lower()
    for name, keys in TOPIC_RULES:
        if any(k.lower() in low for k in keys):
            return name
    return default


def diagnose_question(question: str):
    """本地认知诊断：根据提问方式判断卡点类型。"""
    q = str(question or "").strip()
    if any(k in q for k in ("为什么", "原因", "原理", "本质")):
        label = "原理型疑问"
        text = "你在追问机制，说明已经知道“怎么做”，卡点在于“为什么这样做”。本轮从原理层面切入。"
    elif any(k in q for k in ("区别", "对比", "哪个好", "怎么选", "适用")):
        label = "辨析型疑问"
        text = "你在比较相近算法的差异，这属于容易混淆的环节。本轮重点建立适用场景的边界。"
    elif any(k in q for k in ("怎么", "如何", "步骤", "实现", "代码", "参数")):
        label = "操作型疑问"
        text = "你关注具体实现，目标清晰。本轮先拆清流程，再让你自己补全关键参数。"
    else:
        label = "概念型疑问"
        text = "你的问题偏向概念理解，本轮先确认定义，再过渡到应用场景。"
    if len(q) <= 6:
        text += " 问题描述较短，建议补充你已尝试过的思路，诊断会更准确。"
    return label, text


def judge_local(topic: str, answer: str, question: str = ""):
    """严格理解验证：乱码、过短、答非所问、缺少核心要点或因果说明，一律判未通过。"""
    raw = str(answer or "").strip()
    compact = re.sub(r"[\s，。,.!！?？、；;：:~～\-—_（）()\"'“”]+", "", raw)
    low = raw.lower()
    cjk_len = len(CJK_PATTERN.findall(raw))
    core = [c.lower() for c in TOPIC_CORE.get(topic, [])]
    core_hits = [c for c in core if c in low]
    key_hits = [k for k in TOPIC_TERMS.get(topic, []) if k.lower() in low]
    has_mechanism = any(m in low for m in MECHANISM_MARKERS)
    keypoints = "；".join(TOPIC_KEYPOINTS.get(topic, []))

    # 1. 空答、无效答
    if not compact or compact in NONSENSE_ANSWERS or len(compact) <= 2:
        return (
            False,
            "回答过短或没有实际内容（例如“不知道”“不清楚”这类），本轮不能判为通过。"
            "请先用一句完整的话说明机制，再提交一次。",
        )

    # 2. 乱码、无意义输入
    if cjk_len < 8 and not key_hits:
        return (
            False,
            "这段回答里没有可识别的课程概念，疑似乱码或无效输入，本轮不能判为通过。"
            "请用完整的中文句子说明原因。",
        )

    # 3. 过短但沾边
    if cjk_len < 8:
        return (
            False,
            "回答过短，还没有说清机制，需要补充“为什么这样做”或“不这样做会怎样”。",
        )

    # 4. 答非所问
    if question:
        q_terms = [t for t in _query_terms(question) if len(t) >= 2][:10]
        if q_terms and not any(t in low for t in q_terms) and not core_hits:
            return (
                False,
                "这段回答与刚才的引导问题不在同一个点上，属于答非所问，本轮不能判为通过。"
                "请回到问题本身作答。",
            )

    # 5. 未命中核心要点
    if not core_hits:
        return (
            False,
            f"回答没有命中「{topic}」的核心要点，本轮不能判为通过。本题至少要覆盖：{keypoints}。",
        )

    # 6. 只提到一个词、且没有因果说明
    if len(core_hits) == 1 and not has_mechanism:
        return (
            False,
            f"你只提到了「{core_hits[0]}」，但没有说明它与其他步骤的关系，仍需补充。"
            f"本题的关键是：{keypoints}。",
        )

    # 7. 罗列名词但没有因果链
    if not has_mechanism and len(core_hits) < 3:
        return (
            False,
            "回答列出了名词，但缺少因果说明（为什么这样做、不做会导致什么），仍需补充。",
        )

    detail = "、".join(dict.fromkeys(core_hits + key_hits))[:60]
    return True, f"回答命中了「{topic}」的核心要点（{detail}），并且给出了因果说明，本轮判定通过。"


TOPIC_SCAFFOLDS = {
    "图像基础": (
        "可以把彩色图像想成三层透明胶片叠在一起，灰度值就是三层的加权和。",
        "在实验台选「灰度化」，一张红底绿字的图转成灰度后，红和绿的亮度可能非常接近，这就是“颜色不同、亮度相同”。",
        "通道权重固定为 0.299R + 0.587G + 0.114B，绿色占比最大，所以绿色区域通常更亮。",
        "问：如果红、绿两个区域在灰度图里亮度几乎一样，说明它们的哪个量相等？",
    ),
    "滤波去噪": (
        "高斯滤波像用一块中间厚、四周薄的毛玻璃压住图像，正下方像素的话语权最大。",
        "在实验台把高斯核从 1 调到 15，同一张图里的细小噪点会先消失，随后字符边缘也开始发虚。",
        "核越大，参与平均的邻域越大：噪点抹得更彻底，但边缘也被一起抹平，细节会丢。",
        "问：如果一张图既要保留 2 像素宽的字符笔画又要去噪，你会把核往小调还是往大调？为什么？",
    ),
    "边缘提取": (
        "边缘就是灰度“断崖”的位置，像墙角的折线，梯度指向亮度上升最快的方向。",
        "在实验台把 Canny 的高阈值从 220 调到 100，边缘会明显变多，其中大量是噪声造成的假边缘。",
        "高斯核控制先去噪的力度，低阈值控制弱边缘的纳入，高阈值控制强边缘的门槛，三者互相牵制。",
        "问：如果在 Canny 之前干脆不做高斯滤波，假边缘会在哪一步被放大出来？",
    ),
    "阈值分割": (
        "阈值分割像用一把水平尺划线：亮度高于线的是目标，低于线的是背景。",
        "在实验台把阈值从 90 调到 190，同一个工件会从“整块变白”逐渐收缩到只剩高光。",
        "阈值调低：更多暗像素被判成目标，容易把背景算进来；阈值调高：只留下最亮的部分，暗目标会丢失。",
        "问：如果目标比背景更暗，你会把判断条件改成什么？",
    ),
    "缺陷检测": (
        "缺陷检测像在平整表面上找“不该出现的小斑块”，先分割，再用连通域统计面积与形状。",
        "在实验台用阈值分割把划痕提出来后，再做形态学开运算，细小噪点会先被清掉，划痕仍保留。",
        "结构元素越大，能清掉的噪点越多，但细小缺陷也可能一并被抹掉。",
        "问：如果划痕只有 1 像素宽，开运算的结构元素最大能取多大？",
    ),
    "三维重构": (
        "三维重构像用两只眼睛看物体：左右视图里同一物点的位置差（视差）越大，物体越近。",
        "课堂上用标定板拍左右两幅图，标定误差会直接体现在点云的厚度上。",
        "基线越长视差越敏感，标定误差也会被放大；重投影误差通常要压到 0.5 像素以内。",
        "问：如果点云整体分层很厚，你最先怀疑是标定、匹配还是重建这三步中的哪一步？",
    ),
}


def topic_keys(topic: str) -> list:
    for name, keys in TOPIC_RULES:
        if name == topic:
            return keys
    return []


# ---------- 本地检索：标题/文件名加权，避免把技术问题引到绪论 ----------
# 各知识点更可能出现在哪些章节标题里
TOPIC_SECTION_HINTS = {
    "图像基础": ["图像", "绪论", "表示", "数字化", "色彩", "像素"],
    "滤波去噪": ["增强", "滤波", "频域", "噪声", "平滑"],
    "边缘提取": ["边缘", "分割", "梯度", "增强", "滤波"],
    "阈值分割": ["分割", "阈值", "二值"],
    "缺陷检测": ["缺陷", "检测", "形态学", "分割"],
    "三维重构": ["三维", "重建", "标定", "立体", "双目"],
}

# 技术问题不应优先引用绪论/前言/目录
INTRO_PATTERN = re.compile(r"绪论|第\s*[1一]\s*章|前言|序言|目录|课程简介|概述")

STOP_TERMS = {
    "什么", "为什", "什么要", "怎么", "如何", "可以", "这个", "那个", "一下", "我们",
    "的时", "时候", "是否", "请问", "哪些", "一个", "为什", "么要", "是不", "不是",
}


def _query_terms(text: str) -> list:
    """把问题切成检索词：英文数字整词 + 中文 2 字滑窗。"""
    low = str(text or "").lower()
    terms = set(re.findall(r"[a-z][a-z0-9]{1,}", low))
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", low):
        for i in range(len(seg) - 1):
            bigram = seg[i:i + 2]
            if bigram not in STOP_TERMS:
                terms.add(bigram)
    return list(terms)


def _chunk_meta(i: int) -> dict:
    metas = st.session_state.get("chunk_meta", [])
    if i < len(metas) and isinstance(metas[i], dict):
        return metas[i]
    sources = st.session_state.get("chunk_sources", [])
    return {"source": sources[i] if i < len(sources) else "", "section": ""}


def _score_chunk(i: int, topic: str, query: str) -> int:
    """标题与文件名命中权重最高，正文关键词次之，绪论类章节对技术问题降权。"""
    chunk = str(st.session_state.chunks[i]).lower()
    meta = _chunk_meta(i)
    section = str(meta.get("section", "")).lower()
    source = str(meta.get("source", "")).lower()
    title = f"{section} {source}"

    keys = [k.lower() for k in topic_keys(topic)]
    body_hits = sum(1 for k in keys if k in chunk)
    title_hits = sum(1 for k in keys if k in title)
    hint_hits = sum(1 for h in TOPIC_SECTION_HINTS.get(topic, []) if h.lower() in title)

    q_terms = _query_terms(query)[:30]
    q_body = sum(1 for t in q_terms if t in chunk)
    q_title = sum(1 for t in q_terms if t in title)

    score = body_hits * 3 + title_hits * 8 + hint_hits * 4 + q_body * 2 + q_title * 6
    if INTRO_PATTERN.search(title) and topic != "图像基础":
        score -= 15
    return score


def retrieve_chunks(topic: str, query: str = "", k: int = 2) -> list:
    """返回最相关的资料块下标；没有命中就返回空，宁可不引用也不乱引用。"""
    chunks = st.session_state.get("chunks", [])
    if not chunks:
        return []
    scored = [(_score_chunk(i, topic, query or topic), i) for i in range(len(chunks))]
    scored = [item for item in scored if item[0] > 0]
    scored.sort(key=lambda item: -item[0])
    return [i for _, i in scored[:k]]


def find_chunk_ref(topic: str, query: str = "") -> str:
    """引用最匹配的资料块，并带上文件名与章节标题。"""
    hits = retrieve_chunks(topic, query or topic, k=1)
    if not hits:
        return ""
    i = hits[0]
    meta = _chunk_meta(i)
    source = str(meta.get("source", "")).strip()
    section = str(meta.get("section", "")).strip()
    if section.lower() == os.path.splitext(source)[0].lower():
        section = ""
    detail = " · ".join([x for x in (source, section) if x])
    return f"资料块 {i + 1}（{detail}）" if detail else f"资料块 {i + 1}"


def scaffold_guide(topic: str, question: str) -> str:
    """本地脚手架：类比 → 实验现象 → 参数影响 → 一个具体小问题，绝不复述学生原话。"""
    analogy, phenomenon, param, ask = TOPIC_SCAFFOLDS.get(topic, TOPIC_SCAFFOLDS["图像基础"])
    ref = find_chunk_ref(topic, question)
    tail = f"（见{ref}）" if ref else ""
    return f"{analogy}\n\n{phenomenon}\n\n{param}{tail}\n\n{ask}"


def remedy_block(topic: str, question: str = "") -> str:
    """反馈补救：先给出正确答案与完整因果链，再布置复述或实验验证任务。"""
    chain = TOPIC_REMEDY.get(topic, TOPIC_REMEDY["图像基础"])
    steps = "\n".join(f"{i}. {line}" for i, line in enumerate(chain, 1))
    ref = find_chunk_ref(topic, question or topic)
    tail = f"\n\n参考：{ref}" if ref else ""
    task = TOPIC_REMEDY_TASK.get(topic, "请用一句话复述上面的因果链（不超过 40 字）。")
    return f"{steps}{tail}\n\n**请完成**：{task}"


def extract_question(text: str) -> str:
    """从引导语中抽出真正的问题句，作为下一次验证的锚点。"""
    parts = [p.strip() for p in re.split(r"(?<=[？?])", str(text)) if p.strip()]
    for part in reversed(parts):
        if part.endswith(("？", "?")):
            return part
    return str(text).strip()


def agent_ctx(sid: str) -> dict:
    """每个会话独立的五步导学状态，切换会话不会串台。"""
    store = st.session_state.setdefault("session_agent", {})
    if sid not in store:
        store[sid] = {"stage": 0, "topic": "", "question": "", "tries": 0}
    return store[sid]


RADAR_DIMS = ["图像基础", "边缘提取", "缺陷检测", "三维重构"]


def radar_scores(frame: pd.DataFrame) -> dict:
    """本地估算掌握度，保证教师端每次渲染都稳定出图，不依赖接口。"""
    scores = {}
    for dim in RADAR_DIMS:
        mask = frame["提问/主题"].fillna("").astype(str).apply(
            lambda t: locate_topic(t, default="") == dim
        )
        sub = frame[mask]
        fails = int(sub["评测结果"].isin(["错误", "未通过"]).sum())
        wins = int(sub["评测结果"].isin(["正确", "通过"]).sum())
        scores[dim] = max(20, min(95, 62 - fails * 8 + wins * 6 + min(len(sub), 3) * 2))
    return scores


def render_radar(scores: dict, title: str) -> None:
    """雷达图渲染：有 plotly 用雷达图，没有则退化为同数据的条形图。"""
    if PX_OK:
        fig = px.line_polar(
            r=list(scores.values()),
            theta=list(scores.keys()),
            line_close=True,
            range_r=[0, 100],
            title=title,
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
            title=dict(text=title, font=dict(size=14, color="#111111")),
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
        st.plotly_chart(fig)
    else:
        bars = "".join(
            f'<div class="score-row"><span class="score-name">{html.escape(str(k))}</span>'
            f'<span class="score-bar"><span style="width:{int(v)}%"></span></span>'
            f'<span class="score-val">{int(v)}</span></div>'
            for k, v in scores.items()
        )
        st.markdown(
            f'<div class="lab-block-title">{html.escape(title)}</div>'
            f'<div class="score-list">{bars}</div>',
            unsafe_allow_html=True,
        )


def build_student_advice(group: pd.DataFrame) -> list:
    """基于真实日志生成可执行建议：实验算法、五步卡点、错题主题与资料块引用。"""
    tips = []
    asks = int((group["交互类型"] == "提问答疑").sum())
    exps = int((group["交互类型"] == "图像实验").sum())
    verifies = group[group["交互类型"] == "理解验证"]
    fails = int(verifies["评测结果"].eq("未通过").sum())
    passes = int(verifies["评测结果"].eq("通过").sum())
    algos = group[group["交互类型"] == "图像实验"]["提问/主题"].astype(str).value_counts()
    bad = group[group["评测结果"].isin(["错误", "未通过"])]
    weak = weak_points(group)

    if exps == 0:
        tips.append(
            "还没有实验记录：先在「我的实验台」上传一张课堂采图，依次运行灰度化、高斯滤波、Canny、阈值分割各一次，"
            "让教师端看到你的参数轨迹。"
        )
    else:
        algo_text = "、".join(f"{a} {n} 次" for a, n in algos.items())
        if "Canny 边缘检测" in algos.index:
            tips.append(
                f"已完成 {exps} 次实验（{algo_text}）：下一步固定同一张图，把 Canny 的高斯核从 1 调到 9、"
                "低阈值再降 30，对比弱边缘与噪点的取舍，并把结论写进笔记。"
            )
        else:
            tips.append(
                f"已完成 {exps} 次实验（{algo_text}）：补一次 Canny，对比高斯核 1 与 5 时边缘的粗细变化。"
            )

    if asks == 0:
        tips.append("还没有主动提问：遇到看不懂的步骤时，先用自己的话说出卡点再向学伴提问，五步导学才会启动。")
    elif verifies.empty:
        tips.append(
            f"提问 {asks} 次但还没有完成理解验证：答完学伴的引导问题才能进入第 4 步，"
            "下次请用一两句话把你的推断写出来。"
        )
    elif fails > 0:
        weak_text = weak[0] if weak else "相关概念"
        tips.append(
            f"理解验证通过 {passes} 次、未通过 {fails} 次：卡点在「理解验证」，"
            f"建议先复述算法流程图再作答，重点补{weak_text}。"
        )
    else:
        tips.append(
            f"理解验证 {passes} 次全部通过：可以挑战更难的问题链，例如“为什么非极大值抑制必须放在双阈值之前”。"
        )

    if weak:
        ref = find_chunk_ref(weak[0])
        tip = f"错题集中在「{'、'.join(weak)}」"
        if len(bad):
            tip += f"，最近一次错题：{str(bad['提问/主题'].iloc[-1])[:40]}"
        if ref:
            tip += f"。请复习{ref}，再回实验台复现一次对应算法。"
        else:
            tip += "。建议对照实验台的算法流程图逐步复盘。"
        tips.append(tip)
    return tips


STAGES = ["知识定位", "认知诊断", "递进提问", "理解验证", "反馈补救"]


def render_stagebar(stage: int) -> None:
    """极简五步指示条：stage=6 表示本轮完成。"""
    if stage <= 0:
        return
    items = []
    for i, name in enumerate(STAGES, start=1):
        if stage >= 6 or i < stage:
            cls = "stage-item done"
        elif i == stage:
            cls = "stage-item active"
        else:
            cls = "stage-item"
        items.append(f'<span class="{cls}"><span class="dot"></span>{name}</span>')
        if i < len(STAGES):
            items.append('<span class="stage-arrow">›</span>')
    caption = "本轮导学已完成" if stage >= 6 else f"第 {stage} 步 / 共 5 步"
    st.markdown(
        f'<div class="stagebar">{"".join(items)}</div>'
        f'<div class="stage-caption">{caption}</div>',
        unsafe_allow_html=True,
    )


ALGO_ORDER = ["灰度化", "高斯滤波", "Canny 边缘检测", "阈值分割"]

ALGO_INFO = {
    "灰度化": {
        "steps": [
            (
                "01",
                "读取彩色图像",
                "得到 B、G、R 三个通道",
                "参数：无。图像本身的曝光与对焦决定上限：过曝会丢掉高光细节，失焦会让后续边缘变宽。",
            ),
            (
                "02",
                "通道加权求和",
                "Y = 0.299R + 0.587G + 0.114B",
                "参数：三个通道权重。绿色权重最大，绿色物体在灰度图里更亮；若把蓝色权重调大，蓝色区域会明显变亮。",
            ),
            (
                "03",
                "输出单通道图",
                "每个像素只保留亮度",
                "输出为 0-255 的单值图，后续所有算子都在这张图上计算，计算量降为三通道的三分之一。",
            ),
        ],
        "principle": "灰度化把三通道颜色压缩成一维亮度。人眼对亮度最敏感，边缘与阈值任务并不需要颜色信息，先转灰度可以减少计算量，也避免颜色差异干扰判断。",
    },
    "高斯滤波": {
        "steps": [
            (
                "01",
                "确定核大小",
                "如 5×5，核必须为奇数",
                "参数：核 k。调大（3→9）：邻域更宽，噪点消失得更彻底；调小（9→3）：细节保留更多，但噪点会残留。",
            ),
            (
                "02",
                "生成高斯权重",
                "中心权重最大，向外按距离衰减",
                "参数：sigma。调大：权重分布变平，接近均值滤波，画面更糊；调小：几乎只取中心像素，等于几乎不平滑。",
            ),
            (
                "03",
                "邻域加权平均",
                "抑制噪声，同时保留主要结构",
                "对每个像素做一次加权求和，得到平滑后的图像；核越大，参与计算的邻域越大，速度也越慢。",
            ),
        ],
        "principle": "高斯滤波用一个“中间重、四周轻”的权重窗口对邻域像素加权平均。噪声是随机的高频跳变，被邻域平滑后幅度变小；核越大平滑越强，但边缘也会变糊，所以要在去噪和保边之间取平衡。",
    },
    "Canny 边缘检测": {
        "steps": [
            (
                "01",
                "原图输入",
                "读取彩色图像作为 cv2.Canny 的起点",
                "参数：无。图像本身的清晰度决定边缘质量：失焦使边缘变宽，压缩噪声会直接变成假边缘。",
            ),
            (
                "02",
                "灰度化",
                "cvtColor 去掉颜色，只留亮度",
                "参数：通道权重固定。若目标与背景颜色不同但亮度接近，这一步会丢掉颜色差异，应改用颜色通道分离。",
            ),
            (
                "03",
                "高斯滤波",
                "先去噪，避免噪声被梯度放大",
                "参数：高斯核 k（1→15 的奇数）。调大：假边缘减少，但真实边缘变钝甚至断开；调小：边缘更细，噪点却更容易被当成边缘。",
            ),
            (
                "04",
                "Sobel 梯度",
                "分别求 Gx、Gy，合成幅值与方向",
                "参数：算子核固定 3×3。幅值越大越像边缘；画面整体偏暗对比度低时，可先做直方图均衡再求梯度。",
            ),
            (
                "05",
                "非极大值抑制",
                "沿梯度方向只保留局部最大值",
                "参数：无。它把 2-3 像素宽的粗边压成 1 像素；不做这一步，边缘会成片发白、定位不准。",
            ),
            (
                "06",
                "双阈值滞后",
                "高阈值定强边缘，低阈值补连接",
                "参数：低阈值 low 与高阈值 high。low 调小（100→50）：弱边缘和噪点都被接纳；low 调大（100→150）：边缘容易断裂。high 调大（200→240）：只留最强轮廓、细节丢失；high 调小：噪声混入。经验比例 low : high 约为 1 : 2 到 1 : 2.5。",
            ),
            (
                "07",
                "输出边缘图",
                "得到 0/255 的二值边缘图",
                "参数：无。可把边缘叠加回原图，检查漏检（断裂）与误检（噪点）。",
            ),
        ],
        "principle": "Canny 追求“又细又准”。先平滑去噪，再用梯度找到灰度变化最快的位置；非极大值抑制把粗边缘细化到一个像素宽；最后用高低双阈值区分确定边缘与候选边缘，避免噪声造成断裂或虚假轮廓。",
    },
    "阈值分割": {
        "steps": [
            (
                "01",
                "灰度化",
                "把彩色图转为亮度图",
                "参数：通道权重固定。若目标靠颜色区分而非亮度区分，灰度化后会分不开，应先做通道相减。",
            ),
            (
                "02",
                "设定阈值 T",
                "如 127，或由 Otsu 自动计算",
                "参数：T。调低（127→80）：更多暗像素被判成目标，背景容易混入；调高（127→180）：只留最亮区域，暗目标丢失。",
            ),
            (
                "03",
                "逐像素二值化",
                "大于 T 取 255，否则取 0",
                "参数：是否反相。目标比背景更暗时用 THRESH_BINARY_INV，否则前景背景会整体颠倒。",
            ),
        ],
        "principle": "阈值分割假设目标与背景在亮度上有明显差异。选定阈值后，每个像素只做一次比较，就能把图像分成前景和背景两类。阈值偏低会把背景误判为目标，偏高则会漏掉暗目标，所以阈值直接决定分割质量。",
    },
}


def render_algo_info(algo: str) -> None:
    """渲染算法流程图卡片：每步含说明与参数调大/调小的效果。"""
    info = ALGO_INFO[algo]
    steps_html = '<span class="stage-arrow">›</span>'.join(
        f'<div class="lab-step"><div class="lab-step-no">{no}</div>'
        f'<div class="lab-step-name">{name}</div>'
        f'<div class="lab-step-desc">{desc}</div>'
        f'<div class="lab-step-eff">{eff}</div></div>'
        for no, name, desc, eff in info["steps"]
    )
    st.markdown(
        f'<div class="lab-block-title">算法流程图</div>'
        f'<div class="lab-steps">{steps_html}</div>'
        f'<div class="lab-block-title">通俗原理</div>'
        f'<div class="lab-principle">{info["principle"]}</div>',
        unsafe_allow_html=True,
    )


def weak_points(frame: pd.DataFrame) -> list:
    """从失败的测验/验证记录中统计薄弱知识点。"""
    bad = frame[frame["评测结果"].isin(["错误", "未通过"])]
    counts = {}
    for text in bad["提问/主题"].fillna("").astype(str):
        kp = locate_topic(text, default="")
        if kp:
            counts[kp] = counts.get(kp, 0) + 1
    return [k for k, _ in sorted(counts.items(), key=lambda item: -item[1])][:2]


@st.dialog("使用说明", width="large")
def show_help_dialog() -> None:
    st.markdown("""
### 一、核心功能简介

本平台面向《机器视觉》课程，采用 **RAG 检索增强 + 多智能体协同** 的架构：

- **RAG 检索**：系统启动时会自动读取 `knowledge_base` 目录下的课程资料，切分为语义片段；提问时优先检索相关片段作为大模型的回答依据，避免凭空生成。
- **多智能体协同**：学伴 Agent 负责启发式提问，诊断 Agent 负责判定卡点类型，验证 Agent 负责判断你的理解是否到位，教师 Agent 负责备课、出题与学情分析。
- **启发式导学**：系统不会直接抛出标准答案，而是先定位你问的是哪个知识点、卡在哪一步，再顺着你的回答逐步追问，直到你自己讲清楚原理。

### 二、学生端操作指南

**1. 登录**
首屏填写学号与姓名，点击「开始对话」进入系统。学号会作为学习日志的唯一标识，教师端的统计与建议都基于它，请如实填写。

**2. 体验五步认知闭环**
每次提问后，学伴会按固定五步推进，页面顶部的步骤条会实时指示当前阶段：

- **知识定位**：系统用课程关键词把你的问题归入图像基础、滤波去噪、边缘提取、阈值分割、缺陷检测或三维重构。
- **认知诊断**：根据提问方式判断卡点类型（原理型、辨析型、操作型、概念型），并说明本轮从哪个层面切入。
- **递进提问**：只给你一个由浅入深的问题，引导你结合课堂实验现象自己推导，不会直接给结论。
- **理解验证**：你回答后，系统检查回答是否覆盖该知识点的核心术语，并结合大模型判定是否通过。
- **反馈补救**：通过则要求你复述主线并解释「为什么这一步不能省略」；未通过则指出缺失的关键点，回到流程图复盘后重新作答。

**3. 使用图像实验台**
切换到「我的实验台」，上传 jpg / png 图片后：

- 选择灰度化、高斯滤波、Canny 边缘检测或阈值分割；页面左为原图、右为处理结果。
- 高斯滤波可拖动核大小滑块（奇数，越大越模糊）；Canny 可调高斯核与低、高双阈值；阈值分割可调二值化阈值。
- Canny 会额外展示灰度化、高斯滤波、Sobel 梯度幅值与边缘图四张中间过程图，并与上方流程图一一对应。
- 下方会同步展示该算法的步骤流程卡片（每步含通俗解释与参数调大/调小的效果）与通俗原理；点击「让 AI 结合当前参数解释」可让大模型针对你当前的参数生成补充说明，未配置 API Key 时自动使用本地讲解。
- 实验会自动记录：每换一种算法或一组参数，就把算法、参数与图像尺寸写入学习日志，教师端即可看到你的操作次数与参数轨迹。

**4. 完成我的任务**
切换到「我的任务」，展开老师布置的题目，在输入框写下答案或解题思路，点击「提交给老师」即可获得即时批改，批改结果同时写入学习日志。

### 三、教师端操作指南

**1. 登录**
点击顶部「教师端」，输入工号与姓名进入工作台。登录后页面顶部会显示「欢迎您，XXX 老师」，右上角可退出登录。

**2. 智能备课**
在「智能备课」输入备课主题（如「缺陷检测」），系统会先检索本地教材片段，再生成教学目标、重难点、导入案例与课堂互动问题。

**3. 发布随堂测验**
在「布置随堂任务」输入主题与要求，先让 AI 生成题目草稿并核对，确认无误后点击「确认发布任务给全班」。任务会写入 `assignments.json`，学生端刷新后即可在「我的任务」中看到并作答。

**4. 查看学情诊断报告**
「多维度学情诊断」会汇总：学习记录数、参与学生数、提问次数、实验操作次数、测验正确率，以及最近的学习记录明细。

- 点击「生成学情雷达图」，可按图像基础、边缘提取、缺陷检测、三维重构四个维度查看班级掌握度；大模型不可用时按通过/失败次数本地估算。未安装 plotly 时自动以条形图呈现。
- 每位学生会生成一张个性化建议卡，列出提问次数、实验次数、测验正确率与薄弱知识点标签，并给出针对性的下一步建议。

### 四、本地知识库配置

1. 在项目根目录创建 `knowledge_base` 文件夹（若不存在）。
2. 将课程讲义、教案、实验指导等资料以 `.md` 或 `.txt` 格式放入其中，建议按章节拆分为多个文件。
3. 重启应用，系统会自动读取并按约 600 字切分为语义片段，用于 RAG 检索。
4. 资料越贴近课堂讲授内容，学伴的引导问题与教师端教案就越精准；目录为空时系统会退化为通用回答。

### 五、安全提示

- API Key 只从环境变量 `ZHIPU_API_KEY` 或 `.streamlit/secrets.toml` 读取，不会出现在源码、日志或页面中。
- `.streamlit/secrets.toml` 请加入 `.gitignore`，不要提交到公开仓库或随项目分发。
- 学习日志 `student_records.csv` 与任务文件 `assignments.json` 保存在本地，含学生姓名与学号，请勿在多人共用环境中随意删除或外传。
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
    agent_ctx(sid)  # 新会话的五步状态独立初始化，不会继承上一个会话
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
ensure_log_schema()

# ================= 5. 自动读取本地知识库 =================
# 章节标题识别：Markdown 标题行，或“第X章 / 4.1 小节名”这类教材标题（不把“1. 步骤”当标题）
HEADING_PATTERN = re.compile(
    r"^(#{1,6}\s*.+|第\s*[一二三四五六七八九十百\d]+\s*[章节].*|\d+\.\d+(\.\d+)?[\.、\s].{0,40})$"
)


def is_heading(line: str) -> bool:
    text = str(line or "").strip()
    if not text or len(text) > 45:
        return False
    if text.startswith("#"):
        return True
    return bool(HEADING_PATTERN.match(text)) and not text.endswith(("。", "！", "？", "，"))


if not st.session_state.chunks or "chunk_meta" not in st.session_state:
    folder_path = "knowledge_base"
    files = []
    if os.path.exists(folder_path):
        files = [f for f in sorted(os.listdir(folder_path)) if f.endswith((".md", ".txt"))]

    chunks, sources, metas = [], [], []

    def _push_chunk(body: str, filename: str, section: str) -> None:
        chunks.append(body)
        sources.append(filename)
        metas.append({"source": filename, "section": section})

    for filename in files:
        with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as f:
            text = f.read().encode("utf-8", "ignore").decode("utf-8")
        current_section = os.path.splitext(filename)[0]
        current_chunk = ""
        for sentence in re.split(r"(?<=[。！？\n])", text):
            sentence = sentence.strip()
            if not sentence:
                continue
            if is_heading(sentence):
                # 遇到新标题：先结束上一个资料块，再记录章节名
                if current_chunk:
                    _push_chunk(current_chunk, filename, current_section)
                    current_chunk = ""
                current_section = sentence.lstrip("#").strip()
                continue
            if len(current_chunk) + len(sentence) <= 600:
                current_chunk += sentence
            else:
                if current_chunk:
                    _push_chunk(current_chunk, filename, current_section)
                current_chunk = sentence
        if current_chunk:
            _push_chunk(current_chunk, filename, current_section)

    st.session_state.chunks = chunks
    # 记录每个资料块的来源文件与所属章节，便于引用「资料块 N（文件 · 章节）」
    st.session_state.chunk_sources = sources
    st.session_state.chunk_meta = metas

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
        if st.button("对话答疑", key="tab_chat", type="primary" if st.session_state.student_tab == "chat" else "secondary"):
            st.session_state.student_tab = "chat"
            st.rerun()
        if st.button("我的实验台", key="tab_lab", type="primary" if st.session_state.student_tab == "lab" else "secondary"):
            st.session_state.student_tab = "lab"
            st.rerun()
        if st.button("我的任务", key="tab_tasks", type="primary" if st.session_state.student_tab == "tasks" else "secondary"):
            st.session_state.student_tab = "tasks"
            st.rerun()

    # ---------- 对话（五步递进式导学 Agent） ----------
    if st.session_state.student_tab == "chat":
        sid = st.session_state.current_session
        msgs = st.session_state.sessions[sid]
        ctx = agent_ctx(sid)
        stage_slot = st.empty()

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

            # 只有已经提出过引导问题（第 3 步）之后，学生的回答才进入理解验证
            if ctx["stage"] in (3, 4, 5) and ctx["question"]:
                # 第 4 步：理解验证（本地严格判定为准，大模型只能补充理由或降级）
                ctx["stage"] = 4
                with st.spinner("学伴正在验证你的理解..."):
                    topic_now = ctx["topic"] or locate_topic(user_input)
                    passed, feedback = judge_local(topic_now, user_input, ctx["question"])

                    if API_KEY:
                        judge = api_chat(
                            "你是《机器视觉》课程助教，请严格判定学生对知识点的理解是否到位。\n"
                            f"【知识点】{topic_now}：{TOPIC_NOTES.get(topic_now, '')}\n"
                            f"【引导问题】{ctx['question']}\n"
                            f"【本题必须命中的要点】{'；'.join(TOPIC_KEYPOINTS.get(topic_now, []))}\n"
                            f"【学生回答】{user_input}\n\n"
                            "判定规则：回答是乱码、过短（如“不知道”“不清楚”）、答非所问，"
                            "或没有命中上面任何一个要点，一律判 FAIL；"
                            "只有明确讲清要点之间的因果关系才能判 PASS。\n"
                            "第一行只输出 PASS 或 FAIL；第二行起用不超过 80 字给出理由，"
                            "FAIL 时必须说明缺了哪个要点。不要使用表情符号。",
                            temperature=0.1,
                        )
                        if judge:
                            lines = judge.splitlines()
                            head = lines[0].strip().upper()
                            body = "\n".join(lines[1:]).strip()
                            if head.startswith("FAIL") and passed:
                                # 大模型认为不达标：降级为未通过，避免误判通过
                                passed = False
                                feedback = body or "回答尚未达到本题的要点要求，本轮不能判为通过。"
                            # 本地判定不达标时保持未通过，避免出现“通过 + 建议补充”的矛盾

                    ref = find_chunk_ref(topic_now, user_input)
                    ref_tail = f"\n\n参考：{ref}" if ref else ""

                    if passed:
                        reply = (
                            f"**理解验证** ｜ 通过\n\n{feedback}{ref_tail}\n\n"
                            "**本轮完成** ｜ 五步闭环已走完\n\n"
                            f"你已经把这条机制串起来了。继续挑战：{CHALLENGE_QUESTIONS.get(topic_now, '')}"
                        )
                        ctx.update({"stage": 6, "tries": 0})
                        log_record("理解验证", topic_now, user_input, "通过")
                    else:
                        ctx["tries"] = int(ctx.get("tries", 0)) + 1
                        reply = (
                            f"**理解验证** ｜ 未通过\n\n{feedback}\n\n"
                            "**反馈补救** ｜ 先补齐缺失知识\n\n"
                            f"{remedy_block(topic_now, ctx['question'])}\n\n"
                            "完成后我会再验证一次；这次要先讲清因果，只写名词不算通过。"
                        )
                        ctx["stage"] = 5
                        log_record("理解验证", topic_now, user_input, "未通过")

                    msgs.append({"role": "assistant", "content": reply})
            else:
                # 第 1~3 步：知识定位 → 认知诊断 → 递进提问（到此即停，等学生回答）
                with st.spinner("学伴正在定位知识点..."):
                    topic_now = locate_topic(user_input)
                    level, diag_text = diagnose_question(user_input)
                    guide = scaffold_guide(topic_now, user_input)
                    ref = find_chunk_ref(topic_now, user_input)
                    ref_line = f"\n\n参考：{ref}，可先翻到这一块对照阅读。" if ref else ""

                    reply = (
                        f"**知识定位** ｜ {topic_now}\n\n"
                        f"该问题落在「{TOPIC_NOTES.get(topic_now, '')}」这条主线上。\n\n"
                        f"**认知诊断** ｜ {level}\n\n{diag_text}\n\n"
                        f"**递进提问**\n\n{guide}{ref_line}\n\n"
                        "本轮先停在第 3 步：请先回答上面的小问题，再进入理解验证。"
                    )
                    msgs.append({"role": "assistant", "content": reply})
                    ctx.update(
                        {
                            "stage": 3,
                            "topic": topic_now,
                            "question": extract_question(guide),
                            "tries": 0,
                        }
                    )
                    log_record("提问答疑", user_input, reply, "待跟踪")

        with stage_slot.container():
            if ctx["stage"]:
                render_stagebar(ctx["stage"])
            if not msgs:
                hero("有什么可以帮您？")
            else:
                with st.container(key="thread"):
                    for msg in msgs:
                        st.chat_message(msg["role"]).write(msg["content"])

    # ---------- 图像算法交互实验台 ----------
    elif st.session_state.student_tab == "lab":
        with st.container(key="lab"):
            st.markdown(
                '<div class="list-title">图像算法交互实验台</div>'
                '<div class="list-sub">上传 jpg / png 图像，选择算法并调节参数，左右对比处理前后的差异</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                '<div class="lab-upload-hint">选择或拖拽图片到此处'
                '<span> · 支持 JPG / JPEG / PNG</span></div>',
                unsafe_allow_html=True,
            )
            uploaded = st.file_uploader(
                "上传图像",
                type=["jpg", "jpeg", "png"],
                key="lab_upload",
                label_visibility="collapsed",
            )
            if uploaded is not None:
                st.markdown(
                    f'<div class="lab-file">已选择：{html.escape(uploaded.name)}</div>',
                    unsafe_allow_html=True,
                )

            if not CV_OK:
                notice("当前环境缺少 OpenCV，请先安装 opencv-python 后再使用实验台。", "warn")
            elif uploaded is None:
                empty_state("等待图像输入", "支持 JPG / PNG 格式，建议使用课堂采集的工件或场景图像。")
            else:
                file_bytes = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
                bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if bgr is None:
                    notice("图像解码失败，请更换一张图片。", "error")
                else:
                    with st.container(key="algoseg", horizontal=True):
                        for algo_name in ALGO_ORDER:
                            if st.button(
                                algo_name,
                                key=f"algo_{algo_name}",
                                type=(
                                    "primary"
                                    if st.session_state.get("lab_algo", "灰度化") == algo_name
                                    else "secondary"
                                ),
                            ):
                                st.session_state.lab_algo = algo_name
                                st.session_state.pop("lab_ai_text", None)
                                st.rerun()

                    algo = st.session_state.get("lab_algo", "灰度化")
                    ksize, low, high, thresh = 5, 100, 200, 127
                    if algo == "高斯滤波":
                        ksize = st.slider("高斯核大小（奇数，越大越模糊）", 1, 31, 5, step=2)
                    elif algo == "Canny 边缘检测":
                        col_a, col_b, col_c = st.columns(3)
                        ksize = col_a.slider("高斯核 k（奇数）", 1, 15, 5, step=2)
                        low = col_b.slider("低阈值", 0, 255, 100)
                        high = col_c.slider("高阈值", 0, 255, 200)
                    elif algo == "阈值分割":
                        thresh = st.slider("二值化阈值", 0, 255, 127)

                    k = ksize if ksize % 2 == 1 else ksize + 1
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    blurred = cv2.GaussianBlur(gray, (k, k), 0)
                    grad_show = None
                    if algo == "灰度化":
                        result = gray
                    elif algo == "高斯滤波":
                        result = cv2.cvtColor(cv2.GaussianBlur(bgr, (k, k), 0), cv2.COLOR_BGR2RGB)
                    elif algo == "Canny 边缘检测":
                        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
                        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
                        grad_show = cv2.convertScaleAbs(cv2.magnitude(gx, gy))
                        result = cv2.Canny(blurred, low, high)
                    else:
                        _, result = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)

                    if algo == "高斯滤波":
                        param_text = f"核 {k}×{k}"
                    elif algo == "Canny 边缘检测":
                        param_text = f"核 {k} · 阈值 {low}/{high}"
                    elif algo == "阈值分割":
                        param_text = f"T = {thresh}"
                    else:
                        param_text = "无参数"

                    original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown('<div class="lab-cap">原图</div>', unsafe_allow_html=True)
                        st.image(original_rgb, width="stretch")
                    with c2:
                        st.markdown(
                            f'<div class="lab-cap">处理结果 · {algo}</div>', unsafe_allow_html=True
                        )
                        st.image(result, width="stretch", clamp=True)

                    if algo == "Canny 边缘检测" and grad_show is not None:
                        st.markdown(
                            '<div class="lab-block-title">中间过程（与上方流程图一一对应）</div>',
                            unsafe_allow_html=True,
                        )
                        m1, m2, m3, m4 = st.columns(4)
                        with m1:
                            st.markdown('<div class="lab-cap">02 灰度化</div>', unsafe_allow_html=True)
                            st.image(gray, width="stretch", clamp=True)
                        with m2:
                            st.markdown(
                                f'<div class="lab-cap">03 高斯滤波 · k={k}</div>',
                                unsafe_allow_html=True,
                            )
                            st.image(blurred, width="stretch", clamp=True)
                        with m3:
                            st.markdown('<div class="lab-cap">04 Sobel 梯度幅值</div>', unsafe_allow_html=True)
                            st.image(grad_show, width="stretch", clamp=True)
                        with m4:
                            st.markdown(
                                '<div class="lab-cap">07 边缘图 · NMS+双阈值</div>',
                                unsafe_allow_html=True,
                            )
                            st.image(result, width="stretch", clamp=True)

                    st.markdown(
                        f'<div class="stat-grid">'
                        f'<div class="stat-card"><div class="stat-label">图像尺寸</div>'
                        f'<div class="stat-value">{bgr.shape[1]}×{bgr.shape[0]}</div>'
                        f'<div class="stat-note">宽 × 高（像素）</div></div>'
                        f'<div class="stat-card"><div class="stat-label">灰度均值</div>'
                        f'<div class="stat-value">{gray.mean():.1f}</div>'
                        f'<div class="stat-note">0 偏暗，255 偏亮</div></div>'
                        f'<div class="stat-card"><div class="stat-label">当前参数</div>'
                        f'<div class="stat-value" style="font-size:15px">{param_text}</div>'
                        f'<div class="stat-note">{algo}</div></div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    render_algo_info(algo)

                    # 自动记录：同一张图 + 同一算法 + 同一参数只写一次，避免重复刷屏
                    if "lab_logged" not in st.session_state:
                        st.session_state.lab_logged = set()
                    log_key = f"{uploaded.name}|{algo}|{param_text}|{bgr.shape[1]}x{bgr.shape[0]}"
                    if log_key not in st.session_state.lab_logged:
                        log_record(
                            "图像实验",
                            algo,
                            f"{uploaded.name} · {param_text} · {bgr.shape[1]}×{bgr.shape[0]}",
                            "完成",
                        )
                        st.session_state.lab_logged.add(log_key)
                    st.markdown(
                        '<div class="lab-auto-log">实验已自动记录：算法、参数与图像尺寸会写入学习日志，'
                        f'教师端学情诊断可直接看到（本次：{html.escape(algo)} · {html.escape(param_text)}）。</div>',
                        unsafe_allow_html=True,
                    )

                    if st.button("让 AI 结合当前参数解释", key="lab_ai"):
                        if not API_KEY:
                            notice("未配置 API Key，已展示上方本地原理讲解。", "warn")
                        else:
                            with st.spinner("AI 正在生成解释..."):
                                text = api_chat(
                                    f"用通俗语言向高职学生解释 OpenCV 的{algo}。"
                                    f"当前参数：{param_text}。请结合参数变化说明结果会怎样改变，"
                                    "120 字以内，不使用表情符号。",
                                    temperature=0.5,
                                )
                                if text:
                                    st.session_state.lab_ai_text = text
                                else:
                                    notice("AI 解释生成失败，请参考上方本地原理。", "warn")

                    ai_text = st.session_state.get("lab_ai_text", "")
                    if ai_text:
                        st.markdown(
                            f'<div class="lab-block-title">AI 补充讲解</div>'
                            f'<div class="lab-principle">{html.escape(ai_text)}</div>',
                            unsafe_allow_html=True,
                        )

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
                                    grade_res = api_chat(
                                        f"题目：{task['content']}\n学生作答：{student_ans}\n"
                                        "请判断对错，并给出简短评语。",
                                        temperature=0.1,
                                    )
                                    if not grade_res:
                                        notice("批改服务暂不可用，请稍后重试。", "warn")
                                    else:
                                        st.success(grade_res)
                                        is_correct = (
                                            "正确" if "错误" not in grade_res and "不对" not in grade_res else "错误"
                                        )
                                        log_record("完成作业", task["topic"], student_ans, is_correct)
                            else:
                                notice("答案不能为空，请先填写再提交。", "warn")

# ================= 8. 教师端 =================
else:
    # ---------- 教师登录拦截 ----------
    if not st.session_state.get("teacher_logged_in"):
        hero("教师端登录", "请输入工号与姓名，进入教师工作台")

        with st.container(key="auth"):
            with st.form(key="teacher_login_form"):
                t_col1, t_col2 = st.columns(2)
                with t_col1:
                    teacher_input_id = st.text_input("工号", placeholder="请输入工号")
                with t_col2:
                    teacher_input_name = st.text_input("姓名", placeholder="请输入姓名")

                teacher_submit = st.form_submit_button(label="进入教师工作台", type="primary")

                if teacher_submit:
                    if teacher_input_id and teacher_input_name:
                        st.session_state.teacher_id = teacher_input_id
                        st.session_state.teacher_name = teacher_input_name
                        st.session_state.teacher_logged_in = True
                        st.rerun()
                    else:
                        notice("工号和姓名不能为空，请补充后重试。", "warn")
        st.stop()

    # ---------- 教师工作台头部 ----------
    t_head_l, t_head_r = st.columns([5, 1])
    with t_head_l:
        st.markdown(
            f'<div class="list-title" style="margin-top:6px">'
            f'欢迎您，{html.escape(st.session_state.get("teacher_name", ""))}老师</div>'
            f'<div class="list-sub">备课、出题与学情诊断 · 工号 '
            f'{html.escape(st.session_state.get("teacher_id", ""))}</div>',
            unsafe_allow_html=True,
        )
    with t_head_r:
        if st.button("退出登录", key="teacher_logout"):
            for field in ("teacher_logged_in", "teacher_name", "teacher_id"):
                st.session_state.pop(field, None)
            st.rerun()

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

    # ---------- 多维度学情诊断 ----------
    section_head("03", "多维度学情诊断", "汇总实验、提问与测验数据，自动生成每位学生的个性化学习建议。")

    df = None
    if os.path.exists(LOG_FILE):
        try:
            df = pd.read_csv(LOG_FILE, on_bad_lines="skip").reindex(columns=LOG_COLUMNS)
        except Exception:
            notice("读取数据表失败，可能是文件格式损坏。", "error")

    if df is None or df.empty:
        notice("暂无学生数据，请让学生端先进行几次提问、实验和测验。")
    else:
        # 归一化学号与姓名，构造学生下拉列表
        records = df.copy()
        records["学号"] = records["学号"].fillna("").astype(str).str.strip()
        records["姓名"] = records["姓名"].fillna("").astype(str).str.strip()
        records = records[records["学号"] != ""]

        if records.empty:
            notice("暂无可用的学号记录，请让学生端重新登录并产生学习记录。")
        else:
            pairs = records.groupby("学号")["姓名"].apply(
                lambda s: next((x for x in reversed(list(s)) if x), "未署名")
            )
            scope_options = ["班级总览"] + [f"{name} · {sid}" for sid, name in pairs.items()]
            if st.session_state.get("teacher_scope") not in scope_options:
                st.session_state.teacher_scope = scope_options[0]
            scope = st.selectbox(
                "查看范围",
                scope_options,
                key="teacher_scope",
                help="选择「班级总览」查看全班汇总，或选择具体学生只看他个人的记录。",
            )

            is_single = scope != "班级总览"
            if is_single:
                sel_sid = scope.split(" · ")[-1].strip()
                cur = records[records["学号"] == sel_sid]
                sel_name = pairs.get(sel_sid, "未署名")
            else:
                cur = records
                sel_name = ""

            asks = int((cur["交互类型"] == "提问答疑").sum())
            exps = int((cur["交互类型"] == "图像实验").sum())
            verifies = cur[cur["交互类型"] == "理解验证"]
            fails = int(verifies["评测结果"].eq("未通过").sum())
            wins = int(verifies["评测结果"].eq("通过").sum())
            quiz = cur[cur["交互类型"].isin(["完成作业", "理解验证"])]
            judged = quiz[quiz["评测结果"].isin(["正确", "通过", "错误", "未通过"])]
            accuracy = (
                round(judged["评测结果"].isin(["正确", "通过"]).mean() * 100, 1)
                if len(judged)
                else 0.0
            )

            if is_single:
                st.markdown(
                    f'<div class="list-sub" style="margin:2px 0 10px">'
                    f'当前查看：{html.escape(sel_name)} · 学号 {html.escape(sel_sid)}'
                    f'　（仅统计该生的学习记录）</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="stat-grid">'
                    f'<div class="stat-card"><div class="stat-label">提问次数</div>'
                    f'<div class="stat-value">{asks}</div><div class="stat-note">次对话提问</div></div>'
                    f'<div class="stat-card"><div class="stat-label">实验操作</div>'
                    f'<div class="stat-value">{exps}</div><div class="stat-note">次图像实验</div></div>'
                    f'<div class="stat-card"><div class="stat-label">测验正确率</div>'
                    f'<div class="stat-value">{accuracy}%</div><div class="stat-note">作业与理解验证</div></div>'
                    f'<div class="stat-card"><div class="stat-label">理解验证</div>'
                    f'<div class="stat-value">{wins} / {wins + fails}</div>'
                    f'<div class="stat-note">通过 / 作答</div></div>'
                    f'<div class="stat-card"><div class="stat-label">学习记录</div>'
                    f'<div class="stat-value">{len(cur)}</div><div class="stat-note">条日志</div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="stat-grid">'
                    f'<div class="stat-card"><div class="stat-label">学习记录</div>'
                    f'<div class="stat-value">{len(cur)}</div><div class="stat-note">条日志</div></div>'
                    f'<div class="stat-card"><div class="stat-label">参与学生</div>'
                    f'<div class="stat-value">{cur["学号"].nunique()}</div><div class="stat-note">人</div></div>'
                    f'<div class="stat-card"><div class="stat-label">提问次数</div>'
                    f'<div class="stat-value">{asks}</div><div class="stat-note">次对话提问</div></div>'
                    f'<div class="stat-card"><div class="stat-label">实验操作</div>'
                    f'<div class="stat-value">{exps}</div><div class="stat-note">次图像实验</div></div>'
                    f'<div class="stat-card"><div class="stat-label">测验正确率</div>'
                    f'<div class="stat-value">{accuracy}%</div><div class="stat-note">作业与理解验证</div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # 五步卡点统计：前三步按提问次数计，理解验证按作答数计，反馈补救按未通过数计
            stage_pairs = [
                ("知识定位", asks),
                ("认知诊断", asks),
                ("递进提问", asks),
                ("理解验证", int(len(verifies))),
                ("反馈补救", fails),
            ]
            st.markdown(
                '<div class="lab-block-title">五步递进式导学卡点</div>'
                '<div class="stage-mini">'
                + "".join(
                    f'<div class="stage-mini-item"><div class="stage-mini-name">{name}</div>'
                    f'<div class="stage-mini-value">{value}</div></div>'
                    for name, value in stage_pairs
                )
                + "</div>"
                '<div class="advice-meta" style="margin-top:2px">计数口径：前三步按提问次数，'
                "理解验证按作答次数，反馈补救按未通过次数。</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div class="list-sub" style="margin:14px 0 8px">最近 {min(len(cur), 8)} 条学习记录</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(cur.tail(8))

            # 错题知识点
            weak = weak_points(cur)
            bad = cur[cur["评测结果"].isin(["错误", "未通过"])]
            tags = "".join(f'<span class="tag">{html.escape(w)}</span>' for w in weak)
            if not tags:
                tags = '<span class="tag tag-ok">暂无明显薄弱点</span>'
            bad_lines = "".join(
                f'<div class="advice-meta">· {html.escape(str(topic)[:46])}'
                f'（{html.escape(str(result))}）</div>'
                for topic, result in zip(bad["提问/主题"].tail(5), bad["评测结果"].tail(5))
            )
            if not bad_lines:
                bad_lines = '<div class="advice-meta">暂无错题记录，继续保持。</div>'
            st.markdown(
                f'<div class="lab-block-title">错题知识点</div>'
                f'<div style="margin-bottom:8px">{tags}</div>'
                f"{bad_lines}",
                unsafe_allow_html=True,
            )

            render_radar(
                radar_scores(cur),
                f"{sel_name} 个人掌握度雷达图" if is_single else "班级知识点掌握度雷达图",
            )

            st.markdown('<div class="lab-block-title">个性化学习建议</div>', unsafe_allow_html=True)

            if is_single:
                tips = build_student_advice(cur)
                tip_html = "".join(f"<li>{html.escape(t)}</li>" for t in tips)
                acc_text = f"{accuracy}%"
                st.markdown(
                    f'<div class="advice-card">'
                    f'<div class="advice-name">{html.escape(sel_name)}'
                    f'<span style="font-size:12px;color:#a0a0a0;font-weight:400">'
                    f' · 学号 {html.escape(sel_sid)}</span></div>'
                    f'<div class="advice-meta">提问 {asks} 次 · 实验 {exps} 次 · '
                    f'测验正确率 {acc_text} · 反馈补救 {fails} 次</div>'
                    f'<div style="margin-bottom:10px">{tags}</div>'
                    f'<ul class="advice-list">{tip_html}</ul>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                for sid_val, group in cur.groupby("学号"):
                    sid_text = str(sid_val).strip()
                    if not sid_text:
                        continue
                    name = pairs.get(sid_text, "未署名")
                    g_asks = int((group["交互类型"] == "提问答疑").sum())
                    g_exps = int((group["交互类型"] == "图像实验").sum())
                    g_ver = group[group["交互类型"] == "理解验证"]
                    g_q = group[group["交互类型"].isin(["完成作业", "理解验证"])]
                    g_judged = g_q[g_q["评测结果"].isin(["正确", "通过", "错误", "未通过"])]
                    g_acc = (
                        round(g_judged["评测结果"].isin(["正确", "通过"]).mean() * 100, 1)
                        if len(g_judged)
                        else None
                    )
                    g_weak = weak_points(group)
                    g_tags = "".join(f'<span class="tag">{html.escape(w)}</span>' for w in g_weak)
                    if not g_tags:
                        g_tags = '<span class="tag tag-ok">暂无明显薄弱点</span>'
                    tip_html = "".join(
                        f"<li>{html.escape(t)}</li>" for t in build_student_advice(group)
                    )
                    acc_text = f"{g_acc}%" if g_acc is not None else "暂无"
                    st.markdown(
                        f'<div class="advice-card">'
                        f'<div class="advice-name">{html.escape(name)}'
                        f'<span style="font-size:12px;color:#a0a0a0;font-weight:400">'
                        f' · 学号 {html.escape(sid_text)}</span></div>'
                        f'<div class="advice-meta">提问 {g_asks} 次 · 实验 {g_exps} 次 · '
                        f'测验正确率 {acc_text} · 理解验证 {len(g_ver)} 次</div>'
                        f'<div style="margin-bottom:10px">{g_tags}</div>'
                        f'<ul class="advice-list">{tip_html}</ul>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

# ================= 9. 左侧历史会话侧边栏（最后渲染，保证标题实时更新） =================
if st.session_state.get("student_id"):
    with st.sidebar:
        with st.container(key="sb_new"):
            if st.button("＋ 新建对话", key="sb_new_btn", use_container_width=True, type="primary"):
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
                agent_ctx(sid)  # 恢复该会话自己的五步阶段，互不串台
                st.rerun()
