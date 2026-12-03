# RAG-Course-Tutor (基于 RAG 的智能课程导学系统)

本项目为未来科学与工程学院 2026031 项目（面向工科课程的多智能体协同导学系统）的初期原型验证。

## ✨ 核心功能
- **本地知识库问答 (RAG)**：支持上传课程 PDF 资料，系统会提取文本并作为上下文喂给大模型。
- **杜绝幻觉**：通过 Prompt 约束，强制 AI 严格根据上传的 PDF 内容回答，若资料未提及则拒答。
- **过程性评价留痕**：学生在网页的提问与作答记录，会自动保存为本地 CSV 文件，为后续生成学习画像提供数据。

## 🛠️ 技术栈
- 前端界面：Streamlit
- 大模型引擎：智谱 GLM-4 API
- 文档解析：PyMuPDF (fitz)
- 数据处理：Pandas

## 🚀 本地运行方法
1. 安装依赖库：
   `pip install streamlit pymupdf requests pandas`
2. 在 `02.py` 中填入你自己的智谱 API Key。
3. 运行项目：
   `streamlit run 02.py`
