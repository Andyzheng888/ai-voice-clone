# AI 视频声音克隆工具

基于 Coqui TTS 和 OpenAI Whisper 的端到端语音克隆工具。

## 功能特性

- 🎯 **视频音频提取**：自动从视频中提取前 15 秒音频作为克隆样本
- 🗣️ **语音识别**：使用 Whisper 识别视频中的语音内容
- 🎨 **文本编辑**：支持修改识别的文本内容
- 🌍 **多语言支持**：支持中文、英文等多种语言
- 🔊 **语音克隆**：使用提取的音频样本克隆任意文本的语音
- 🎵 **音频对比**：可对比原始音频和生成的克隆音频

## 快速开始

### 方式 1：直接运行 EXE（推荐）

从 [Releases](../../releases) 下载最新版本的 `AI语音克隆工具.exe`，双击运行即可。

**首次运行**会自动下载 AI 模型（约 3GB），请耐心等待。

### 方式 2：从源码运行

需要 Python 3.9+ 环境：

```bash
# 安装依赖
pip install -r requirements.txt

# 运行程序
python voice_clone_app.py
```

浏览器会自动打开 http://localhost:7860

## 系统要求

- Windows 10/11（64位）
- 至少 8GB 内存
- 至少 5GB 可用磁盘空间
- 网络连接（首次下载模型）

## 技术栈

- **语音克隆**：Coqui TTS (XTTS v2)
- **语音识别**：OpenAI Whisper
- **界面**：Gradio
- **视频处理**：MoviePy
- **深度学习**：PyTorch

## 开发

### 自动打包 EXE

推送代码到 GitHub 后，GitHub Actions 会自动在 Windows 环境打包成 exe 文件。

下载位置：Actions → 选择最新的 workflow run → Artifacts → AI语音克隆工具-exe

### 手动打包

Windows 环境下：

```bash
pip install -r requirements.txt
pip install pyinstaller
python build_exe.py
```

生成的 exe 位于 `dist/AI语音克隆工具.exe`

## 许可证

MIT License
