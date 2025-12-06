import os
import gradio as gr
from TTS.api import TTS
import moviepy as mp
from moviepy import VideoFileClip
import torch
import tempfile
import shutil
from pathlib import Path
import whisper
import re

# 尝试导入 langdetect 用于语言自动识别
try:
    from langdetect import detect, LangDetectException
    LANGDETECT_AVAILABLE = True
    print("✅ langdetect 已加载，支持自动语言识别")
except ImportError:
    LANGDETECT_AVAILABLE = False
    print("⚠️ langdetect 未安装，自动语言识别功能不可用")
    print("提示：运行 'pip install langdetect' 启用此功能")

# --- 配置与初始化 ---

# 检查是否有GPU，Coqui TTS 在 GPU 上运行速度快很多，但在 CPU 上也能跑（比较慢）
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在使用设备: {device} (如果是 cpu，生成速度会比较慢，请耐心等待)")

# 创建临时文件目录
TEMP_DIR = Path(tempfile.gettempdir()) / "voice_clone_temp"
TEMP_DIR.mkdir(exist_ok=True)

# 创建音色库目录
VOICE_LIBRARY_DIR = Path.home() / ".voice_clone_library"
VOICE_LIBRARY_DIR.mkdir(exist_ok=True)
print(f"🎵 音色库目录: {VOICE_LIBRARY_DIR}")

# 配置常量
MAX_VIDEO_SIZE_MB = 500  # 最大视频文件大小 (MB)
MAX_TEXT_LENGTH = 500    # 最大文本长度
REFERENCE_AUDIO_DURATION = 15  # 参考音频时长（秒）

# 初始化 TTS 模型
# 第一次运行时会自动下载 XTTS v2 模型（约 2-3 GB）
# 必须同意 Coqui 的 CPML 许可（仅限非商业用途免费）才能使用
print("正在加载 XTTS 模型，首次运行需要下载，请稍候...")
try:
    # 设置环境变量跳过许可确认（仅限非商业使用）
    import os
    os.environ['COQUI_TOS_AGREED'] = '1'
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=True).to(device)
    print("模型加载成功！")
except Exception as e:
    print(f"模型加载失败，请检查网络或配置: {e}")
    tts = None

# 初始化 Whisper 语音识别模型（本地运行）
print("正在加载 Whisper 语音识别模型...")
try:
    # 使用 base 模型（约 140MB），速度和准确度均衡
    # 可选: tiny, base, small, medium, large
    import ssl
    # 临时禁用 SSL 验证以解决证书问题
    ssl._create_default_https_context = ssl._create_unverified_context
    whisper_model = whisper.load_model("base")
    print("Whisper 模型加载成功！")
except Exception as e:
    print(f"Whisper 模型加载失败: {e}")
    print("提示：如果是 SSL 证书问题，请确保网络连接正常")
    whisper_model = None

# 配置 MoviePy 和 Whisper 使用 imageio-ffmpeg（关键修复）
try:
    import imageio_ffmpeg
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    # 为 MoviePy 设置
    os.environ['IMAGEIO_FFMPEG_EXE'] = ffmpeg_path
    os.environ['FFMPEG_BINARY'] = ffmpeg_path
    # 为 Whisper/ffmpeg-python 设置
    os.environ['PATH'] = os.path.dirname(ffmpeg_path) + os.pathsep + os.environ.get('PATH', '')
    print(f"✓ 已配置 FFmpeg 路径: {ffmpeg_path}")
    print(f"✓ 已添加到 PATH: {os.path.dirname(ffmpeg_path)}")
except Exception as e:
    print(f"⚠ FFmpeg 配置警告: {e}")

# 支持的语言映射（XTTS v2 官方支持的语言）
LANGUAGE_MAP = {
    "中文 (Chinese)": "zh-cn",
    "英语 (English)": "en",
    "西班牙语 (Spanish)": "es",
    "法语 (French)": "fr",
    "德语 (German)": "de",
    "意大利语 (Italian)": "it",
    "葡萄牙语 (Portuguese)": "pt",
    "波兰语 (Polish)": "pl",
    "土耳其语 (Turkish)": "tr",
    "俄语 (Russian)": "ru",
    "荷兰语 (Dutch)": "nl",
    "捷克语 (Czech)": "cs",
    "阿拉伯语 (Arabic)": "ar",
    "日语 (Japanese)": "ja",
    "匈牙利语 (Hungarian)": "hu",
    "韩语 (Korean)": "ko"
}

# langdetect 语言代码到 XTTS 语言映射
LANGDETECT_TO_XTTS = {
    "zh-cn": "中文 (Chinese)",
    "zh-tw": "中文 (Chinese)",
    "en": "英语 (English)",
    "es": "西班牙语 (Spanish)",
    "fr": "法语 (French)",
    "de": "德语 (German)",
    "it": "意大利语 (Italian)",
    "pt": "葡萄牙语 (Portuguese)",
    "pl": "波兰语 (Polish)",
    "tr": "土耳其语 (Turkish)",
    "ru": "俄语 (Russian)",
    "nl": "荷兰语 (Dutch)",
    "cs": "捷克语 (Czech)",
    "ar": "阿拉伯语 (Arabic)",
    "ja": "日语 (Japanese)",
    "hu": "匈牙利语 (Hungarian)",
    "ko": "韩语 (Korean)"
}

def save_voice_to_library(audio_path, video_name=None):
    """
    保存音频样本到音色库
    """
    try:
        import shutil
        from datetime import datetime
        
        # 生成唯一文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if video_name:
            # 从视频文件名提取名称（去除扩展名）
            base_name = Path(video_name).stem
            voice_name = f"{base_name}_{timestamp}.wav"
        else:
            voice_name = f"voice_{timestamp}.wav"
        
        dest_path = VOICE_LIBRARY_DIR / voice_name
        shutil.copy2(audio_path, dest_path)
        
        print(f"✓ 音色已保存到库: {voice_name}")
        return str(dest_path), voice_name
    except Exception as e:
        print(f"⚠ 保存音色失败: {e}")
        return None, None


def get_voice_library_list():
    """
    获取音色库列表
    """
    try:
        voices = []
        for wav_file in VOICE_LIBRARY_DIR.glob("*.wav"):
            voices.append((str(wav_file), wav_file.name))
        # 按时间降序排列
        voices.sort(key=lambda x: os.path.getmtime(x[0]), reverse=True)
        return voices
    except Exception as e:
        print(f"⚠ 读取音色库失败: {e}")
        return []
def validate_video_file(video_path):
    """验证视频文件"""
    if not video_path or not os.path.exists(video_path):
        raise ValueError("视频文件不存在")
    
    # 检查文件大小
    file_size_mb = os.path.getsize(video_path) / (1024 * 1024)
    if file_size_mb > MAX_VIDEO_SIZE_MB:
        raise ValueError(f"视频文件过大（{file_size_mb:.1f}MB），请上传小于 {MAX_VIDEO_SIZE_MB}MB 的视频")
    
    # 检查文件扩展名
    valid_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm']
    if not any(video_path.lower().endswith(ext) for ext in valid_extensions):
        raise ValueError(f"不支持的视频格式，请上传: {', '.join(valid_extensions)}")
    
    return True

def get_ffmpeg_path():
    try:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and os.path.exists(path):
            return path
    except Exception:
        pass
    import shutil as _sh
    which = _sh.which("ffmpeg")
    return which if which else None


def run_ffmpeg_extract(input_path, output_path, start=None, duration=None):
    """
    使用 FFmpeg 提取音频为 16kHz 单声道 PCM WAV；若 FFmpeg 不可用则回退到 MoviePy。
    """
    ffmpeg_bin = get_ffmpeg_path()
    if ffmpeg_bin:
        try:
            cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", input_path, "-vn"]
            if start is not None:
                cmd += ["-ss", str(start)]
            if duration is not None:
                cmd += ["-t", str(duration)]
            cmd += ["-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", output_path]
            
            print(f"[FFmpeg] 执行命令: {' '.join(cmd[:3])}... (输入: {input_path})")
            
            import subprocess
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            print(f"[FFmpeg] 返回码: {result.returncode}, 输出大小: {os.path.getsize(output_path) if os.path.exists(output_path) else 0} bytes")
            
            if result.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
                print(f"[FFmpeg] ✓ 提取成功")
                return output_path
            else:
                stderr = result.stderr.decode(errors='ignore')[:200]
                print(f"[FFmpeg] ✗ 提取失败，错误: {stderr}")
                # FFmpeg 失败，继续回退到 MoviePy
        except Exception as e:
            print(f"[FFmpeg] ✗ 异常，回退到 MoviePy: {e}")
    else:
        print("[FFmpeg] 未找到 FFmpeg，直接使用 MoviePy")
    
    # 回退：使用 MoviePy 提取
    print(f"[MoviePy] 开始提取音频: {input_path}")
    video = None
    audio = None
    try:
        video = VideoFileClip(input_path)
        if video.audio is None:
            raise ValueError("视频文件没有音轨，无法提取声音")
        
        if start is not None or duration is not None:
            s = start or 0
            e = min(video.duration, (start or 0) + (duration or video.duration))
            if e < 3:
                raise ValueError(f"视频音频时长太短（{e:.1f}秒），建议至少 3 秒以上")
            audio = video.audio.subclip(s, e)
            print(f"[MoviePy] 截取片段: {s:.1f}s - {e:.1f}s")
        else:
            audio = video.audio
            print(f"[MoviePy] 提取完整音频")
        
        audio.write_audiofile(
            output_path,
            codec='pcm_s16le',
            fps=16000,
            verbose=False,
            logger=None
        )
        print(f"[MoviePy] ✓ 提取成功，大小: {os.path.getsize(output_path)} bytes")
        return output_path
    finally:
        try:
            audio and audio.close()
        except:
            pass
        try:
            video and video.close()
        except:
            pass


def resolve_video_path(video_file):
    """兼容 Gradio 传入的多种类型，统一返回本地视频路径"""
    if isinstance(video_file, str):
        return video_file
    if isinstance(video_file, dict):
        return video_file.get("name") or video_file.get("path") or video_file.get("data") or ""
    try:
        return getattr(video_file, "name", "") or getattr(video_file, "path", "")
    except Exception:
        return ""


def extract_audio_segment(video_path, duration=REFERENCE_AUDIO_DURATION, save_to_library=True):
    """
    从视频中提取前 duration 秒的音频作为参考音频（FFmpeg 实现）。
    XTTS 不需要很长的音频，6-15秒清晰的语音效果最好。
    如果 save_to_library=True，则同时保存到音色库。
    """
    try:
        temp_audio = tempfile.NamedTemporaryFile(suffix='.wav', dir=TEMP_DIR, delete=False)
        output_audio_path = temp_audio.name
        temp_audio.close()

        if not os.path.exists(video_path):
            raise ValueError("视频文件不存在或路径不正确")

        # 使用 FFmpeg 提取片段
        result_path = run_ffmpeg_extract(video_path, output_audio_path, start=0, duration=duration)
        
        # 保存到音色库
        if save_to_library and result_path:
            video_name = Path(video_path).name
            library_path, voice_name = save_voice_to_library(result_path, video_name)
            if library_path:
                print(f"✓ 音色库新增: {voice_name}")
        
        return result_path

    except Exception as e:
        if 'output_audio_path' in locals() and os.path.exists(output_audio_path):
            try:
                os.remove(output_audio_path)
            except:
                pass
        raise RuntimeError(f"视频音频提取失败: {str(e)}")

def extract_full_audio(video_path):
    """
    提取视频的完整音频（用于语音识别，FFmpeg 实现）
    """
    try:
        temp_audio = tempfile.NamedTemporaryFile(suffix='.wav', dir=TEMP_DIR, delete=False)
        output_audio_path = temp_audio.name
        temp_audio.close()

        if not os.path.exists(video_path):
            raise ValueError("视频文件不存在或路径不正确")

        return run_ffmpeg_extract(video_path, output_audio_path)

    except Exception as e:
        if 'output_audio_path' in locals() and os.path.exists(output_audio_path):
            try:
                os.remove(output_audio_path)
            except:
                pass
        raise RuntimeError(f"视频音频提取失败: {str(e)}")

def speech_to_text(audio_path, language="zh-CN"):
    """
    将音频转换为文字（使用本地 Whisper 模型）
    """
    try:
        if whisper_model is None:
            return "[语音识别模型未加载，请重启程序]"
        
        print(f"开始语音识别: {audio_path}")
        
        # Whisper 语言映射
        whisper_lang_map = {
            "中文 (Chinese)": "zh",
            "英语 (English)": "en",
            "日语 (Japanese)": "ja",
            "韩语 (Korean)": "ko",
            "法语 (French)": "fr",
            "德语 (German)": "de",
            "西班牙语 (Spanish)": "es",
            "意大利语 (Italian)": "it"
        }
        
        lang_code = whisper_lang_map.get(language, "zh")
        
        # 使用 librosa 或 soundfile 手动加载音频，避免 Whisper 内部调用 ffmpeg
        try:
            import soundfile as sf
            import numpy as np
            audio_data, sample_rate = sf.read(audio_path)
            # 如果是立体声，转换为单声道
            if len(audio_data.shape) > 1:
                audio_data = audio_data.mean(axis=1)
            # 确保数据类型为 float32（Whisper 要求）
            audio_data = audio_data.astype(np.float32)
            # Whisper 需要 16kHz，如果不是则重采样
            if sample_rate != 16000:
                import librosa
                audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)
                audio_data = audio_data.astype(np.float32)  # 重采样后再次确保类型
            print(f"[音频] 已加载: {len(audio_data)} 采样点, {sample_rate}Hz, dtype={audio_data.dtype}")
        except ImportError:
            print("[警告] soundfile 未安装，使用 Whisper 内置加载器")
            audio_data = audio_path  # 回退到路径模式
        except Exception as e:
            print(f"[警告] 手动加载音频失败: {e}，使用 Whisper 内置加载器")
            audio_data = audio_path
        
        # 使用 Whisper 进行语音识别（完全本地）
        result = whisper_model.transcribe(
            audio_data,
            language=lang_code,
            fp16=False  # CPU 模式下不使用 FP16
        )
        
        text = result["text"].strip()
        
        if not text:
            return "[无法识别音频内容，请确认视频有清晰人声]"
        
        print(f"识别成功: {text[:100]}...")
        return text
        
    except Exception as e:
        print(f"语音识别错误: {e}")
        import traceback
        traceback.print_exc()
        return f"[语音转文字失败: {str(e)}]"

def auto_extract_text_from_video(video_file, language, progress=gr.Progress()):
    """
    自动从视频提取语音并转文字
    """
    try:
        if video_file is None:
            return "", "❌ 请先上传视频文件！"
        
        print(f"\n{'='*60}")
        print(f"开始自动提取流程")
        print(f"{'='*60}")
        
        progress(0.2, desc="验证视频...")
        video_path = resolve_video_path(video_file)
        print(f"[1/3] 视频路径: {video_path}")
        
        if not video_path or not os.path.exists(video_path):
            return "", "❌ 视频文件路径无效或不存在"
        validate_video_file(video_path)
        print(f"[1/3] ✓ 视频验证通过")
        
        progress(0.4, desc="提取音频...")
        print(f"[2/3] 开始提取音频...")
        audio_path = extract_full_audio(video_path)
        print(f"[2/3] ✓ 音频提取成功: {audio_path}")
        
        progress(0.7, desc="语音转文字...")
        print(f"[3/3] 开始语音识别（语言: {language}）...")
        text = speech_to_text(audio_path, language)
        print(f"[3/3] ✓ 识别完成，文本长度: {len(text)} 字符")
        
        # 清理临时文件
        try:
            os.unlink(audio_path)
            print(f"✓ 已清理临时音频文件")
        except:
            pass
        
        progress(1.0, desc="完成！")
        print(f"{'='*60}\n")
        
        if text.startswith("["):
            return text, f"⚠️ {text}"
        
        return text, f"✅ 成功提取 {len(text)} 个字符"
        
    except Exception as e:
        print(f"❌ 提取失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return "", f"❌ 提取失败: {str(e)}"

def clone_voice(video_file, text_input, language, cached_ref_audio, progress=gr.Progress()):
    """
    主处理函数：视频 -> 音频 -> 克隆生成
    直接使用缓存的参考音色（从视频提取的原音频）
    """
    reference_audio_path = None
    
    try:
        # 验证输入
        if video_file is None:
            gr.Error("❌ 请先上传视频文件！"); return None
        
        video_path = resolve_video_path(video_file)
        if not video_path or not os.path.exists(video_path):
            gr.Error("❌ 视频文件路径无效或不存在"); return None
        
        if not text_input or not text_input.strip():
            gr.Error("❌ 请输入要合成的文字！"); return None
        
        if len(text_input) > MAX_TEXT_LENGTH:
            gr.Error(f"❌ 文本过长（{len(text_input)} 字符），请控制在 {MAX_TEXT_LENGTH} 字符以内"); return None
        
        if tts is None:
            gr.Error("❌ 模型未成功加载，请检查后台日志或重启应用"); return None

        gr.Info("🔄 开始处理：正在准备参考音色..."); print(f"开始处理视频: {video_path}...")
        progress(0.1, desc="验证视频文件...")
        
        # 验证视频文件
        validate_video_file(video_path)
        
        # 1. 使用缓存的原音频作为参考音色，如果没有则从视频提取
        progress(0.3, desc="准备参考音色...")
        if cached_ref_audio and os.path.exists(cached_ref_audio):
            reference_audio_path = cached_ref_audio
            print(f"使用缓存的原音频作为参考: {cached_ref_audio}")
        else:
            print("未找到缓存，开始从视频提取参考音频...")
            reference_audio_path = extract_audio_segment(video_path, save_to_library=False)
        
        # 2. 获取目标语言代码并验证
        target_lang = LANGUAGE_MAP.get(language, "en")
        print(f"目标语言: {language} -> 语言代码: {target_lang}")
        
        # 验证语言是否被模型支持
        try:
            # XTTS v2 支持的语言列表
            supported_langs = tts.languages if hasattr(tts, 'languages') else list(LANGUAGE_MAP.values())
            if target_lang not in supported_langs:
                print(f"⚠️ 警告: 语言 '{target_lang}' 可能不被模型支持")
                print(f"模型支持的语言: {supported_langs}")
        except Exception as e:
            print(f"无法验证语言支持: {e}")
        
        # 3. 生成唯一的输出文件
        temp_output = tempfile.NamedTemporaryFile(
            suffix='.wav',
            dir=TEMP_DIR,
            delete=False
        )
        output_path = temp_output.name
        temp_output.close()
        
        # 4. 执行克隆与合成（一次性完成）
        progress(0.6, desc="正在克隆声音并合成...")
        print(f"开始声音克隆 - 语言: {language} ({target_lang})")
        print(f"文本内容: {text_input[:50]}{'...' if len(text_input) > 50 else ''}")
        print(f"参考音色: {reference_audio_path}")
        print(f"输出路径: {output_path}")
        
        # 执行TTS生成（同步等待完成）
        try:
            tts.tts_to_file(
                text=text_input.strip(),
                speaker_wav=reference_audio_path,
                language=target_lang,
                file_path=output_path
            )
        except Exception as tts_error:
            print(f"TTS生成错误: {tts_error}")
            # 如果是语言不支持的错误，给出更明确的提示
            error_msg = str(tts_error)
            if "language" in error_msg.lower() or "not supported" in error_msg.lower():
                raise RuntimeError(f"语言 '{language}' ({target_lang}) 不被模型支持。请选择中文或英语")
            else:
                raise RuntimeError(f"语音生成失败: {error_msg}")
        
        # 验证输出文件是否成功生成
        if not os.path.exists(output_path) or os.path.getsize(output_path) < 1024:
            raise RuntimeError(f"音频生成失败或文件过小: {output_path}")
        
        progress(1.0, desc="生成完成！")
        print(f"✅ 声音克隆成功！输出文件: {output_path}, 大小: {os.path.getsize(output_path)} bytes")
        
        gr.Info(f"✅ 生成成功！语言: {language}，文本长度: {len(text_input)} 字符")
        return output_path  # 直接返回路径，组件已默认可见

    except ValueError as ve:
        print(f"输入验证错误: {ve}")
        gr.Error(f"❌ 输入错误: {str(ve)}"); return None
    except RuntimeError as re:
        print(f"运行时错误: {re}")
        gr.Error(f"❌ 处理错误: {str(re)}"); return None
    except Exception as e:
        print(f"未知错误: {e}")
        import traceback
        traceback.print_exc()
        gr.Error(f"❌ 发生错误: {str(e)}"); return None
    
    finally:
        # 不清理参考音频缓存，保留供后续使用（避免重复提取）
        pass

def cleanup_old_files():
    """清理超过1小时的临时文件"""
    try:
        import time
        current_time = time.time()
        for file_path in TEMP_DIR.glob("*.wav"):
            if current_time - os.path.getmtime(file_path) > 3600:  # 1小时
                try:
                    os.remove(file_path)
                    print(f"清理过期文件: {file_path}")
                except:
                    pass
    except Exception as e:
        print(f"清理过期文件时出错: {e}")

# 语音库辅助函数
def list_voice_library():
    try:
        files = []
        for p in VOICE_LIBRARY_DIR.glob("*.wav"):
            files.append(str(p))
        files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return files
    except Exception as e:
        print(f"读取音色库失败: {e}")
        return []

def refresh_voice_library():
    files = list_voice_library()
    return gr.update(choices=files, value=None), f"✅ 已刷新，当前音色数: {len(files)}"

def preview_voice(path):
    return path or None

def set_reference_voice(path):
    if not path or not os.path.exists(path):
        return None, "❌ 请选择有效的音色文件", "当前参考音色：未选择"
    name = Path(path).name
    return path, f"✅ 已设为参考音色: {name}", f"当前参考音色：{name}"

def rename_voice(path, new_name):
    try:
        if not path or not os.path.exists(path):
            return gr.update(), "❌ 请选择有效的音色文件"
        safe = "".join(c for c in (new_name or "").strip() if c.isalnum() or c in ("_", "-", " "))
        if not safe:
            return gr.update(), "❌ 新名称无效"
        dest = VOICE_LIBRARY_DIR / f"{safe}.wav"
        if dest.exists():
            return gr.update(), "⚠️ 已存在同名文件"
        shutil.move(path, dest)
        files = list_voice_library()
        return gr.update(choices=files, value=str(dest)), f"✅ 重命名成功: {dest.name}"
    except Exception as e:
        return gr.update(), f"❌ 重命名失败: {e}"

def delete_voice(path):
    try:
        if not path or not os.path.exists(path):
            return gr.update(), None, "❌ 请选择有效的音色文件"
        os.remove(path)
        files = list_voice_library()
        return gr.update(choices=files, value=None), None, "✅ 已删除"
    except Exception as e:
        return gr.update(), None, f"❌ 删除失败: {e}"

# 语音库辅助函数
def list_voice_library():
    try:
        files = []
        for p in VOICE_LIBRARY_DIR.glob("*.wav"):
            files.append(str(p))
        files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return files
    except Exception as e:
        print(f"读取音色库失败: {e}")
        return []

def refresh_voice_library():
    files = list_voice_library()
    return gr.update(choices=files, value=None), f"✅ 已刷新，当前音色数: {len(files)}"

def preview_voice(path):
    return path or None

def set_reference_voice(path):
    if not path or not os.path.exists(path):
        return None, "❌ 请选择有效的音色文件", "当前参考音色：未选择"
    name = Path(path).name
    return path, f"✅ 已设为参考音色: {name}", f"当前参考音色：{name}"

def rename_voice(path, new_name):
    try:
        if not path or not os.path.exists(path):
            return gr.update(), "❌ 请选择有效的音色文件"
        safe = "".join(c for c in (new_name or "").strip() if c.isalnum() or c in ("_", "-", " "))
        if not safe:
            return gr.update(), "❌ 新名称无效"
        dest = VOICE_LIBRARY_DIR / f"{safe}.wav"
        if dest.exists():
            return gr.update(), "⚠️ 已存在同名文件"
        shutil.move(path, dest)
        files = list_voice_library()
        return gr.update(choices=files, value=str(dest)), f"✅ 重命名成功: {dest.name}"
    except Exception as e:
        return gr.update(), f"❌ 重命名失败: {e}"

def delete_voice(path):
    try:
        if not path or not os.path.exists(path):
            return gr.update(), None, "❌ 请选择有效的音色文件"
        os.remove(path)
        files = list_voice_library()
        return gr.update(choices=files, value=None), None, "✅ 已删除"
    except Exception as e:
        return gr.update(), None, f"❌ 删除失败: {e}"

# 导航切换
def on_nav_change(choice):
    return (
        gr.update(visible=choice == "克隆"),
        gr.update(visible=choice == "音色库"),
        gr.update(visible=choice == "说明与状态")
    )

def auto_detect_language(text):
    """
    自动检测文本语言并返回对应的 XTTS 语言选项
    """
    if not text or not text.strip():
        return gr.update()  # 空文本，不更新
    
    if not LANGDETECT_AVAILABLE:
        return gr.update()  # langdetect 未安装，不更新
    
    try:
        # 检测语言
        detected_lang = detect(text.strip())
        print(f"🔍 检测到文本语言: {detected_lang}")
        
        # 映射到 XTTS 支持的语言
        xtts_lang = LANGDETECT_TO_XTTS.get(detected_lang)
        
        if xtts_lang:
            print(f"✅ 自动切换语言为: {xtts_lang}")
            return gr.update(value=xtts_lang)
        else:
            # 如果检测到的语言不在映射表中，尝试模糊匹配
            for lang_code, lang_name in LANGDETECT_TO_XTTS.items():
                if detected_lang.startswith(lang_code[:2]):  # 比如 zh-cn 和 zh-tw 都匹配 zh
                    print(f"✅ 模糊匹配语言为: {lang_name}")
                    return gr.update(value=lang_name)
            
            print(f"⚠️ 未知语言: {detected_lang}，保持当前选择")
            return gr.update()  # 未知语言，不更新
            
    except LangDetectException as e:
        print(f"⚠️ 语言检测失败: {e}")
        return gr.update()  # 检测失败，不更新
    except Exception as e:
        print(f"⚠️ 语言检测错误: {e}")
        return gr.update()  # 其他错误，不更新

# --- 构建 Gradio 界面 ---

with gr.Blocks(title="AI 视频声音克隆工具") as demo:
    
    # 全局样式 - 清爽现代风

    
    # 头部 - 清爽卡片
    gr.Markdown("## 🎙️ AI 视频声音克隆工具")
    gr.HTML("")
    

    
    reference_voice_state = gr.State(None)  # 保留但不使用
    cached_reference_audio = gr.State(None)  # 缓存预提取的参考音色
    # 主体功能区域 - Tabs 导航
    with gr.Column():
        gr.Markdown("### 上传视频")
        video_input = gr.Video(label="", sources=["upload"], height=200)
        auto_status = gr.Textbox(label="", lines=2, interactive=False, visible=False, placeholder="")
        gr.Markdown("### 文本内容")
        text_input = gr.Textbox(label="", placeholder="📝 上传视频后将自动识别文字\n\n您也可以直接输入或编辑（最多500字符）", lines=2, max_lines=5)
        gr.Markdown("### 选择语言")
        language_input = gr.Dropdown(choices=list(LANGUAGE_MAP.keys()), value="英语 (English)", label="")
        submit_btn = gr.Button("✨ 开始克隆声音 (Generate)", variant="primary", size="lg", elem_id="primary-btn")
        gr.Markdown("### 生成音频")
        audio_output = gr.Audio(label="", type="filepath")
        gr.Markdown("### 原始音频（可试听与对比）")
        original_audio = gr.Audio(label="", type="filepath")







    # 视频上传自动触发提取
    def on_video_upload(video_file, language):
        """视频上传后自动提取音频并识别文字，并预提取参考音色缓存"""
        if video_file is None:
            return "", gr.update(visible=False, value=""), None, None
        
        try:
            # 显示处理状态
            gr.Info("🔄 正在自动处理：提取音频 + 识别文字 + 预备参考音色...")
            
            # 解析与验证视频
            video_path = resolve_video_path(video_file)
            if not video_path or not os.path.exists(video_path):
                raise ValueError("视频文件路径无效或不存在")
            validate_video_file(video_path)
            
            # 提取原始完整音频（不删除，用于前端显示）
            audio_path = extract_full_audio(video_path)
            print(f"✅ 原始音频已提取: {audio_path}")
            
            # 同时预提取参考音色（前15秒）并缓存，不保存到音色库
            print("ℹ️ 正在预提取参考音色...")
            reference_audio_path = extract_audio_segment(video_path, save_to_library=False)
            print(f"✅ 参考音色已缓存: {reference_audio_path}")
            
            # 调用语音识别（使用原始音频）
            text = speech_to_text(audio_path, language)
            print(f"✅ 语音识别完成，文本长度: {len(text)}")
            
            # 验证音频文件是否存在
            if not os.path.exists(audio_path):
                print(f"⚠️ 警告：原始音频文件不存在: {audio_path}")
                raise FileNotFoundError(f"原始音频文件未找到: {audio_path}")
            
            print(f"✅ 原始音频文件存在，大小: {os.path.getsize(audio_path)} bytes")
            gr.Info("✅ 自动识别完成，参考音色已预备")
            
            # 返回：文本、状态（隐藏）、原音频（显示）、缓存的参考音色
            return text, gr.update(visible=False, value=""), audio_path, reference_audio_path
        except Exception as e:
            print(f"❌ 处理失败: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            gr.Error(f"❌ 自动处理失败: {str(e)}\n💡 请手动输入文字内容")
            return "", gr.update(visible=False, value=""), None, None
    
    # 绑定视频上传事件
    video_input.change(
        fn=on_video_upload,
        inputs=[video_input, language_input],
        outputs=[text_input, auto_status, original_audio, cached_reference_audio]
    )
    
    # 绑定文本框变化事件（自动检测语言）
    text_input.change(
        fn=auto_detect_language,
        inputs=[text_input],
        outputs=[language_input]
    )

    # 绑定生成事件
    submit_btn.click(
        fn=clone_voice,
        inputs=[video_input, text_input, language_input, cached_reference_audio],
        outputs=[audio_output]
    )
    
    # 启动时清理旧文件
    demo.load(cleanup_old_files)

# 启动应用
if __name__ == "__main__":
    print("=" * 60)
    print("🎤 AI 视频声音克隆工具启动中...")
    print(f"💾 完全本地运行 - Whisper + XTTS v2")
    print(f"📁 临时文件目录: {TEMP_DIR}")
    print(f"🖥️ 运行设备: {device.upper()}")
    print(f"✅ XTTS 模型: {'[\u2713] 已加载' if tts else '[X] 加载失败'}")
    print(f"✅ Whisper 模型: {'[\u2713] 已加载' if whisper_model else '[X] 加载失败'}")
    print("=" * 60)
    print("🔒 隐私安全：所有数据处理均在本地进行，不上传任何信息")
    print("=" * 60)
    
    # share=True 可以生成一个公网链接分享给朋友，不需要可以去掉
    # inbrowser=True 会自动打开浏览器
    demo.launch(
        share=False, 
        inbrowser=True,  # 自动打开浏览器
        server_name="0.0.0.0",  # 允许局域网访问
        server_port=7860        # 默认端口
    )
