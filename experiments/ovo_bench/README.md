# OVO-Bench 数据（2026-10-27 下载）
- 来源：HF JoeLeelyf/OVO-Bench，revision fec29e3385747b5642d995370143ba92d2819bd2，只下 src_videos（5 个分卷，校验字节数后解压，分卷已删）。解压后 data/src_videos 44 GB，644 个视频。
- 标注：data/ovo_bench_new.json（GitHub JoeLeelyf/OVO-Bench main 分支 data/ovo_bench_new.json，1,640 条，12 类）。
- 视频核对：video_probe.json（probe_videos.py，cv2）。644 个都能打开；6 个 OpenEQA 视频（1 fps）提问时刻等于视频结尾，结尾前 0.5 s 定位读不到帧，读第一帧正常，按视频末尾处理即可。3 题提问时刻超出视频长度 1–36 s（AutoEvalMetaData/118、star/EDXBD、star/VUOQF），截到视频结尾（realtime_orig 保留原值）。
- 帧率以 30 fps 为主（441 个），分辨率以 1280x720 为主；视频长 6 s 到 2.5 h，中位 308 s。
- 题目文件：data/ovo_mcq_rtbt.jsonl（prep_ovo.py）：当前感知 6 类 837 题 + 回溯 3 类 631 题 = 1,468 题（与 DeltaS 相同的 9 类），每题带视频绝对路径、提问时刻、选项、正确字母。选项数 4 个的 1,371 题，2/3/5 个的 97 题；随机猜对率 当前感知 0.251、回溯 0.270。
- 提问前视频长度中位数：当前感知 164 s、回溯 177 s；超过 300 s 的 408 题（184 个视频），超过 600 s 的 95 题。
- "等待未来再回答"三类（REC/SSR/CRR）不在题目文件里。
