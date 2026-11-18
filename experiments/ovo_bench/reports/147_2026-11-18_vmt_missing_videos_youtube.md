# ovo-147 补下 ActivityNet / YouCook2 缺失视频并做特征（2026-11-18）

目的：给 B 方法 LoRA 扩训练题（用户：“下载视频并处理feature啊”）。不训练，只做数据。

- 需要的视频：qa_time.json 里 HF 源（friedrichor/ActivityNet_Captions、nguyenminh04/youcook2-videos）没有的 877 个（ActivityNet 523 + YouCook2 354，v2_{an,yc}.json missing_in_source）。
- 下载：yt-dlp（tools/ytdl/venv），video only ≤480p，8 路，登录节点 spartan-login1 后台，约 18 分钟。成功 592，失败 285：私有 126、不可用 / 已下架 138+30+5、需登录 5、年龄验证 3、违规删除 2+1（逐个看 err/）。试下 20 个时 15 个成功，时长与题目时间点逐个核对过。
- 转码：m147tc.py = vmt_fetch 原 ffmpeg 命令（2 fps，短边 448，H.264 veryfast CRF 20，g 10，无音频），594 个文件 593 成功，1 个（gRoxcqIRXOU）文件头损坏。原始下载已删。
- 选题：m147sel.py = vmt_select 原规则，新视频全部归训练集（验证集不变）。508 个视频有可用选择题，3,327 道（ActivityNet 2,394 / YouCook2 933）；可当目标（≤1500 s、≥3 选择题）402 个视频 3,172 道；丢弃：开放式 5,754，没下到视频 1,587，证据在结尾之后 6。
- 编码：m147w.py = m133w.py 只改题目文件和输出目录，8 片（m147w0–7，35337830–35337837），1.40 GPU 小时，508/508 个视频 tiles + text 齐全。
- 出流：m147streams.py = m133streams.py 规则不变，池只用新视频，种子 1471：508 条流，平均 40.4 段；问到 15,303 次选择题，证据在保留部分外 3,267，歧义过滤丢 8,932，保留 6,371 次，不重复题 1,601（ActivityNet 1,136 / YouCook2 465）。
- 输出：data/vmt/v2 新增转码、results/r147/data/{qa147,sel147,streams_train147}.json、results/r147/{tiles,text}。

## Erratum (2026-11-18)

失败原因里“不可用 / 已下架 138+30+5”写错了，应为 108+30+5（err/ 日志统计：This video is unavailable 108，Video unavailable…no longer available 30，This video is not available 5）。合计：私有 126、不可用 / 已下架 143、需登录 5、年龄验证 3、违规删除 3，共 280；其余 5 个为其他报错。
