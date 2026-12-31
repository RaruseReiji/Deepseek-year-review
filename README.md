# DeepSeek 年度回顾

把多份 DeepSeek 导出合成一份可持续保存的历史，查看每月提问量、活跃时段、词云和会话时间线。开启 AI 后，报告还会串起一年的主要工作、兴趣和反复出现的选择。第三章收录 D老师写给你的信。

[下载发行包](https://github.com/RaruseReiji/Deepseek-year-review/releases/latest) · [PDF 使用说明](README.pdf) · [DeepSeek 聊天](https://chat.deepseek.com/) · [API 管理](https://platform.deepseek.com/)

## 第一次使用

1. 在 DeepSeek 网页的设置里申请导出数据。下载 ZIP 并保留原件。旧版的 conversations.json、新版 chat_sessions 目录和包含它们的文件夹都可以直接导入。
2. 下载与系统及处理器匹配的压缩包，完整解压到可写目录。一般 Intel、AMD 电脑选 x64，Apple 芯片选 arm64。Windows 双击程序，macOS 与 Linux 在终端进入解压目录后运行下方命令。
3. 每行输入或粘贴一份导出路径，回车确认。重复添加历年备份，最后空行结束。选择年份，决定是否另存所有年份的合并记录。
4. 初次建议选择本地统计。核对数量后重新运行，选择 DeepSeek Flash、Pro、OpenAI 或自定义服务，再选写信模型。往年信件可留空。确认联网后输入密钥。
5. 打开程序最后打印的 report.html。报告内含所有样式，可离线阅读。勾选「只看 ★ 重点会话」可快速浏览重点。

```sh
chmod +x deepseek_year_review
./deepseek_year_review
```

> 本地统计无需密钥，也不调用模型。AI 模式会发送提问文本、摘要和汇总数字，可能产生费用。程序不发送附件文件、历史 AI 回复或思考过程。规则只能遮盖部分敏感内容，请先清理不宜上传的资料。不要公开分享原始导出、合并文件、缓存和私人报告。

## 多次导出怎么合并

同一会话 ID 下按消息 ID 合并，优先采用更新时间较新的会话版本。旧包独有的会话和消息会保留。正文或角色变化的旧消息放在 previous 中，统计采用当前版本。更新时间相同时优先新版结构，其余冲突以后读入的为准。

不同 ID 下的提问照常统计。相同提问可复用摘要。日期按北京时间逐条筛选，跨年对话只分析所选时段内的消息。合并文件可在下一年和新 ZIP 一起导入，不包含附件二进制内容，不能代替原始备份。

<div class="page-break"></div>

## AI 怎样分配篇幅

默认使用 [DeepSeek Flash](https://api-docs.deepseek.com/quick_start/pricing/)，模型 ID 为 deepseek-flash，上下文按 1,000,000 tokens 配置。也可选 deepseek-v4-pro。摘要和写信独立选择，均默认 Flash。摘要关闭思考，写信开启思考。

- 初评为每条有可用文字的会话生成约 40 字摘要、标签、0–5 分和重点标记。评分看这段对话能让人了解你多少。一次触动、创作取舍或对别人的体谅也能得满分。
- 同日相似重点会话按组内最高分排序，至少 4 分才扩写。默认名额为总会话数的 15%（向上取整）。每组只占一个名额，合写约 180 字，写信时也只计一次。长输入按 UTF-8 字节保留首尾，初评上限 24,000，扩写上限 96,000，受上下文进一步限制。
- 写信时会发送标题、摘要、标签、关键词和统计。可用 `--previous-letter 旧信.md` 一同发送旧信全文（UTF-8 Markdown 或 TXT），默认不读旧信。信件单独保存为 年份_AI_Annual_Report.md。

## 源码运行与自动化

推荐 Python 3.12 或 3.13。以下命令在项目目录的独立虚拟环境中执行，示例年份和文件名可自行替换。

```sh
python -m pip install -r requirements.txt
python main.py
python main.py old.zip new.zip --year 2026 --archive
python main.py old.zip new.zip --year 2026 --ai --focus 15
python main.py --ai --reuse 旧报告目录 --year 2026 --out 新目录
python -m unittest -v
```

输入 R 或用 `--reuse` 指定含两个结果 JSON 的 AI 报告目录，只重新写信。用 `--summary-model` 和 `--letter-model` 分别指定同一供应商的模型 ID。添加 `--ai` 即授权联网。密钥优先读取 `--key-file` 指定的纯文本，其次为环境变量，最后隐藏输入。DeepSeek 使用 DEEPSEEK_API_KEY，OpenAI 使用 OPENAI_API_KEY。旧版 apikey.txt 需显式指定。不要把密钥写在命令行中。

自定义服务使用 `--provider custom --base-url https://example.org/v1 --model 模型名 --context 32768`，密钥变量为 REVIEW_API_KEY。服务须兼容 Chat Completions 和 max_tokens。仅向可信服务提交数据，兼容性需自行核对。

## 文件与发布

输出位于当前工作目录的 AI_Annual_Report_年份，可用 `--out` 修改。merge_stats.json 记录合并情况，开启归档后生成 history.json。local 或供应商子目录包含 HTML、Markdown、统计与摘要 JSON。重跑覆盖同名结果，如需对比请指定不同目录。

2.0.0 新增多份导入、重点扩写、断点缓存与多平台构建。推送 main 或手动运行工作流可构建六个平台包，推送 v 开头的标签会在构建全部成功后发布。项目采用 [MIT 许可证](LICENSE)。
