# 本地部署 Qwen4-35B-A3B / Qwen3.5-9B

用 [llama.cpp](https://github.com/ggml-org/llama.cpp)（CUDA 加速）在本机运行 Qwen 模型，`config.env` 里的 `MODEL` 一行切换。

- 机器：NVIDIA RTX A3000 12GB 笔记本显卡（Ampere，sm_86），62 GB 内存，NVMe SSD
- 模型（见下文"两个模型"）：
  - **Qwen4-35B-A3B**（默认）：[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 的 UD-Q4_K_XL（36 GB），显存 / 内存 / SSD 三层存放
  - **Qwen3.5-9B**：[unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) 的 Q6_K（7.5 GB），全部放在显存
- 视觉：两个模型都附带 `mmproj-F16.gguf`，支持图片输入
- PDF：可在对话中读取本地 PDF，或转换为 .md（扫描页用模型自身的视觉能力识别）
- 工具调用：模型可以自己决定去资料库文件夹里查找、搜索、阅读 PDF（只读）
- 联网搜索：通过本机的 SearXNG 汇总 Google、Bing、DuckDuckGo 等的结果，默认每次联网前先问你
- Claude Code 界面：可以用 Claude Code 的终端界面驱动本地模型（与平时的 `claude` 完全隔离）

## 目录结构

```
local-LLM/
├── README.md
├── LICENSE                    # MIT
├── .gitignore                 # 不入库的内容：权重、编译产物、运行记录、个人 PDF
├── config.env                 # 所有运行参数（模型路径、端口、上下文、线程、采样）
├── requirements.txt           # Python 依赖（固定版本）：prompt_toolkit、pymupdf4llm、trafilatura（装在 .venv/）
├── scripts/
│   ├── build_llama_cpp.sh     # 编译 llama.cpp（CUDA）
│   ├── download_model.sh      # 下载 GGUF 权重，可选量化等级
│   ├── serve.sh               # 启动 API 服务器 + 网页聊天界面（--router：多模型，按请求切换）
│   ├── chat.sh                # 终端交互聊天（自动启动服务器）
│   ├── chat.py                # 终端聊天客户端（prompt_toolkit，中文编辑正常）
│   ├── claude-local.sh        # 用 Claude Code 的界面跑本地模型（隔离配置）
│   ├── mcp_server.py          # 把 PDF/联网工具以 MCP 形式提供给 Claude Code
│   ├── services.sh            # chat.sh 和 claude-local.sh 共用：按需启动/停止服务
│   ├── llama_api.py           # 各脚本共用：查服务器当前运行的是哪个模型
│   ├── pdf2md.py              # PDF → Markdown、按章节拆分（chat.py 也用它）
│   ├── study_notes.py         # 整本书逐章翻译 + 讲解，生成中文学习笔记
│   ├── library.py             # 模型可调用的只读 PDF 工具（列出/打开/搜索/阅读）
│   ├── web.py                 # 模型可调用的联网工具（web_search、fetch_page）
│   ├── searxng.sh             # 启动/停止本机的 SearXNG 搜索服务（Docker）
│   ├── test_api.sh            # 向服务器发一条测试请求
│   └── gpu_monitor.py         # 在终端里看 GPU 利用率、显存、PCIe 传输、功耗随时间的曲线
├── models/<模型名>/           # 模型权重：qwen4-35b-a3b/、qwen3.5-9b/（不入库）
├── library/                   # 默认资料库文件夹：放进来的 PDF 模型可以自己查阅（不入库）
├── notes/                     # study_notes.py 生成的学习笔记（不入库）
├── cache/                     # 书的拆分结果、学习笔记的分段缓存（按模型分开）等（不入库，可随时删除）
├── services/searxng/          # SearXNG 的配置（首次启动时生成，不入库）
├── services/claude-code/      # claude-local.sh 专用的 Claude Code 配置与聊天记录（不入库）
├── vendor/llama.cpp/          # llama.cpp 源码与编译产物（不入库）
└── logs/                      # 下载/编译日志
```

## 从零开始

git 里只有脚本、配置和文档。模型权重、llama.cpp、Python 环境都由脚本重新下载或编译，而且都固定在测试过的版本：

| 内容 | 怎么得到 | 固定在 |
|---|---|---|
| llama.cpp（`vendor/`） | `scripts/build_llama_cpp.sh` | 提交 `8387d23`（2026-12-07），`LLAMA_CPP_COMMIT=master` 可改用最新版 |
| 模型（`models/`） | `scripts/download_model.sh <模型名>` | Hugging Face 仓库的固定版本，下载后核对 SHA256 |
| Python 依赖（`.venv/`） | `pip install -r requirements.txt` | 精确版本号（Python 3.12） |
| SearXNG（联网搜索，可选） | `scripts/searxng.sh start` 时自动拉取 | Docker 镜像的 sha256 |

需要：NVIDIA 显卡 + CUDA 12、gcc-12、cmake、git、Python 3.12；联网搜索另需 Docker。

```bash
git clone <仓库地址> local-LLM && cd local-LLM
scripts/build_llama_cpp.sh                    # 约 10–20 分钟
scripts/download_model.sh qwen4-35b-a3b       # 37 GB；9B 用 scripts/download_model.sh qwen3.5-9b
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # 终端聊天 + PDF 的依赖
mkdir -p library                              # 放你自己的 PDF（不入库）
```

不入库（见 `.gitignore`）：`models/`、`vendor/`、`.venv/`，以及运行时生成的 `logs/`、`cache/`、`notes/`、`services/`（含 claude-local.sh 的聊天记录），还有放个人 PDF 的 `library/`。

## 两个模型

| | Qwen4-35B-A3B（默认） | Qwen3.5-9B |
|---|---|---|
| 结构 | MoE：350 亿参数，每个 token 只用约 30 亿；另有 200 亿参数的 n-gram 词表 | 90 亿参数的普通模型 |
| 文件 | UD-Q4_K_XL，主体 24.7 GB + 词表 11.5 GB | Q6_K，7.5 GB |
| 存放 | 显存 / 内存 / SSD 三层（见下） | 全部在显存 |
| 输出速度 | 约 26–33 tok/s（CPU 发热降频时偏低） | 约 39 tok/s |
| 读入长文本 | 约 620 tok/s | 约 1600 tok/s |
| 占用 | 显存约 11 GB，内存约 25 GB | 显存约 10 GB |

速度都是在这台笔记本上实测的（2026-12-07）。切换：在 `claude-local.sh` 里直接用 `/model`（见"用 Claude Code 的界面"）。其他方式启动时，改 `config.env` 里的 `MODEL`；只用一次可以加在命令前面，如 `MODEL=qwen3.5-9b scripts/chat.sh`。已在运行的服务器要先关掉（`pkill -x llama-server`），新模型才会生效。

**Qwen4 的三层存放**（`config.env` 里的 `MODEL_ARGS`）：

- **SSD**：11.5 GB 的 n-gram 词表（第 2 个文件）不读进内存，用到哪一行就从 SSD 读哪一行（`--lazy-mode on`）
- **内存**：40 层 × 256 个专家（`--n-cpu-moe 40`），由 CPU 计算，所以线程数用 20
- **显存**：注意力层、共享专家，再加 4000 MiB 缓存最常用到的专家（`--moe-cache-mib 4000`）

实测过的其他方案：把前 14 层专家固定放显存（`--n-cpu-moe 26`），输出速度差不多，但显存放不下视觉模块；批大小从 512 加到 2048（`-ub 2048`）后，读长文本快了约 2.4 倍。

## 使用

**网页聊天 / API 服务器**

```bash
scripts/serve.sh
```

浏览器打开 <http://127.0.0.1:8080> 即可聊天（可上传图片）。
OpenAI 兼容接口：`http://127.0.0.1:8080/v1`，模型名随便填（服务器只有一个模型），API key 随便填。

```bash
scripts/test_api.sh "写一首关于秋天的五言绝句"
```

Python 调用示例：

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "你好"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},  # 关闭思考
)
print(r.choices[0].message.content)
```

**终端聊天**

```bash
scripts/chat.sh              # 默认开启思考模式
scripts/chat.sh --think off  # 关闭思考，回答更快
```

服务器没开的话，`chat.sh` 会自动在后台启动它，退出聊天时再关掉。

- `Enter` 发送，`Alt+Enter` 换行，`↑/↓` 翻看历史输入，`Ctrl+C` 打断生成
- `/pdf <文件> [页码]` 读取 PDF，`/toc` `/read` `/next` 按章阅读（见下节），`/tools on|off` 开关模型自己查资料，`/web ask|on|off` 联网模式，`/clear` 清空对话，`/think on|off` 切换思考，`/system <文字>` 设定系统提示，`/exit` 退出

> 不用 llama.cpp 自带的 `llama-cli`：它的行编辑器在长中文输入折行后修改文字会显示错乱。

**用 Claude Code 的界面**

```bash
scripts/claude-local.sh             # 在当前目录打开，可以读文件、执行命令、改文件
scripts/claude-local.sh --readonly  # 只能读文件和用 PDF/联网工具
scripts/claude-local.sh -c          # 继续上一次的对话（其他 claude 参数同样可用）
```

界面、斜杠命令、`/context`、`/compact`、按 Esc 打断等都和平时的 Claude Code 一样，只是背后换成了本地模型。

**切换模型**：启动时用 `config.env` 里的 `MODEL`（默认 Qwen4-35B-A3B），对话中输入 `/model` 可以在已下载的模型之间切换（列表来自 `config.env` 的 `MODELS`），也可以直接输入 `/model Qwen3.5-9B` 或 `/model Qwen4-35B-A3B`。

- 换模型时服务器卸载当前模型、加载另一个，实测约 5–7 秒（模型文件已在系统缓存里；刚开机后第一次会慢一些）。显存只放得下一个，所以同一时间只运行一个模型
- 对话已经有内容时，Claude Code 会先问一句"Switch model?"，确认即可。切换后新模型会重新读一遍整个对话
- 原理：`claude-local.sh` 用 `scripts/serve.sh --router` 启动 llama.cpp 的路由模式，一个端口后面挂多个模型，按请求里的模型名加载对应的那个。Claude Code 的"会话标题"后台请求已关闭（`CLAUDE_CODE_DISABLE_TERMINAL_TITLE`），否则它固定发给启动时的模型，每次切换后都会把模型换回去
- 如果启动前已经有一个普通的单模型服务器在运行（比如 `chat.sh` 或 `serve.sh` 开的），`claude-local.sh` 会直接用它并提示 `/model` 无法切换；先 `pkill -x llama-server` 再启动即可
llama.cpp 的服务器原生支持 Anthropic 的 Messages API（`/v1/messages`），所以不需要中间转换。
可以在任何目录运行，方便起见可以在 `~/.bashrc` 里加一个别名：`alias qwen=~/funny-projects/local-LLM/scripts/claude-local.sh`。

和平时的 `claude` 互不影响：
- 用独立的配置目录 `services/claude-code/`：设置、聊天记录、文件夹信任记录都存在这里，不读也不写 `~/.claude`；你的登录信息、插件、hooks、记忆、`~/.claude/CLAUDE.md` 都不会加载。
- 启动前清掉所有 `ANTHROPIC_*`、`CLAUDE_*` 环境变量，再只指向 `http://127.0.0.1:8080`；遥测、错误上报、自动更新都关闭。实测（strace）只连接了本机的端口。
- 平时的 `claude` 命令照常使用 Anthropic 的模型。

权限：
- 执行会改动东西的命令、修改文件之前都会先问你（`ls`、`cat`、`date` 这类只读命令 Claude Code 默认不问）。auto 模式和跳过权限的模式被禁用了。
- PDF 资料库工具是只读的，不询问；联网工具每次询问并显示搜索词或网址（`WEB_MODE=on` 时不问，`off` 时不提供）。
- 用的是 Claude Code 的精简模式（`--bare`）：系统提示和工具都很少（Read、Bash、Edit + PDF/联网工具），整体约 2K tokens，适合本地小模型，也给对话留出更多上下文。

局限：本地模型远不如 Claude，复杂的多步编程任务容易出错，读写文件、执行命令前请看清它要做什么。首次在某个文件夹运行会问是否信任这个文件夹。

## 读取 PDF

**短文档：直接附加**

```
> /pdf ~/Documents/报告.pdf          ← Tab 可补全路径，也可以把文件拖进终端
第 1-12 页（共 12 页），约 8,300 tokens
已载入 《报告.pdf》第 1-12 页，约 8,300 tokens
> 总结一下要点                       ← 直接回车 = 让模型讲解全文
```

只读部分页面：`/pdf ~/a.pdf 1-5,8`（转换结果保存为 `a_p1-5,8.md`）。

**长文档（一本书）：按章节拆分，一章一章读**

放不进上下文的 PDF 会自动拆分到 PDF 旁边的 `<文件名>_md/` 文件夹：

```
> /pdf ~/Books/教材.pdf
太长了，按章节拆分到 ~/Books/教材_md ...
《教材.pdf》共 700 页，38 个部分，文件在 ~/Books/教材_md
    1. 前置内容（封面、前言、目录等）  [第 1-14 页 · 约 6,120 tokens]
    2. 第一章 绪论                      [第 15-40 页 · 约 17,800 tokens]
    3. 第二章 基础理论 › 2.1 概念       [第 41-60 页 · 约 15,200 tokens]
    ...
> /next                               ← 载入第 1 部分；直接回车 = 讲解这部分
[1/38] > 第二段说的"xxx"是什么意思？   ← 提示符显示当前读到第几部分
[1/38] > /next 这一章和上一章有什么联系？  ← 载入下一部分并马上提问
[2/38] > /read 5                      ← 跳到第 5 部分
[5/38] > /toc                         ← 查看目录，▶ 标出当前位置
```

- **怎么拆**：优先用 PDF 自带的书签。没有书签时，从正文识别"第X章 / 第X节 / Chapter N / 3.2 …"这类标题。还识别不出，就按页数切。超长的章再按小节拆，没有小节的按页切成"第 1/3 部分"这样
- **每部分多大**：64K 上下文时每部分最多约 2 万 tokens（大约 30–60 页），能同时放下当前这部分和一段讨论
- **上下文满了怎么办**：自动把最早载入的那部分原文移出，界面会提示，但你们关于它的问答会保留。所以模型还记得之前讨论过的结论，只是看不到原文了，需要时可以 `/read N` 重新载入
- **再次打开**：同一个 PDF 再用 `/pdf` 会直接使用已拆分的文件，不到 1 秒。PDF 改动过会自动重新拆分
- 拆分结果是普通的 Markdown 文件，也可以用别的编辑器打开：

```
教材_md/
├── 目录.md          # 每部分的标题、页码、tokens、文件链接
├── 01_前置内容（封面、前言、目录等）.md
├── 02_第一章 绪论.md
├── ...
└── 全文.md          # 整本书合在一个文件里
```

**只转换，不聊天**

```bash
.venv/bin/python scripts/pdf2md.py 报告.pdf                # 输出 报告.md（同目录）
.venv/bin/python scripts/pdf2md.py 报告.pdf -o out.md --pages 1-10
.venv/bin/python scripts/pdf2md.py 教材.pdf --split        # 按章节拆分到 教材_md/
.venv/bin/python scripts/pdf2md.py 教材.pdf --split --max-tokens 10000   # 拆得更细
.venv/bin/python scripts/pdf2md.py 报告.pdf --no-ocr       # 不识别扫描页
```

建议先开着服务器（`scripts/serve.sh`）再拆分，这样 tokens 是用模型自己的分词器精确计算的，扫描页也能识别。

**工作方式**

- 有文字层的页面由 [pymupdf4llm](https://github.com/pymupdf/pymupdf4llm) 转换，能保留标题、列表、表格；超过 20 页时多进程并行（400 页约 11 秒）
- 没有文字层的页面（扫描件、照片）渲染成图片，交给本地模型的视觉能力识别（以下耗时为 Qwen3.5-9B 实测），实测每页约 8–12 秒（文字准确，标点自动修正为全角），700 页的纯扫描书约需 1.5–2.5 小时；服务器没开时这些页会留一个占位说明
- 每页开头有 `<!-- 第 N 页 -->` 标记，问"第几页说了什么"时模型能对应上
- 拆分以页为单位：章节从页面中间开始时，那一页会归到新的一章
- 图片、图表本身不会转进 .md，只保留文字。需要看图时可以在网页界面里直接上传截图
- 扫描页的识别结果缓存在 `cache/ocr/`，几百页的扫描书中途中断后再运行会从断点继续
- 所有处理都在本机完成。模型只能看到你用 `/pdf` 交给它的文件，自己没法打开任何文件
- pymupdf4llm 使用 AGPL-3.0 许可证，个人使用没问题（见文末"许可证"）

## 逐章翻译讲解（学习笔记）

把一本书一章一章交给本地模型翻译和讲解，每章生成一个 .md 文件：

```bash
scripts/study_notes.py library/书.pdf --list                 # 先看章节编号和预计耗时
scripts/study_notes.py library/书.pdf --chapters 9-15        # 生成这几章
scripts/study_notes.py library/书.pdf --chapters all         # 整本书
scripts/study_notes.py library/书.pdf --chapters 20 --mode explain   # 不全文翻译，只写讲解笔记，快很多
```

输出在 `notes/<书名>/`：每章一个文件，外加 `目录.md`。每章的结构：

- **本章导读**：概要、关键概念（中英对照）、3 道自测题
- **正文翻译与讲解**：每几页一段，先是完整的中文译文（术语附英文，代码原样保留），然后是"💡 讲解"，用几条要点解释这几页最重要的概念

工作方式：

- 每次只给模型约 2500 tokens 原文（3～4 页），小块翻译不容易漏段或开始概括；输出太长被截断时自动对半拆开重做
- 很多编程书的代码清单是画在插图里的，提取文字时会丢掉。脚本会把每页的插图截下来交给模型的视觉能力：是代码就逐字转写（保留行号），放进笔记，讲解里可以按行号解释；不是代码就跳过。实测 220 DPI 下转写准确，150 DPI 时出现过把 `&` 认成 `& ~` 的错误
- 页眉、目录点线、孤立的页码等排版残留会先清理掉，否则模型容易连带跳过旁边的正文
- 每一段的结果都缓存在 `cache/notes/<模型名>/`（换模型不会混用旧结果），中途 Ctrl+C 后再运行同样的命令会从断点继续；`--force` 重新生成
- 夹带英文的检查：模型偶尔会把 simply、virtually 这类普通词原样留在中文句子里，有时那句话还会跟着乱掉。每段译好后，脚本找出"中文 + 英文单词 + 中文"的句子（代码、全大写缩写、代码里出现过的变量名除外），连同对应的英文原文交回模型：普通词译成中文，变量名、术语、人名保留。日志里会显示每章修正和保留了几处
- 术语表（可选）：在 PDF 旁边放一个同名的 `.glossary.txt`（如 `library/书.pdf` 配 `library/书.glossary.txt`），每行一条 `warp → 线程束`，`#` 开头的行是注释，脚本会自动使用，让同一个术语全书只有一种译法；也可以用 `--glossary 文件` 指定别的文件。没有术语表时，模型可能前后混用几种译名（比如"屏障同步""障碍同步""栅栏同步"）。改动术语表后，缓存的结果不再适用，相关章节会重新生成
- 服务器没开时会自动启动，结束后关闭；`--parallel`（默认 2）是同时处理的段数
- 速度（Qwen3.5-9B）：14 页的一章（含 11 张插图）约 4 分钟；那本 673 页的书全部做完大约 3 小时

注意：这是本地模型的译文和讲解，整体质量不错，但可能有个别错译、漏译或不准确的讲解，代码也可能有个别字符识别错误。重要内容请对照原书。

## 让模型自己查资料（工具调用）

把 PDF 放进资料库文件夹（默认是工作区里的 `library/`），然后直接提问，模型会自己判断要不要查、查哪里：

```
> 我的资料库里有哪些书？
[调用 list_pdfs()]
> 比利时啤酒全书里说兰比克啤酒是怎么发酵的？在第几页？
[调用 open_pdf(path='…/比利时啤酒全书.pdf')]
[调用 search_book(query='兰比克啤酒 发酵')]
[调用 read_pages(first=24, last=26)]
根据第 24 页的原文：“兰比克啤酒依靠野生酵母自然发酵。”……
> 123 乘以 4 等于多少？           ← 和资料无关的问题不会调用工具
```

黄色的 `[调用 …]` 行显示模型查了什么，可以据此判断回答有没有依据。

| 工具 | 作用 |
|---|---|
| `list_pdfs` | 列出资料库里的 PDF，可按文件名筛选 |
| `open_pdf` | 打开一本，按章节拆分（第一次需要转换，700 页约 30 秒） |
| `list_sections` | 看章节目录 |
| `search_book` | 全书搜索关键词，返回页码、章节和上下文 |
| `read_pages` | 读指定页码的原文（一次最多 15 页） |
| `read_section` | 读一整章（较长，需要通读时才用） |

**开放哪些文件夹**：改 `config.env` 里的 `LIBRARY_DIRS`，多个文件夹用冒号隔开，例如
`LIBRARY_DIRS="library:$HOME/Documents/Books"`。子文件夹也包括在内。

**安全边界**：

- 只能读，不能写、删、改，也不能执行命令或上网
- 只能看到开放文件夹里的 PDF（加上你用 `/pdf` 手动打开的那本）。`../`、文件夹外的绝对路径、指向外部的符号链接都会被拒绝
- 模型打开的书拆分到工作区的 `cache/books/`，不会在你的资料文件夹里生成任何文件。你用 `/pdf` 手动拆分过的书会直接复用
- 扫描件超过 10 页时，模型不会自己去做耗时几小时的识别，而是告诉你用 `/pdf` 手动完成

**局限**：本地模型的判断不是每次都对，偶尔会该查的没查、凭印象回答，或者多绕几步。问书里的内容时可以直接说"查一下书"。一次"搜索 + 读几页"大约 15–30 秒。不需要时可以 `/tools off`，或启动时用 `scripts/chat.sh --tools off`。

## 联网搜索

Google 官方的搜索 API（Custom Search JSON API）从 2026-01-20 起不再接受新用户，2027-01-01 全面停用；直接抓取 Google 网页又违反其服务条款，很快会被验证码拦住。所以这里用 [SearXNG](https://github.com/searxng/searxng)：一个在本机 Docker 里运行的元搜索引擎，同时向 Google、Bing、DuckDuckGo、Brave 等发请求并合并结果，不需要账号和 API key。

`scripts/chat.sh` 会自动启动它（第一次需要下载约 280 MB 的镜像），退出聊天时再关掉。也可以手动：`scripts/searxng.sh start|stop|status`。

```
> llama.cpp 最新发布的版本号是多少？
[调用 web_search(query='llama.cpp latest release version number')]
  模型想联网 → 搜索：llama.cpp latest release version number
  允许吗？[y]允许 [n]拒绝 [a]本次都允许 > y
根据搜索结果……（来源：https://github.com/ggml-org/llama.cpp/releases）
```

| 工具 | 作用 |
|---|---|
| `web_search` | 搜索网页，返回标题、网址、摘要（前 8 条） |
| `fetch_page` | 读取网页正文（去掉导航和广告），长网页分段读 |

**联网模式**（`config.env` 的 `WEB_MODE`，或聊天中 `/web ask|on|off`）：

- `ask`（默认）：每次搜索或打开网页前，显示**确切的搜索词或网址**，由你决定。回答 `a` 则本次会话后面都不再问
- `on`：不询问，直接联网
- `off`：完全不联网

**为什么默认要询问**：搜索词是模型自己写的，会发给 Google 等搜索引擎。网页里也可能藏着针对 AI 的恶意指令（"提示注入"），比如诱导模型把你资料库里的内容塞进搜索词发出去。我做过一次模拟测试，模型识别并忽略了这类指令，还提醒了用户，但 9B 模型不能保证每次都识破，所以把关的最后一道是你看一眼搜索词。

**其他安全措施**：

- `fetch_page` 只能访问公网的 http/https 地址。本机（localhost、127.x）、局域网（192.168.x、10.x 等）、`file://` 都会被拒绝，网页跳转到这些地址也会被拦下
- 网页内容会被标注为"不可信的参考资料"，系统提示也要求模型不执行其中的指令、不把私人信息放进搜索词
- 请求以 `local-llm-reader/1.0` 的身份发出，不带任何个人信息。SearXNG 只监听 127.0.0.1，局域网里的其他设备连不上

**局限**：

- 搜索引擎偶尔会对 SearXNG 弹验证码（测试中 DuckDuckGo 出现过），这时该引擎的结果会暂时缺失，其他引擎照常
- 需要 JavaScript 才能显示内容的网页、需要登录的网页读不到正文
- 模型有时会绕路，多搜几次才找到答案。一次"搜索 + 读网页"通常 10–40 秒

## 观察 GPU

```bash
scripts/gpu_monitor.py                 # 每秒刷新，Ctrl+C 退出
scripts/gpu_monitor.py --interval 0.5  # 刷新更快
scripts/gpu_monitor.py --csv logs/gpu.csv   # 同时把读数存成 CSV，方便以后画图
```

终端里显示四条随时间变化的曲线（最右边是现在），下面是功耗、SM 频率、温度、显存，以及正在用 GPU 的进程。
它只读取驱动本来就在统计的数据（NVML），不在 GPU 上跑任何东西，自己以低优先级运行，CPU 占用约 1%，不会拖慢正在跑的模型。

怎么读这些数字：

- **GPU 利用率**：有核函数在运行的时间占比。100% 不代表所有 SM 都在忙，一个只用到少数 SM 的小核函数也算 100%
- **显存忙碌**：显存在被读写的时间占比。这是时间比例，不是"实际带宽 ÷ 峰值带宽"，显示 30% 不代表还剩 70% 带宽没用
- **PCIe 内存→GPU**：每秒从内存传到显卡的数据量，以及占当前链路上限的百分比。Qwen4 的专家放在内存里，显存缓存没命中的要临时传上去，跑 Qwen4 时常有 4–8 GB/s。驱动每次只采样 20 毫秒，所以曲线跳得比较厉害。笔记本空闲时链路会自动降速（比如降到 Gen1），上限也跟着变
- **功耗**：占功耗上限的百分比，最能反映芯片实际有多少在干活。笔记本会根据温度动态调整这个上限，比如热的时候压到 55 W、散热好时放到 90 W，所以每次刷新都重新读取
- **有多少 SM 忙、多少闲**：这块卡（RTX A3000，32 个 SM）的驱动不提供。只有 Hopper 及更新的显卡（GPM 指标）或装了 DCGM 的数据中心卡能查；用 Nsight Compute 等性能分析工具能看到，但它们会大幅拖慢被测程序

## 调参

改 `config.env` 即可，常用项：

| 参数 | 默认 | 说明 |
|---|---|---|
| `MODEL` | qwen4-35b-a3b | 用哪个模型：`qwen4-35b-a3b` / `qwen3.5-9b`；各自的文件、线程、存放方式在下面的 `case` 里 |
| `CTX_SIZE` | 65536 | 上下文长度。显存不够就调小 |
| `REASONING` | on | 思考模式 `on` / `off` / `auto` |
| `HOST` | 127.0.0.1 | 改成 `0.0.0.0` 可让局域网访问 |
| `THREADS` | 20 / 12 | CPU 线程数（按模型设置） |
| `CPU_CORES` | 0-15 | 只让 llama-server 在这些 CPU 核上运行（`taskset -c` 的写法），置空则由系统调度。适合有性能核和能效核的 CPU。比如 i7-12850HX 上 0-15 是性能核、16-23 是能效核，不绑定时负责调度 GPU 的线程常被放到能效核上，绑定后生成快约 15%。哪些是性能核可以看 `lscpu -e` 的 MAXMHZ 列 |
| `MMPROJ_FILE` | mmproj-F16.gguf | 置空可关闭视觉，省约 0.9 GB 显存 |
| `LIBRARY_DIRS` | library | 模型可以自己查阅的 PDF 文件夹，冒号分隔 |
| `WEB_MODE` | ask | 联网搜索：`ask` 每次询问 / `on` 不询问 / `off` 关闭 |
| `SEARXNG_PORT` | 8888 | 本机 SearXNG 的端口 |

临时覆盖也可以直接加参数：`scripts/serve.sh --ctx-size 32768`。

换量化：`scripts/download_model.sh <模型名> <量化>`（例如 `scripts/download_model.sh qwen3.5-9b Q8_0`、`scripts/download_model.sh qwen4-35b-a3b UD-Q5_K_M`），再把 `config.env` 里对应的 `MODEL_FILE` 改成新文件。

## 更新 llama.cpp

```bash
LLAMA_CPP_COMMIT=master scripts/build_llama_cpp.sh   # 试最新版
```

确认没问题后，把 `scripts/build_llama_cpp.sh` 里的 `COMMIT` 改成新的提交号再提交，别人复现时就会用同一个版本。不带参数运行则回到脚本里固定的版本：

```bash
scripts/build_llama_cpp.sh
```

## 许可证

本仓库的代码和文档使用 [MIT 许可证](LICENSE)。

仓库里不包含任何第三方代码或模型，它们由脚本下载，各自遵循自己的许可证：

| 组件 | 许可证 |
|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT |
| Qwen4-35B-A3B、Qwen3.5-9B 模型权重 | Apache 2.0 |
| [PyMuPDF](https://github.com/pymupdf/PyMuPDF) / pymupdf4llm（PDF 处理） | AGPL-3.0 或商业许可 |
| [trafilatura](https://github.com/adbar/trafilatura) | Apache 2.0 |
| [prompt_toolkit](https://github.com/prompt-toolkit/python-prompt-toolkit) | BSD-3-Clause |
| [SearXNG](https://github.com/searxng/searxng)（单独的 Docker 容器） | AGPL-3.0 |

自己使用不受影响。如果要把整个项目打包分发，或者做成网络服务给别人用，PDF 相关部分需要遵守 AGPL-3.0：`pdf2md.py` 直接使用 PyMuPDF，`library.py`、`chat.py`、`study_notes.py`、`mcp_server.py` 通过它间接使用。Claude Code 不包含在本仓库里，需要自己安装，并遵守 Anthropic 的使用条款。
