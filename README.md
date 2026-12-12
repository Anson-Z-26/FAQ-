# 智能问答助手

基于知识库的 RAG 语义检索问答服务，带配套前端界面。

## 它做什么

用户在页面上提问 → 系统从知识库中检索最相关的条目 → 交给大模型生成回答。

生成的回答**严格依据检索到的材料**，材料不足时明确说「无法回答」而不是编造。
界面上会同时展示回答和它的依据（可展开查看命中了哪些知识条目），
方便核对是检索错了还是模型答偏了。

当前知识库为180条，已增加关键词补召回、适用学校校验与歧义追问。
下文40条知识库的效果数字为历史基线；当前流程、参数及复测方式见“180条知识库的检索质量改进”。

## 架构

```
提问 → 向量化
        ├─ 查「问题索引」→ 候选 A（问法匹配，含每条知识的所有问法变体）
        ├─ 查「答案索引」→ 候选 B（内容匹配）
        └─ BM25 关键词 → 补充候选 C（APP名、系统名等）
      按知识条目合并去重 → rerank 精排 → 动态截断 → 大模型生成 → 回答 + 依据
```

整条链路是**串行**的，各阶段耗时（实测，40 条知识 / 164 行问题向量）：

| 阶段 | 耗时 |
|---|---|
| embedding | 约 0.6s |
| 检索 + rerank | 约 1.0s |
| 大模型生成 | 约 1.4s |
| **合计** | **约 3~4s** |

命中为空时会跳过生成（不调模型），响应降到 1s 以内。
多轮追问会多一次「查询改写」调用，约多 0.9s。

## 送进大模型几条：动态截断

不是固定送 `top_k` 条。实际是两道闸门叠加：

```
绝对门槛：rerank_score >= RERANK_SCORE_THRESHOLD (当前默认0.50) → 这条够不够格
相对门槛：rerank_score >= 最佳分 × RERANK_RELATIVE_RATIO  → 和最佳答案差多少
```

**为什么需要相对门槛**：rerank 返回的是**本次请求内的相对分数**（官方明确说明
不可跨请求比较）。只用固定 0.40 并不严谨——在「第 1 名 0.95」的请求里，
0.45 的弱相关条目也会被放进来白占上下文；在「第 1 名 0.50」的请求里又偏严苛。

实测效果（40 条查询，40 条知识）：

| 指标 | 关闭动态截断 | 开启 (ratio=0.6) |
|---|---|---|
| 平均送入条数 | 3.7 条 | **2.2 条**（-41%） |
| 知识部分 token | 481 | **286**（-41%） |
| 用满 `TOP_K` 的查询 | 45% | 10% |
| Top-1 / Recall@5 | 95.1% / 100% | **95.1% / 100%**（不变） |
| 拒答率 | 80% | 80%（不变） |

**召回一点没掉**，因为正确答案 98% 就在 rerank 第 1 名，top-3 已 100%。
裁掉的第 4、5 名（rerank 均分仅 0.466，第 1 名是 0.890）是纯冗余。

`RERANK_RELATIVE_RATIO=0` 可关闭，退化为「过绝对门槛就保留到 `TOP_K`」。
`RERANK_MIN_KEEP` 是保底条数，避免极端情况下把上下文裁空。

> 注意：这个优化**减少的是噪声和 token，不是提升准确率**。想验证「多给材料是否
> 真的更准」需要做 A/B（对比不同 `TOP_K` 下生成的回答质量），目前尚未做。


## 问法变体（aliases）与索引清单

一条知识可以有多个问法变体。**每个变体必须单独成为一个向量**，不能拼成一个字符串：

```json
{"id": "KB001",
 "question": "每学期什么时候选课？在哪个网址选？",
 "aliases": ["什么时候选课", "选课网址是什么", "选课系统在哪进"],
 "answer": "...", "source": "...", "url": "...", "updated": "..."}
```

`question` 与 3 个 alias 会产出 **4 个向量**，都指向 `KB001`。这样做的代价是
**索引行数不再等于知识条数**（40 条知识 → 164 行向量），行号不能当条目下标用。

所以索引旁边必须有一份清单：

```
index/
├── question.index     164 行
├── answer.index        40 行
└── manifest.json      每行属于哪个知识 id + 模型名 + 内容指纹
```

启动时校验清单与当前配置/知识库是否一致（模型、条数、行数、内容指纹），
**不一致就拒绝启动**，而不是带着错位的索引静默返回错误答案。
`STRICT_INDEX_CHECK=false` 可临时降级为告警，但检索结果不可信。

**为什么不能拼接变体**：向量化把整段文本压成一个点。多个语义分散的问法拼在一起
会得到一个「平均值」，跟任何一个具体问法都不像。实测 5 个语义不同的变体
（空调 / 洗澡 / 几人间）拼接后 Top-1 为 **0/5**，比不加变体还差。

## 检索效果（40 条知识 / 164 条用例）

| 类型 | 条数 | Top-1 | Recall@5 | MRR |
|---|---|---|---|---|
| 直问 | 40 | 100% | 100% | 1.000 |
| 别名 | 124 | 93.5% | 100% | 0.968 |
| **合计** | **164** | **95.1%** | **100%** | **0.976** |
| 无关问题拒答 | 10 | 80%（2 条误报） | — | — |

单次检索平均 1.5s（含 rerank），P95 1.7s。

> **这个数字的口径必须说清楚**：别名层的查询取自数据里已有的 alias，
> 而这些 alias 同时也是索引内容，所以指标偏乐观 —— 真实用户会用我们
> 没写进 alias 的说法。更严格的留出法测试见 `tests/eval_aliases.py`，
> 那里 Top-1 只有 79.5%（基线）/ 75.0%（多变体），说明**未覆盖问法仍有明显差距**。
> 两组数字不能混用：前者说明「已覆盖问法能否命中」，后者才是泛化能力。

多轮追问会多一次「查询改写」调用，约多 0.9s。

## 多轮对话

前端会自动带上 `session_id`，追问可以省略主语：

```
用户：宿舍条件怎么样
用户：它有空调吗          ← 系统理解为「宿舍有空调吗」后检索
```

**关键在查询改写。** 检索层只看到「它有空调吗」，离开上文和任何知识都匹配不上
（实测命中 0 条）。所以检索前先用模型结合历史把追问补全成独立问题：

| 追问 | 改写为 | 命中 |
|---|---|---|
| 它有空调吗 | 宿舍有空调吗 | 0 → 2 |
| 它在哪里 | 西安电子科技大学在哪里 | 0 → 5 |
| 那食堂呢 | 食堂怎么样 | 0 → 1 |
| 宿舍条件怎么样（已完整） | 原样返回 | 不变 |

改写有两条硬约束：**已经是完整问题时原样返回**（避免把「学校在哪」改坏），
**只补全指代、不引入上文没有的信息**。界面上会显示「已结合上文理解为：…」，
改写错了用户能立刻发现。

会话使用 `keep_history` 控制：

```bash
# 单轮（默认）：不读也不写历史
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" -d '{"query":"学校在哪"}'

# 多轮：首次不传 session_id，服务端新建并在响应里返回
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"宿舍条件怎么样","keep_history":true}'

# 追问：带上拿到的 session_id
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"它有空调吗","keep_history":true,"session_id":"<上一步返回的>"}'
```

> **会话当前存在内存里**，有两个边界：`uvicorn --workers 2` 时多个进程各存一份，
> 同一会话落到不同 worker 会丢历史；进程重启历史即丢。
> 单进程开发/小规模部署够用，要多 worker 需换 Redis。

**为什么问题和答案分开建索引**

早期做法是把 `question + answer` 拼成一条文本去向量化，有两个问题：

1. **语义稀释**：答案文字会冲淡问题向量的语义。本知识库条目大多以
   「西安电子科技大学」开头，区分度本来就低，再混入答案就更挤在一起。
2. **答案向量被浪费**：用户问法和知识库问法经常对不上（用户问「风景美不美」，
   知识库里写的是「校园环境怎么样」），但答案正文里可能有相关信息。
   把答案单独建索引，这条就能被捞回来。

**为什么需要 rerank**

向量检索是「双塔」结构：问题和文档各自独立编码，编码时互相看不见，
会丢掉细粒度交互信息。rerank 是 cross-encoder，把 query 和候选文档
拼在一起打分，排序远比向量点积准。它的分数还能用来判断「该不该回答」。

**为什么关掉大模型的深度思考**

`deepseek-v4.1-flash` 默认开启思考模式，会先输出一大段思维链。实测：

```
默认思考                约 2.2s，产生 63 个 reasoning token
enable_thinking=false   约 1.6s，0 个 reasoning token
```

RAG 的材料和问题都摆在明面上，不需要多步推理；思维链还按输出 token 计费，
所以默认关闭（`LLM_DISABLE_THINKING=true`）。

## 目录结构

```
├── main.py                 启动入口（uvicorn main:app）
├── build_index.py          建索引：问题、答案各建一个
├── requirements.txt        运行依赖
├── .env.example            配置模板（复制成 .env 后填值）
│
├── api/
│   └── rag_service.py      HTTP 层：/get_answer /ask /health /ui-config + 静态托管
├── service/                业务层（不依赖 web 框架，可单独测试）
│   ├── config.py           配置读取与校验（Settings 为不可变快照）
│   ├── query_policy.py     显式外校校名拦截、上下文不足追问与会话学校范围
│   ├── lexical.py          中文词片段/英文/数字的 BM25 关键词补召回
│   ├── embedding.py        embedding 客户端（自动分批，接口单次上限 10 条）
│   ├── vector_index.py     FAISS 索引封装（内积 + L2 归一化 = 余弦相似度）
│   ├── rerank.py           rerank 抽象 + Noop 实现 + qwen3-rerank 实现
│   ├── llm.py              大模型生成与查询改写（提示词约束 + Noop 实现）
│   ├── session.py          多轮会话存储（内存 + TTL + 轮数上限）
│   └── rag.py              双路召回、合并去重、精排、改写、生成
├── frontend/               零构建纯静态前端（原生 HTML/CSS/JS）
├── db/
│   └── data.json           知识库正文（人工维护）
├── index/                  向量索引（由 build_index.py 生成，不入库）
└── tests/                  验证与评测脚本
```

## 快速开始

```bash
# 1. 安装依赖
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 配置
copy .env.example .env      # 然后填入 DASHSCOPE_API_KEY

# 3. 验证 Key 是否可用
venv\Scripts\python.exe tests\check_api.py

# 4. 建索引（改了知识库后都要重跑）
venv\Scripts\python.exe build_index.py

# 5. 启动
venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

打开 <http://127.0.0.1:8000> 即为界面。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 重定向到界面 `/ui/` |
| GET | `/health` | 服务与索引状态（**索引数不等于知识数时 `ready=false`**） |
| GET | `/ui-config` | 前端启动配置（标题、查询地图地址） |
| POST | `/ask` | **问答主入口**：检索 + 生成回答 + 依据 |
| POST | `/get_answer` | 只做检索，返回拼好的上下文字符串（不调模型） |
| GET | `/docs` | 自动生成的 API 文档 |

`/ask` 的 `generate` 参数可覆盖默认行为：

```bash
# 默认：跟随 LLM_ENABLED（开启则生成回答）
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"学校在哪"}'

# 只检索、不调模型（调试检索效果时用，不产生生成费用）
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"学校在哪","generate":false}'
```

返回结构：

```json
{
  "answer": "学校位于陕西省西安市……",   // 生成的回答
  "generated": true,                    // 是否由大模型生成
  "generation_error": "",               // 生成失败时的原因（此时 answer 退回材料原文）
  "matched": true,                      // 是否检索到内容
  "hit_count": 3,
  "hits": [ { "question": "...", "answer": "...", "score": 0.61, "rerank_score": 0.61 } ]
}
```

## 测试与评测脚本

均在项目根目录执行：

| 脚本 | 作用 | 是否消耗 API 额度 |
|---|---|---|
| `tests/check_api.py` | 验证 API Key 与接口连通性 | 极少（一条请求） |
| `tests/_selftest.py` | 离线全链路自检（假 embedding，含行映射/按条目去重/精排故障拦截） | 不消耗 |
| `tests/test_dedupe.py` | 验证按知识条目去重、不按答案文本误合并 | 不消耗 |
| `tests/test_truncation.py` | 动态截断的 7 个边界（高/低置信、保底、关闭、拒答、top_k 上限） | 不消耗 |
| `tests/check_ui_contract.py` | 检查 HTML/JS/CSS 引用是否对得上 | 不消耗 |
| `tests/eval_retrieval.py` | 检索效果评测（自动生成用例，分层报 Top-1/Recall/拒答） | 消耗 |
| `tests/eval_aliases.py` | 留出法验证 aliases 与拼接方案的真实差异 | 消耗 |
| `tests/analyze_context.py` | 量化送入条数、token 成本、正确答案排名分布 | 消耗 |
| `tests/check_llm.py` | 验证大模型生成链路与拒答行为（需先启动服务） | 消耗 |
| `tests/check_multiturn.py` | 验证多轮指代消解、会话隔离、重置（需先启动服务） | 消耗 |
| `tests/check_ui.py` | 前端与接口联调（需先启动服务） | 消耗 |

`eval_retrieval.py` 的用例**从数据自动生成**，所以知识库怎么改都能直接跑，
不会再出现「用例引用了已删除的问法」这种静默失效。

## 调参须知（重要）

**阈值是按实测分数分布定的，不是通用值。** 换 embedding 模型或大改知识库后，
分数的绝对尺度会变（实测 `text-embedding-v3` 与 `v4` 的尺度就不一样，
互相照搬会全错），必须重新扫：

```
分别测「有效查询的最低分」和「无关查询的最高分」，阈值取两者之间。
若两者重叠，说明该路无法用单一阈值干净分离，只能取舍。
```

`.env` 里有几个独立阈值，它们**不同源，不能混用**：

- `SCORE_THRESHOLD` —— 问题索引的向量相似度
- `ANSWER_SCORE_THRESHOLD` —— 答案索引的向量相似度
- `RERANK_SCORE_THRESHOLD` —— rerank 分数**绝对门槛**（仅在开启 rerank 时生效，
  且它才是「该不该回答」的实际门槛）
- `RERANK_RELATIVE_RATIO` —— rerank 分数**相对门槛**（`>= 最佳分 × ratio`），
  控制「送几条给大模型」，不影响是否回答

还有两个**容量**参数需要注意：

- `RECALL_OVERFETCH`：有问法变体时同一知识占多个索引行，实测取 top_5 平均只拿到
  3.0 个不同条目 —— 不超取的话 40% 的候选位会被同一条知识的变体浪费掉。
- `TOP_K`：dynamic truncation 生效后，实际条数通常远小于它。它只是硬上限。

跑 `tests/eval_retrieval.py` 可以看分层指标与拒答率；
`tests/analyze_context.py` 可以看实际送入条数、token 成本与正确答案排名分布。

## 知识库格式

`db/data.json` 支持两种格式，程序自动识别（`[` 开头按 JSON 数组，否则按 JSONL）：

**JSONL（推荐，一行一条，便于 diff 与追加）**

```jsonl
{"id": "KB001", "category": "选课", "question": "每学期什么时候选课？", "aliases": ["什么时候选课", "选课网址是什么"], "answer": "……", "source": "……", "url": "……", "updated": "2026-10-31"}
{"id": "KB002", "category": "选课", "question": "选课分几轮？", "aliases": ["预选是什么意思"], "answer": "……", "source": "……", "url": "……", "updated": "2026-10-31"}
```

**JSON 数组（旧格式，仍兼容）**

```json
[
  { "id": "d1", "question": "学校在哪", "answer": "西安电子科技大学位于……" }
]
```

字段要求：

| 字段 | 必需 | 说明 |
|---|---|---|
| `id` | **是** | 唯一标识。有问法变体后行号不等于条目下标，必须靠 id 映射 |
| `question` | 是 | 标准问法 |
| `aliases` | 否 | 问法变体数组，每个变体独立向量化 |
| `answer` | 是 | 答案正文 |
| `category` / `source` / `url` / `updated` | 否 | 元数据，不参与向量化，改动不会导致索引过期 |

**`id` 缺失或重复会直接报错**，不会用下标兜底 —— 用下标兜底会得到「看起来正常
但答案是错的」结果，比启动失败更糟。

改完知识库后必须重建索引（`build_index.py`），否则 manifest 的指纹校验会发现
内容已过期并拒绝启动。

## 前端界面与校园工具

访问 `/ui/` 使用校园问答界面。界面采用浅色单栏布局，顶栏集中放置校园服务和新对话入口。
首页居中展示提问引导与快捷问题，进入对话后消息区滚动、输入框固定在底部；手机端自动调整字号与间距。
支持快捷问题、停止等待、失败重试、复制回答、展开原始资料及来源链接。
Markdown 以安全的 DOM 文本节点渲染，不直接插入模型返回的 HTML。
状态栏的“知识库就绪”只表示服务与索引可用，不代表外部模型额度已通过验证。

当前标签页在 `sessionStorage` 中保留最近 40 条消息及草稿；刷新可恢复显示，
“开启新对话”清空当前标签页的记录。后端仍使用内存会话，服务重启后历史上下文不会恢复。
“停止等待”中断浏览器等待，不保证服务端已开始的模型请求停止或免于计费。

课表入口同时支持电脑端和手机端，统一放置在顶栏。调整窗口宽度时不会关闭已打开的课表窗口。
布局按屏幕宽度自适应，登录和本人课表查询统一通过后端认证，不以设备类型或屏幕宽度代替鉴权。
当前接入范围为本科生课表。登录后自动获取学校当前学期和整学期课程，默认定位当前教学周。
用户通过上一周、下一周、周次下拉框和“本周”按钮查看，无需手动填写学年、学期或教学周。
后端通过独立 `requests.Session` 连接学校；已确认真实账号可完成门户登录，课表响应的新版适配仍待本人账号联调，
不能将离线测试通过视为真实课表已经查询成功。课表先通过 `/appShow?appId=4770397878132218` 建立应用会话，
再调用 `wdkb/modules/jshkcb/dqxnxq.do` 获取当前学期、`jshkcb/cxjcs.do` 获取开学日期、
`xskcb/xskcb.do` 获取整学期课程，同时读取未排课和调停课信息。
协议依据原作者的[接口记录](https://legacy.superbart.top/writing/The%20Things%20Behind%20Xidian%20E-Hall.html)
及[近期爬虫实现](https://github.com/HJinTao/Xidian-Crawler/blob/main/python_crawler_core/crawlers/classtable.py)，仅参考课表协议，未引入其登录或验证码自动处理代码。
教学周依据学校开学日期及上海时区计算，课程按学校周次位图过滤；学校提供结束日期时展示完整学期周范围，
未提供结束日期时明确标示周次来自学校课程数据，不猜测学期长度。跨年、未开学、学期结束均单独处理。
未排课在独立区域展示，调停课在受影响周优先提示，原课程列表与调整说明同时保留供核对。
完整数据仅在各自学校会话内缓存 60 秒，刷新按钮强制更新；关闭弹窗清空前端课表，不写浏览器存储或模型上下文。
未知结构、学校错误响应或登录过期会返回错误，不会显示为“暂无课程”。

已直接检查[办事大厅](https://ehall.xidian.edu.cn/new/index.html)的登录跳转，及学校统一认证页面引用的
`login.js`、`encrypt.js`、`ids-sliderCaptcha.js`、`longbow.slidercaptcha.js`。
当前认证使用动态 `execution`、AES-CBC 加密密码及可能触发的滑块验证。
连接器只处理用户实际拖动产生的轨迹，不自动求解验证码，也不执行远端脚本。
拼图通过后直接提交原动态表单，不重复调用验证码检查；失败响应中有新的 `execution` 时沿用新表单。
已有学校 SSO 状态时通过 `userInfo.json` 明确确认登录，不能只因页面缺少密码表单就判定学校改版。
无法识别的登录状态会提供“重新连接学校”按钮，清理本项目持有的旧 Cookie 后新建会话。
学校明确返回的密码错误、账号锁定、密码过期、额外身份验证分别提示，日志只记录表单结构布尔值。
学校 `common-header.js` 还有浏览器设备初始化：前端读取当前浏览器信息并绘制固定 Canvas，
后端按学校的 MD5 拼接协议生成设备标识，调用 `/authserver/bfp/info`，沿用同一个学校 HTTP 会话。
浏览器类型采用本项目的常见 UA 分类，无法识别的设备型号保持未知；不引入或执行学校远端脚本。
原始设备信息和 Canvas 不写入存储或日志，只向学校发送设备标识；标识不是认证凭据，不能替代密码、拼图或学校追加验证。
不复制官网 Cookie、不伪造已信任设备。创建课表会话时先完成登录页和设备初始化，再展示密码表单。
学校跳转到 `reAuthCheck` 时，按公开 `reAuth.js` 协议读取当前核验参数（只解析字面量，不执行脚本）。
已提供密码复核、短信/邮箱等动态码、已绑定认证器口令、学校提示确认界面；由学校指定核验方式，不能由客户端切换或跳过。
验证码只在用户点击时申请，收件账号由学校会话决定，服务器限制重发频率。提示确认仅用于学校明确下发的 type 19，必须手动勾选。
进入课表应用或读取数据时再次出现核验，亦返回待核验状态，前端显示对应的企业微信等验证码入口；不会将其当作普通登录过期反复要求密码。
核验路由识别支持学校的子路由和路径会话参数。应用请求沿用本连接从学校收到的完整落地地址作为 Referer，不复制用户官网浏览器的 Cookie 或 gid 参数。
所有核验均选择“仅本次”，不设可信设备；核验上下文 5 分钟到期，不保留密码或验证码。
扫码、人脸、认证器首次绑定等未适配方式仍需在学校网站处理。核验应答之后必须再次检查门户登录状态，不能直接视为成功。
关闭课表窗口会清空输入，重新打开可恢复尚未到期的待核验步骤。通用错误仍依据当前标题/错误控件分类，不把脚本里的翻译文案当作真实要求。
诊断日志额外包含静态控件名、静态脚本路径、登录路由名称，均不含字段值或 URL 查询参数。

课表接口位于 `/campus/`，与问答历史无关：

| 接口 | 用途 |
|---|---|
| `POST /campus/session` | 创建独立连接或恢复加密保存的学校会话，设置 HttpOnly Cookie |
| `POST /campus/login` | 接收 `student_id`、`password`，登录学校或返回需要验证 |
| `GET /campus/captcha`、`POST /campus/captcha/verify` | 获取学校图片、提交用户手动拖动轨迹 |
| `POST /campus/reauth/send-code`、`POST /campus/reauth/verify` | 用户主动申请验证码、提交当前学校后续核验 |
| `GET /campus/schedule` | 自动读取当前学期日历、整学期本人课程、未排课及调停课；`?refresh=1` 强制更新 |
| `GET /campus/status`、`POST /campus/logout` | 检查连接状态、清除本项目持有的学校会话 |

这些请求均要求同源访问并带 `X-Campus-Client: mobile-web`。登录错误不回显密码；
登录尝试有限流；学校跳转限定为 HTTPS 的 `ids.xidian.edu.cn`、`ehall.xidian.edu.cn`。
Cookie 使用 `HttpOnly`、`SameSite=Strict`，HTTPS 部署时同时使用 `Secure`；所有接口禁用响应缓存。
默认仅允许本机回环地址用 HTTP 调试。若明确接受学号、密码和验证码在浏览器到本项目服务器之间未加密传输，可设置 `CAMPUS_ALLOW_HTTP=true`，允许局域网或公网 HTTP 使用课表；前端会显示提示。学校连接器访问学校仍使用 HTTPS。
前端不把学号密码、学校 Cookie 或课程写入浏览器存储；关闭窗口清空账号密码字段。
退出清除本项目持有的连接及其持久化记录，不会强制退出用户在其他浏览器中的学校账号。
默认 `CAMPUS_SESSION_PERSIST=true`、`CAMPUS_SESSION_DAYS=7`：完成验证后最多保留 7 天，可配置 1 至 30 天。
学校 Cookie、当前浏览器 UA 和设备标识加密保存在 `.runtime/campus-sessions.sqlite3`，本项目会话令牌仅存其 SHA-256 摘要。
Windows 使用当前用户的 DPAPI 加密，不生成明文密钥文件；其他操作系统必须设置稳定的 Fernet 密钥 `CAMPUS_SESSION_KEY`，否则拒绝启用持久化。
数据库及日志不保存密码、验证码、待验证页面或课表；未完成登录的连接仍只保留 15 分钟，追加核验仍为 5 分钟，不跨重启恢复。
项目重启后，先用保存的学校会话向学校确认登录状态，确认有效才恢复连接；学校过期或追加验证时仍按学校要求处理，不自动延长学校有效期。
7 天为固定上限，刷新或重启不滚动延长。关闭持久化配置可回到 15 分钟内存会话；公共设备应主动退出学校连接。
后台每 30 秒清理过期会话。当前仍要求单 worker，SQLite 仅用于跨重启恢复，不支持多 worker 同时共享会话。

离线边界测试：`venv\Scripts\python.exe tests\test_campus.py`。
持久化回归：`venv\Scripts\python.exe -m unittest discover -s tests -p test_campus_storage.py`（包含 Windows DPAPI 实测、跨重启恢复和退出撤销）。
`ChatLLM` 仍仅处理文本回复，尚未实现工具声明和 `tool_calls` 执行循环。
课表先通过专用页面和受控后端函数查询；后续接入模型时只能使用当前已认证用户的上下文。

接入课表等个人校园服务时，建议在后端增加独立工具层：

1. **学校网站连接器**：用户在电脑端或手机端提交学号和教务密码，后端使用独立 HTTP 会话
   登录学校网站并读取本人课表。需要先确认实际登录网址、统一认证跳转、验证码以及校园网/VPN要求；
   登录字段和加密流程已依据学校公开页面实现；课表响应仍需真实账号验证适配。
   登录凭据仅用于登录请求，成功或失败后均不持久化密码；后续查询使用服务端短期登录会话。
   用户之间隔离学校 Cookie，退出或会话过期时清理。自有浏览器会话使用随机标识和
   `HttpOnly` Cookie；部署时使用 HTTPS、请求来源校验和登录限流，避免把密码写入日志或问答历史。
   课表解析须确认学期开始日期、教学周/单双周规则、节次时间和调课方式。
2. **只读工具契约**：先提供 `get_my_schedule(start_date, end_date)` 和 `get_next_class()`。
   参数用 Pydantic 校验并限制查询区间；用户身份取自后端已认证会话，不让模型传学号决定查询对象。
   当前 `session_id` 只是问答会话 ID，不能用作账号认证。
3. **受控执行**：按白名单注册工具，校验参数、权限、超时和调用次数；执行后返回结构化结果，
   再由模型解释。结果包含 `course`、`start_at`、`end_at`、`location`、`teacher`、
   `source`、`updated_at`，时区使用 `Asia/Shanghai`。
4. **问答分流**：校园规章继续走现有 RAG，个人课表走工具；未登录、未导入、数据过期和当天无课
   分别返回明确状态，不能把接口失败解释为“今天没课”。页面需展示数据来源和更新时间。

完整调用流程为：声明工具 → 模型返回 `tool_calls` → 服务端执行 → 回传 `role: tool` 消息 →
模型生成回答，参考[官方 Function Calling 文档](https://platform.qianwenai.com/docs/developer-guides/tool-calling/function-calling)。
应单独验证当前模型及网关是否支持该协议，也可先用后端显式路由实现课表查询。
现阶段直接注册 Python 函数即可，多个应用需要复用时再考虑封装 MCP 服务。
教务密码、访问令牌和个人课表不应写入公共知识库、前端代码或模型提示词。

## 后续计划

- [ ] 回答流式输出（当前是拿到完整回答后一次性输出，生成阶段约 1.4s 期间无反馈）
- [ ] 会话持久化（当前内存存储，重启即丢，多 worker 不通用；可换 Redis）
- [ ] 知识库接入数据库（当前是文件；换库后仍需 manifest 保证行号与条目映射）
- [ ] 增量重建索引（manifest 已存内容指纹，可只重建改动过的条目）

## 已知限制

### 180 条知识库的检索质量改进

当前召回流程为问题向量、答案向量与 BM25 混合召回，按知识 ID 去重后统一精排。
默认 `RECALL_K=20`，额外补充最多 `LEXICAL_CANDIDATES=4` 个关键词独有候选（最多24条），不挤占原向量候选；
BM25 分数不与向量余弦分数直接混算。`LEXICAL_ENABLED=false` 可关闭关键词补召回。
精排材料包含标准问题、已收录的完整问法和答案（`RERANK_INCLUDE_ALIASES` 控制），
需上下文才能理解的别名不参与 BM25 和精排文本。

`QUERY_POLICY_ENABLED=true` 时，明确问其他学校的请求在检索前返回范围说明；
“哪个用于排名”“会被记过吗”等缺少背景的问题先追问，有历史则先补全问题。
会话沿用最近一次用户明确指定的学校，用户明确说“西电”或开始新对话后可切回本校。
`KNOWLEDGE_SCHOOL` 和逗号分隔的 `SCHOOL_ALIASES` 应配套设置。
校名规则识别常见简称及形如“某某大学”的显式名称，不能代替完整的机构识别；
校区、年级、年份等细节仍需材料与生成模型核对，不对未知范围作确定保证。

上述规则同时用于 `/ask` 的生成/只检索模式及 `/get_answer`。
`/ask` 增加 `decision_reason` 和 `clarification_required`，追问或范围提示的
`matched=false`、`generated=false`，前端展示服务端的具体说明。
生成材料附上学校和来源，并要求区分总量、单次操作限制以及未核实规则。

默认精排绝对门槛调整为 `0.50`，相对比例保留 `0.60`。
提高门槛可能减少误命中并损失召回，扩大候选会增加精排输入与开销，应在自己的测试集复测。
已存在的 `.env` 会覆盖默认值；升级时应同步相关参数，密钥不用修改。

```powershell
# 离线边界与接口回归，不消耗 API 额度
venv\Scripts\python.exe tests\test_query_quality.py

# 完整检索评测，真实调用 API，可能消耗额度；结果缓存于被 Git 忽略的目录
venv\Scripts\python.exe tests\eval_quality.py

# 复用已缓存的新问法向量，只对比候选召回，不调用 API
venv\Scripts\python.exe tests\eval_candidates.py
```

`FAQ_EVAL_OUTPUT` 可指定独立结果目录，`FAQ_EVAL_WORKERS` 控制并发（默认 4）。
同一配置重跑时只补测缺失或失败项；变更配置、数据或测试用例请使用新目录。
已有结果也绑定业务代码指纹，业务代码变更后应使用新目录，避免复用旧排序结果。
`FAQ_EVAL_OFFLINE=1` 仅汇总已有结果。401/403 会停止批量请求，失败与未测样本
分别列出，不将 API 故障当作正确拒答，也不把部分结果宣称为全量准确率。
测试中的已收录问法与留出问法复用其现有 embedding，不能用记录的精排耗时代替在线总耗时。
正式接口遇到精排模型401/403（权限或额度不足）返回502并说明服务不可用，
权限、额度、超时、网络故障及无效的精排响应均停止本次回答并返回 502，不将未验证的候选交给模型生成答案。显式设置 `RERANK_ENABLED=false` 时仍可使用原有无精排模式。

### 公网问答限制与课表授权恢复

`/ask` 与 `/get_answer` 的问题最多 1000 字，JSON 请求体最多 32 KiB（包含分块传输）。
两个接口共用每 IP 频率限制，默认 `QA_RATE_LIMIT=20` 次 / `QA_RATE_WINDOW_SECONDS=60` 秒；
全局最多 `QA_MAX_CONCURRENT=4` 个正在执行的问答。超频返回 429，并发已满返回 503，响应带 `Retry-After`。
取消浏览器等待后，后台模型调用完成前仍占用并发名额；被拒请求不会创建或重置聊天会话。
限制由单进程维护，适用于当前单 worker 部署；不能通过新增 worker 保持同一全局计数。
使用反向代理时只信任指定代理的转发头；公网直连保持 `FORWARDED_ALLOW_IPS=127.0.0.1`。

课表应用返回 401/403 时，先确认学校门户登录是否仍有效，再重新进入课表应用恢复一次授权。
门户已过期则要求重新登录；追加身份验证则返回学校验证步骤；再次拒绝授权则明确报告课表应用不可用。
恢复不会重发密码、自动申请验证码或缓存失败结果。学校持续拒绝时仍需检查官网课表应用。

- **端到端延迟约 3~4 秒**：embedding、rerank、生成是串行三次网络请求。
  多轮追问再加一次改写调用（约 +0.9s）。
  「检索 + rerank」约 1.0s。想压延迟可以调小 `RECALL_K` 与 `RECALL_OVERFETCH`，
  但要重新跑评测确认召回没掉。
- **别名层指标偏乐观**：`eval_retrieval.py` 用已有 alias 当查询，而这些 alias
  同时也在索引里。留出法（`eval_aliases.py`）显示 Top-1 只有 79.5%，
  说明**未覆盖问法仍有明显差距**，不要拿 95.1% 当泛化能力。
- **同分类条目互相抢位**：8 条同类知识的向量高度邻近，别名会让候选池更拥挤。
  实测 8 条别名 Top-1 失败全部是「同分类相邻条目排到了第一」，
  靠 rerank 部分修正（也带来 2 条误报）。
- **rerank 是双刃剑**：它把拒答率从 30% 提到 80%，但让别名 Top-1 从 100% 降到
  93.5%。这是当前配置的取舍，换数据后要重新权衡 `RERANK_SCORE_THRESHOLD`。
- **多轮会话存在内存里**：`uvicorn --workers N`（N>1）时同一会话落到不同
  worker 会丢历史；重启即丢。
- 大模型可能仍会轻微改写措辞（如把「西安电子科技大学」简称成「学校」），
  提示词已要求只用材料内容，但不能保证 100% 逐字忠实。
- 查询改写依赖模型判断，偶有把完整问题误改的可能；界面上会显示改写了什么，
  便于用户发现。
- 前端未做应用级鉴权；公网直连时，任何知道地址的人都可以使用问答功能。按使用场景决定是否增加访问控制。

## Docker 部署与后续更新

适用 Linux 服务器，需 Docker Engine 和 Compose v2。默认前端和 API 在一个容器中运行；使用单 worker，保留现有内存问答与学校连接的隔离行为。
构建上下文采用白名单：不包含 `.env`、本机学校连接、虚拟环境、SSH 文件或评测输出。模型配置由服务器 `.env` 在运行时注入。

### 首次部署

将源代码、`compose.yaml`、`Dockerfile`、`deploy/`、`db/`、`index/` 同步到服务器固定目录（如 `/srv/campus-assistant`）。
服务器创建 `.env` 并填写模型配置，可参考 `.env.example`；不要把本机 `.runtime` 复制过去。
启动使用现成向量索引，不会自动调用模型重建知识库。

```bash
cd /srv/campus-assistant
cp .env.example .env  # 仅首次执行，随后填写配置并限制文件权限
chmod 600 .env
docker compose config --quiet
docker compose up -d --build app
docker compose ps
curl -fsS http://127.0.0.1:8000/health
docker compose logs --tail=100 app
```

后端仅绑定服务器 `127.0.0.1:8000`。如已有 Nginx/网关，转发 HTTPS 至此端口，保持 Host 并设置 `X-Forwarded-Proto`。
公网 IP + 端口直连时，可设置 `APP_BIND_HOST=0.0.0.0`，同时设置 `FORWARDED_ALLOW_IPS=127.0.0.1`，避免公网客户端伪造 HTTPS 代理头。
学校登录接口默认要求 HTTPS。若需暂时通过服务器 IP 的 HTTP 地址登录，设置 `CAMPUS_ALLOW_HTTP=true` 并重建容器；建议后续配置 HTTPS 后关闭该开关。

没有现成代理时，可选用附带的 Caddy HTTPS 入口。域名需先解析到服务器，80/443 端口需可访问且未被其他服务占用。
按 `deploy/docker.env.example` 在服务器 `.env` 添加域名、访问用户名与密码哈希；使用交互命令生成哈希，不把明文密码写入命令历史：

```bash
docker run --rm -it caddy:2-alpine caddy hash-password
# 在 .env 设置 APP_DOMAIN、APP_AUTH_USER、APP_AUTH_HASH（哈希以单引号包裹）
docker compose --profile https up -d --build
```

登录学校之前先通过网站的访问密码，学校凭据仍只用于学校认证。Caddy 不记录请求正文。

### 更新与回退

| 修改内容 | 更新方式 |
|---|---|
| 前端、后端代码或 Python 依赖 | 同步修改后执行 `docker compose up -d --build app` |
| 模型 Key、地址、阈值等 `.env` 配置 | `docker compose up -d --force-recreate app`，无需重新构建镜像 |
| 知识库与向量索引 | 同步匹配的 `db/data.json` 和 `index/` 后执行 `docker compose restart app` |
| 已保存的学校连接 | 保存在 `campus_runtime` 命名卷，正常重建容器会保留 |

可在更新前执行 `docker image tag campus-assistant:local campus-assistant:previous` 保存旧镜像。
需要回退时执行 `APP_IMAGE_TAG=previous docker compose up -d --no-build app`；若变更过持久化数据结构，还需使用兼容的数据备份。
代码更新会短暂中断请求，问答内存历史会清空；已加密保存的有效学校连接可以恢复，学校要求追加验证时仍必须验证。

容器在 Linux 上首次启动时在持久卷中生成会话密钥（权限 600），后续重建复用该密钥。
也可通过服务器环境设置固定的 `CAMPUS_SESSION_KEY`。备份时应同时保留会话数据库与密钥，以及服务器 `.env`、知识库和索引。
Windows DPAPI 会话不能直接迁移为 Linux 会话，首次迁移后需要重新登录一次。
`docker compose down` 保留命名卷；不要执行 `docker compose down -v`，该命令会删除登录会话和 HTTPS 证书等持久数据。

### 当前 aliyun 部署

当前项目独立放在 `/opt/campus-assistant-qa`，Compose 项目名为 `campus-assistant-qa`，后端监听服务器 `0.0.0.0:18000`，公网地址为 `http://8.137.105.12:18000/ui/`。阿里云安全组放行 TCP 18000 后即可从外网访问。
服务器原有 80、8080 服务及其配置未修改，本项目的 Caddy profile 未启用。
服务器 `.env` 已设置 `PYTHON_IMAGE=public.ecr.aws/docker/library/python:3.11-slim`，用于避开该服务器连接 Docker Hub 超时的问题；没有修改 Docker 全局镜像配置。

容器使用 `restart: unless-stopped`，服务器 Docker 服务已设置开机启动。健康状态可通过 `ssh aliyun 'cd /opt/campus-assistant-qa && docker compose ps'` 检查。
当前服务器设置 `CAMPUS_ALLOW_HTTP=true`，公网 HTTP 可以使用问答与课表；学校账号和验证码在浏览器到服务器之间未加密。服务器的 `EMBEDDING_URL` 使用官方兼容接口地址，避免旧地址返回 404。

后续只需同步本项目改动到上述目录，再执行（保留服务器 `.env`、命名卷及密钥）：

```bash
ssh aliyun
cd /opt/campus-assistant-qa
docker compose up -d --build app
```
