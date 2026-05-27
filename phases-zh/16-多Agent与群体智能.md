# 16-multi-agent-and-swarms/01-why-multi-agent

# Why Multi-Agent?（为何需要多智能体？）

> 一个智能体会撞墙。明智的做法不是造一个更大的智能体，而是用更多的智能体。

**类型:** 学习
**语言:** TypeScript
**前置要求:** 阶段 14（智能体工程）
**时间:** ~60 分钟

## 学习目标

- 识别单智能体的瓶颈（上下文溢出、专业混杂、顺序阻塞），并判断何时拆分为多智能体是正确的选择
- 比较编排模式（管道、并行扇出、监督器、层级结构），并为给定任务结构选择合适的方式
- 设计一个具有清晰角色边界、共享状态和通信契约的多智能体系统
- 分析多智能体复杂性（延迟、成本、调试难度）与单智能体简洁性之间的权衡

## 问题背景

你在阶段 14 中构建了一个单智能体。它能工作。它可以读取文件、运行命令、调用 API 并对结果进行推理。然后你把它指向一个真实的代码库：200 个文件、三种语言、依赖基础设施的测试，以及一个需要在编写代码前研究外部 API 的需求。

这个智能体卡住了。不是因为 LLM 笨，而是因为任务超出了单个智能体循环的处理能力。上下文窗口被文件内容填满。智能体忘记了 40 次工具调用前读取的内容。它试图同时扮演研究员、编码员和审查员，结果三项工作都做得很差。

这就是单智能体的天花板。每当任务需要以下条件时，你就会遇到它：

- **超出单窗口容量的上下文** — 读取 50 个文件会超出 20 万 token
- **不同阶段需要不同的专业知识** — 研究需要的提示词与代码生成不同
- **可以并行完成的工作** — 为什么顺序读取三个文件，而不是同时读取？

## 核心概念

### 单智能体的天花板

一个单智能体就是一个循环、一个上下文窗口、一条系统提示词。想象一下：

```
┌─────────────────────────────────────────┐
│            单智能体                      │
│                                         │
│  ┌───────────────────────────────────┐  │
│  │          上下文窗口               │  │
│  │                                   │  │
│  │  研究笔记                         │  │
│  │  + 代码文件                       │  │
│  │  + 测试输出                       │  │
│  │  + 审查反馈                       │  │
│  │  + API 文档                       │  │
│  │  + ...                            │  │
│  │                                   │  │
│  │  ██████████████████████ 已满 ███  │  │
│  └───────────────────────────────────┘  │
│                                         │
│  一条系统提示词试图涵盖                   │
│  研究 + 编码 + 审查 + 测试              │
│                                         │
│  结果：每项都表现平平                   │
└─────────────────────────────────────────┘
```

三件事会出问题：

1. **上下文饱和** — 工具结果不断堆积。到第 30 轮时，智能体已经消耗了 15 万 token 的文件内容、命令输出和前置推理。第 5 轮的关键细节丢失了。

2. **角色混淆** — 一条写着"你是研究员、编码员、审查员和测试员"的系统提示词会产生一个半研究、半编码、永远完不成审查的智能体。

3. **顺序瓶颈** — 智能体先读文件 A，再读文件 B，再读文件 C。三次串行的 LLM 调用。三次串行的工具执行。没有并行。

### 多智能体解决方案

拆分工作。给每个智能体一个任务、一个上下文窗口和一条针对该任务调优的系统提示词：

```
┌──────────────────────────────────────────────────────────┐
│                      编排器                              │
│                                                          │
│  "构建一个用户管理 REST API"                             │
│                                                          │
│         ┌──────────┬──────────┬──────────┐               │
│         │          │          │          │               │
│         ▼          ▼          ▼          ▼               │
│   ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│   │ 研究员   │ │ 编码员   │ │ 审查员   │ │ 测试员   │  │
│   │          │ │          │ │          │ │          │  │
│   │ 读取文档 │ │ 编写代码 │ │ 检查代码 │ │ 运行测试 │  │
│   │ 查找模式 │ │ 基于研究 │ │ 质量、   │ │ 报告结果 │  │
│   │          │ │ + 规格   │ │ 寻找缺陷 │ │          │  │
│   └─────┬────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘  │
│         │           │            │             │         │
│         └───────────┴────────────┴─────────────┘         │
│                          │                               │
│                     合并结果                             │
└──────────────────────────────────────────────────────────┘
```

每个智能体拥有：
- 一条专注的系统提示词（"你是一个代码审查员。你唯一的工作是发现缺陷。"）
- 自己的上下文窗口（不被其他智能体的工作污染）
- 清晰的输入/输出契约（接收研究笔记，输出代码）

### 实际应用中的系统

**Claude Code 子智能体** — 当 Claude Code 使用 `Task` 生成子智能体时，它会创建一个具有限定任务范围的子智能体。父智能体保持其上下文的清洁。子智能体执行专注的工作并返回摘要。

**Devin** — 运行一个规划智能体、一个编码智能体和一个浏览器智能体。规划器将工作分解为步骤。编码员编写代码。浏览器研究文档。每个都有独立的上下文。

**多智能体编码团队（SWE-bench）** — SWE-bench 上表现最好的系统使用一个研究员读取代码库、一个规划器设计修复方案和一个编码员实现它。单智能体系统的得分较低。

**ChatGPT Deep Research** — 并行生成多个搜索智能体，每个探索不同的角度，然后综合结果。

### 频谱

多智能体不是二元的。它是一个频谱：

```
简单 ──────────────────────────────────────────── 复杂

 单智能体     子智能体       管道          团队         群
                                                   (Swarm)

 ┌───┐       ┌───┐        ┌───┐───┐    ┌───┐───┐    ┌─┐┌─┐┌─┐
 │ A │       │ A │        │ A │ B │    │ A │ B │    │ ││ ││ │
 └───┘       └─┬─┘        └───┘─┬─┘    └─┬─┘─┬─┘    └┬┘└┬┘└┬┘
               │                │        │   │       ┌┴──┴──┴┐
             ┌─┴─┐          ┌───┘───┐    │   │       │ 共享  │
             │ a │          │ C │ D │  ┌─┴───┴─┐    │ 状态  │
             └───┘          └───┘───┘  │ 消息   │    └───────┘
                                        │ 总线   │
 1个循环     父智能体 +     按阶段        │       │    N 个对等体，
 1个上下文   子任务         依次执行      └───────┘    涌现行为
                                         明确的角色
```

**单智能体** — 一个循环、一条提示词。适用于简单任务。

**子智能体** — 父智能体为聚焦的子任务生成子智能体。父智能体维护计划。子智能体报告结果。这就是 Claude Code 的做法。

**管道** — 智能体按顺序执行。智能体 A 的输出成为智能体 B 的输入。适用于分阶段的工作流：研究 -> 编码 -> 审查 -> 测试。

**团队** — 智能体通过共享消息总线并行运行。每个有一个角色。编排器进行协调。适用于同时需要不同技能的场景。

**群（Swarm）** — 许多相同或近似的智能体共享状态。没有固定的编排器。智能体从队列中领取工作。适用于高吞吐量的并行任务。

### 四种多智能体模式

#### 模式 1：管道

```
输入 ──▶ 智能体 A ──▶ 智能体 B ──▶ 智能体 C ──▶ 输出
          （研究）      （编码）      （审查）
```

每个智能体转换数据并向前传递。易于推理。一个阶段失败会阻塞后续阶段。

#### 模式 2：扇出 / 扇入

```
                ┌──▶ 智能体 A ──┐
                │              │
输入 ──▶ 拆分 ├──▶ 智能体 B ──├──▶ 合并 ──▶ 输出
                │              │
                └──▶ 智能体 C ──┘
```

将工作拆分到并行智能体，然后合并结果。适用于可以分解为独立子任务的任务。

#### 模式 3：编排器-工作者

```
                    ┌──────────┐
                    │ 编排器   │
                    └──┬───┬───┘
                  任务 │   │ 任务
                 ┌─────┘   └─────┐
                 ▼               ▼
           ┌──────────┐   ┌──────────┐
           │ 工作者 A │   │ 工作者 B │
           └──────────┘   └──────────┘
```

一个智能编排器决定做什么，委派给工作者，并综合结果。编排器本身是一个拥有生成工作者工具的智能体。

#### 模式 4：对等群（Peer Swarm）

```
         ┌───┐ ◄──── 消息 ────▶ ┌───┐
         │ A │                  │ B │
         └─┬─┘                  └─┬─┘
           │                      │
      消息 │    ┌───────────┐     │ 消息
           └───▶│  共享状态  │◄────┘
                │  / 队列    │
           ┌───▶│           │◄────┐
           │    └───────────┘     │
      消息 │                      │ 消息
         ┌─┴─┐                  ┌─┴─┐
         │ C │ ◄──── 消息 ────▶ │ D │
         └───┘                  └───┘
```

没有中央编排器。智能体之间点对点通信。决策从交互中涌现。更难调试，但可扩展到更多智能体。

### 何时不使用多智能体

多智能体增加了复杂性。智能体之间的每条消息都可能是故障点。调试从"阅读一次对话"变成了"追踪跨越五个智能体的消息"。

**在以下情况下保持单智能体：**
- 任务适合一个上下文窗口（工作数据约 10 万 token 以下）
- 不同阶段不需要不同的系统提示词
- 顺序执行已经足够快
- 任务足够简单，拆分带来的开销超过价值

**复杂性成本：**
- 每个智能体边界都是一个有损压缩步骤：智能体 A 的完整上下文被总结为一条消息传递给智能体 B
- 协调逻辑（谁做什么、何时做、按什么顺序）本身就是一个错误源
- 延迟增加：N 个智能体意味着至少 N 次串行 LLM 调用，如果需要来回沟通则更多
- 成本倍增：每个智能体独立消耗 token

经验法则：如果任务需要少于 20 次工具调用且适合 10 万 token，保持单智能体。

## 动手实践

### 步骤 1：超载的单智能体

这是一个试图做所有事情的单一智能体。它拥有一条庞大的系统提示词和一个同时保存研究、代码和审查的上下文窗口：

```typescript
// 定义智能体结果类型
type AgentResult = {
  content: string;      // 内容
  tokensUsed: number;   // 使用的 token 数
  toolCalls: number;    // 工具调用次数
};

// 单智能体方法：一个智能体负责所有工作
async function singleAgentApproach(task: string): Promise<AgentResult> {
  // 一条系统提示词试图覆盖所有角色
  const systemPrompt = `You are a full-stack developer. You must:
1. Research the requirements
2. Write the code
3. Review the code for bugs
4. Write tests
Do ALL of these in a single conversation.`;  // 在一个对话中完成所有工作

  const contextWindow: string[] = [];  // 上下文窗口数组
  let totalTokens = 0;                 // 总 token 数
  let totalToolCalls = 0;             // 总工具调用次数

  // 第一步：研究
  const research = await fakeLLMCall(systemPrompt, `Research: ${task}`);
  contextWindow.push(research.output);  // 研究结果追加到上下文
  totalTokens += research.tokens;
  totalToolCalls += research.calls;

  // 第二步：编码，上下文已经包含了研究结果
  const code = await fakeLLMCall(
    systemPrompt,
    `Given this research:\n${contextWindow.join("\n")}\n\nNow write code for: ${task}`
  );
  contextWindow.push(code.output);
  totalTokens += code.tokens;
  totalToolCalls += code.calls;

  // 第三步：审查，上下文包含了研究和代码
  const review = await fakeLLMCall(
    systemPrompt,
    `Given all previous context:\n${contextWindow.join("\n")}\n\nReview the code.`
  );
  contextWindow.push(review.output);
  totalTokens += review.tokens;
  totalToolCalls += review.calls;

  return {
    content: contextWindow.join("\n---\n"),  // 合并所有内容
    tokensUsed: totalTokens,
    toolCalls: totalToolCalls,
  };
}
```

这种方法的问题：
- 上下文窗口随着每个阶段增长。到审查步骤时，它已经包含了研究笔记、代码和之前的推理。
- 系统提示词是通用的。无法为每个阶段调优。
- 没有任何操作并行运行。

### 步骤 2：专业智能体

现在进行拆分。每个智能体得到一个任务：

```typescript
// 定义专业智能体类型
type SpecialistAgent = {
  name: string;                              // 名称
  systemPrompt: string;                      // 系统提示词
  run: (input: string) => Promise<AgentResult>;  // 运行函数
};

// 创建专业智能体的工厂函数
function createSpecialist(name: string, systemPrompt: string): SpecialistAgent {
  return {
    name,
    systemPrompt,
    run: async (input: string) => {
      const result = await fakeLLMCall(systemPrompt, input);
      return {
        content: result.output,
        tokensUsed: result.tokens,
        toolCalls: result.calls,
      };
    },
  };
}

// 创建研究员智能体
const researcher = createSpecialist(
  "researcher",
  "You are a technical researcher. Read documentation, find patterns, and summarize findings. Output only the facts needed for implementation."
  // 你是技术研究员。阅读文档、查找模式、总结发现。只输出实现所需的事实。
);

// 创建编码员智能体
const coder = createSpecialist(
  "coder",
  "You are a senior TypeScript developer. Given requirements and research notes, write clean, tested code. Nothing else."
  // 你是资深 TypeScript 开发者。根据需求和研究笔记，编写干净、经过测试的代码。不做其他事情。
);

// 创建审查员智能体
const reviewer = createSpecialist(
  "reviewer",
  "You are a code reviewer. Find bugs, security issues, and logic errors. Be specific. Cite line numbers."
  // 你是代码审查员。发现缺陷、安全问题和逻辑错误。要具体。引用行号。
);
```

每个专业智能体都有一条专注的提示词。每个都获得一个干净的上下文窗口，只包含它需要的输入。

### 步骤 3：通过消息进行协调

使用显式的消息传递将专业智能体连接起来：

```typescript
// 定义智能体消息类型
type AgentMessage = {
  from: string;       // 发送者
  to: string;         // 接收者
  content: string;    // 内容
  timestamp: number;  // 时间戳
};

// 多智能体方法：通过消息传递协调专业智能体
async function multiAgentApproach(task: string): Promise<AgentResult> {
  const messages: AgentMessage[] = [];  // 消息数组
  let totalTokens = 0;
  let totalToolCalls = 0;

  // 研究员执行研究任务
  const researchResult = await researcher.run(task);
  messages.push({
    from: "researcher",  // 来自研究员
    to: "coder",         // 发送给编码员
    content: researchResult.content,
    timestamp: Date.now(),
  });
  totalTokens += researchResult.tokensUsed;
  totalToolCalls += researchResult.toolCalls;

  // 过滤出给编码员的消息作为输入
  const coderInput = messages
    .filter((m) => m.to === "coder")
    .map((m) => `[From ${m.from}]: ${m.content}`)
    .join("\n");

  // 编码员执行编码任务
  const codeResult = await coder.run(coderInput);
  messages.push({
    from: "coder",
    to: "reviewer",  // 发送给审查员
    content: codeResult.content,
    timestamp: Date.now(),
  });
  totalTokens += codeResult.tokensUsed;
  totalToolCalls += codeResult.toolCalls;

  // 过滤出给审查员的消息
  const reviewerInput = messages
    .filter((m) => m.to === "reviewer")
    .map((m) => `[From ${m.from}]: ${m.content}`)
    .join("\n");

  // 审查员执行审查任务
  const reviewResult = await reviewer.run(reviewerInput);
  messages.push({
    from: "reviewer",
    to: "orchestrator",  // 发送给编排器
    content: reviewResult.content,
    timestamp: Date.now(),
  });
  totalTokens += reviewResult.tokensUsed;
  totalToolCalls += reviewResult.toolCalls;

  return {
    content: messages.map((m) => `[${m.from} -> ${m.to}]: ${m.content}`).join("\n\n"),
    tokensUsed: totalTokens,
    toolCalls: totalToolCalls,
  };
}
```

每个智能体只接收发送给它的消息。没有上下文污染。研究员的 5 万 token 文档阅读永远不会进入审查员的上下文。

### 步骤 4：比较

```typescript
// 比较单智能体和多智能体方法
async function compare() {
  const task = "Build a rate limiter middleware for an Express.js API";
  // 构建一个 Express.js API 的限流中间件

  console.log("=== Single Agent ===");  // 单智能体
  const single = await singleAgentApproach(task);
  console.log(`Tokens: ${single.tokensUsed}`);
  console.log(`Tool calls: ${single.toolCalls}`);

  console.log("\n=== Multi-Agent ===");  // 多智能体
  const multi = await multiAgentApproach(task);
  console.log(`Tokens: ${multi.tokensUsed}`);
  console.log(`Tool calls: ${multi.toolCalls}`);
}
```

多智能体版本使用更多总 token（三个智能体、三次独立的 LLM 调用），但每个智能体的上下文保持干净。每个阶段的质量都提高了，因为系统提示词是专业化的。

## 关键术语

| 术语 | 常见说法 | 实际含义 |
|------|---------|---------|
| Swarm（群） | "AI 智能体的蜂群思维" | 一组对等智能体，共享状态，没有固定领导者。行为从局部交互中涌现。 |
| Orchestrator（编排器） | "老板智能体" | 其工具包括生成和管理其他智能体的智能体。它规划和委派，但可能不执行实际工作。 |
| Coordinator（协调器） | "交通警察" | 一个非智能体组件（通常是代码而非 LLM），根据规则在智能体之间路由消息。 |
| Consensus（共识） | "智能体们达成一致" | 多个智能体必须达成一致才能继续的协议。在需要解决冲突输出时使用。 |
| Emergent behavior（涌现行为） | "智能体们自己搞定了" | 从智能体交互中产生但未明确编程的系统级模式。可能有用也可能有害。 |
| Fan-out / fan-in（扇出/扇入） | "智能体的 MapReduce" | 将任务拆分到并行智能体（扇出），然后合并结果（扇入）。 |
| Message passing（消息传递） | "智能体们互相交谈" | 智能体之间的通信机制：从一个智能体发送到另一个智能体的结构化数据，替代共享上下文窗口。 |

## 延伸阅读

- [The Landscape of Emerging AI Agent Architectures](https://arxiv.org/abs/2409.02977) — 多智能体模式综述
- [AutoGen: Enabling Next-Gen LLM Applications](https://arxiv.org/abs/2308.08155) — 微软的多智能体对话框架
- [Claude Code subagents documentation](https://docs.anthropic.com/en/docs/claude-code) — Claude Code 如何使用 Task 进行委派
- [CrewAI documentation](https://docs.crewai.com/) — 基于角色的多智能体框架



---

# 16-multi-agent-and-swarms/02-fipa-acl-heritage

# FIPA-ACL 与言语行为遗产（Heritage of FIPA-ACL and Speech Acts）

> 在 MCP 之前，在 A2A 之前，还有 FIPA-ACL。2000 年，IEEE 智能物理体基金会（Foundation for Intelligent Physical Agents）批准了一种智能体通信语言，包含二十个"施为语"（performatives）、两种内容语言和一套交互协议——契约网（contract net）、订阅/通知（subscribe/notify）、请求-何时（request-when）。它从工业界淡出，因为本体（ontology）开销对 Web 来说过于沉重，但多智能体系统的 LLM 复兴正在悄悄地重新实现相同的想法，只是没有正式语义：JSON 契约替代了施为语，自然语言替代了本体。本课程认真研读 FIPA-ACL，以便你能看出 2026 年的哪些协议决策是重新发明，哪些是创新，以及当前这波浪潮将在哪里重新发现 2000 年代已经解决的问题。

**类型：** 学习（Learn）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 01（为什么需要多智能体？Why Multi-Agent）
**时间：** ~60 分钟

## 问题（Problem）

2026 年的智能体协议领域非常繁忙：MCP 用于工具，A2A 用于智能体，ACP 用于企业审计，ANP 用于去中心化信任，NLIP 用于自然语言内容，还有 CA-MCP 和数十种研究提案。每个规范都自称是基础性的。

诚实的解读是，它们大多在重新发现一个非常特定的、二十年历史的决策树。Austin（1962）和 Searle（1969）的言语行为理论（Speech-act theory）告诉我们"话语即行动"。KQML（1993）将其转化为一种线缆协议。FIPA-ACL（2000 年批准）产生了参考标准化：二十个施为语、内容语言 SL0/SL1、用于契约网和订阅-通知的交互协议。JADE 和 JACK 是 Java 参考平台。这项工作在 2010 年左右衰落，因为本体开销过大，且 Web 正在胜出。

当你看到 MCP 的 `tools/call`、A2A 的任务生命周期（task lifecycle）或 CA-MCP 的共享上下文存储时，你看到的是 FIPA 决策的更柔和、JSON 原生的重新包装。了解这段遗产可以告诉你两件事：哪些新的"创新"实际上是重新发明，以及新规范将重新发现哪些旧的失败模式。

## 概念（Concept）

### 言语行为，一段话说完

Austin 注意到有些句子不是描述世界——它们改变世界。"我承诺。""我请求。""我声明。"他称这些为"施为性话语"（performative utterances）。Searle 将其形式化为五个类别：断言式（assertive）、指令式（directive）、承诺式（commissive）、表达式（expressive）、宣告式（declarative）。KQML（Finin 等人，1993）将其操作化为软件智能体：一条消息是一个施为语（动作）加上内容（动作的内容）。FIPA-ACL 清理了 KQML 的空白，并围绕二十个施为语进行了标准化。

### 二十个 FIPA 施为语（部分列表）

| 施为语（Performative） | 意图（Intent） |
|---|---|
| `inform` | "我告诉你 P 为真" |
| `request` | "我请求你做 X" |
| `query-if` | "P 为真吗？" |
| `query-ref` | "X 的值是多少？" |
| `propose` | "我提议我们做 X" |
| `accept-proposal` | "我接受该提案" |
| `reject-proposal` | "我拒绝该提案" |
| `agree` | "我同意做 X" |
| `refuse` | "我拒绝做 X" |
| `confirm` | "我确认 P 为真" |
| `disconfirm` | "我否认 P" |
| `not-understood` | "你的消息无法解析" |
| `cfp` | "就 X 征求提案" |
| `subscribe` | "当 X 变化时通知我" |
| `cancel` | "取消进行中的 X" |
| `failure` | "我尝试了 X 但失败了" |

完整列表见 `fipa00037.pdf`（FIPA ACL 消息结构）。重点不是记住它——重点在于这些中的每一个都对应着一个 LLM 协议最终会重新添加的原语。

### 规范的 FIPA-ACL 消息

```
(inform
  :sender       agent1@platform      ; 发送者
  :receiver     agent2@platform      ; 接收者
  :content      "((price IBM 83))"   ; 内容
  :language     SL0                  ; 内容语言
  :ontology     finance              ; 本体
  :protocol     fipa-request         ; 交互协议
  :conversation-id   conv-42         ; 对话 ID
  :reply-with   msg-17               ; 回复标识
)
```

七个字段承载协议信封；一个字段（`content`）承载负载。其余字段正是你每次将重试、线程和本体附加到 JSON 协议时需要重新发明的。

### 两个传统平台

**JADE**（Java Agent DEvelopment framework，1999–2020 年代）是使用最广泛的 FIPA 兼容运行时。智能体扩展一个基类，交换 ACL 消息，在容器内运行，并使用"行为"（behaviors）进行协调。交互协议库附带了契约网（contract-net）、订阅-通知（subscribe-notify）、请求-何时（request-when）和提议-接受（propose-accept）。

**JACK**（Agent Oriented Software，商业软件）强调在 FIPA 消息之上的 BDI（信念-愿望-意图，Belief-Desire-Intention）推理。更形式化，采用度更低。

两者都在 Web 栈吞噬了多智能体用例后衰落。MCP 和 A2A 是 2026 年的运行时"容器"。

### FIPA 衰落的原因

- **本体开销（Ontology overhead）。** FIPA 需要一个共享本体来解析 `content`。就本体达成一致是一个长达数年的标准制定过程。Web 只使用了 HTTP + JSON。
- **没人使用的形式语义。** SL（语义语言，Semantic Language）提供了严格的真值条件，但大多数生产系统使用自由形式的内容，忽略了形式化。
- **工具锁定。** JADE 只支持 Java；JACK 是商业软件。多语言团队绕开了两者。
- **互联网赢得了栈。** REST，然后是 JSON-RPC，然后是 gRPC 取代了 ACL 的传输层。

### LLM 复兴是 FIPA-lite

比较 FIPA 的 `request` 和 MCP 的 `tools/call`：

```
(request                                {
  :sender  agent1                         "jsonrpc": "2.0",
  :receiver tool-server                   "method":  "tools/call",
  :content "(lookup stock IBM)"           "params":  {"name":"lookup_stock",
  :ontology finance                                   "arguments":{"symbol":"IBM"}},
  :conversation-id c42                    "id": 42
)                                        }
```

相同的信封，不同的语法。两者都携带：谁、给谁、意图、负载、关联 ID。两者都不是对另一个的革命——它们是对同一设计的不同权衡。

Liu 等人 2025 年的综述（"A Survey of Agent Interoperability Protocols: MCP, ACP, A2A, ANP"，arXiv:2505.02279）使这个谱系变得明确：MCP 对应于工具使用言语行为，A2A 对应于智能体对等言语行为，ACP 对应于审计追踪言语行为，ANP 对应于去中心化身份扩展。新规范是 ACL 的后代，使用 JSON 语法和更宽松的语义。

### 权衡，直说

**FIPA 提供的而现代规范放弃的：**

- 形式语义——你可以证明 `inform` 意味着发送者相信该内容。
- 规范化的施为语目录——你不必重新争论"我们是否应该有一个 `cancel`？"。
- 数十年的交互协议模式——契约网、订阅-通知、提议-接受——具有已知的正确性属性。

**现代规范提供的而 FIPA 没有的：**

- JSON 原生负载，与所有现代工具兼容。
- 自然语言内容，LLM 可以在无需手写本体的情况下解释。
- Web 栈传输（HTTP、SSE、WebSocket）。
- 通过自描述文档进行的能力发现（MCP `listTools`、A2A Agent Card）。

意图语义更宽松，实现更容易。这正是那个权衡。

### 值得移植的交互协议

FIPA 发布了约 15 种交互协议。其中有三种值得带入 LLM 多智能体系统：

1. **契约网协议（Contract Net Protocol, CNP）。** 管理者发出 `cfp`（征求提案）；投标者用 `propose` 响应；管理者接受/拒绝。这是规范化的任务市场模式（阶段 16 · 16 谈判）。
2. **订阅/通知（Subscribe/Notify）。** 订阅者发送 `subscribe`；发布者在主题变化时发送 `inform`。这就是 2026 年的每个事件总线。
3. **请求-何时（Request-When）。** "当条件 Y 成立时做 X。" 带前提条件的延迟动作。2026 年的对应物是持久工作流引擎中的延迟任务（阶段 16 · 22 生产扩展）。

每个都能干净地映射到现代消息队列、HTTP + 轮询或 SSE 流。

### 放弃本体后会出现什么问题

没有共享本体，智能体从自然语言内容中推断含义。2026 年有记录的失败模式是**语义漂移**（semantic drift）：两个智能体使用同一个词（`"customer"`）表示略有不同的概念，接收方的智能体根据错误的解释行动，没有模式验证器捕获到它。FIPA 的本体要求会在解析时拒绝该消息。

不到完全本体级别的缓解措施：

- 在 `content` 上使用 JSON Schema——在线缆层拒绝结构错误。
- 类型化工件（A2A）——拒绝错误的模态。
- 在信封中显式声明施为语——即使内容是自然语言，意图也不模糊。

### 2026 年的规范，映射到言语行为遗产

| 现代规范 | FIPA 对应物 | 保留了什么 | 放弃了什么 |
|---|---|---|---|
| MCP `tools/call` | `request` | 显式意图、关联 ID | 形式语义、本体 |
| MCP `resources/read` | `query-ref` | 显式意图、关联 ID | 形式语义 |
| A2A 任务生命周期 | contract-net + request-when | 异步生命周期、状态转换 | 形式完备性保证 |
| A2A 流事件 | subscribe/notify | 异步推送 | 类型化谓词订阅 |
| CA-MCP 共享上下文 | 黑板（Hayes-Roth 1985） | 多写入者共享内存 | 逻辑一致性模型 |
| NLIP | 自然语言内容 | LLM 原生 | 模式 |

从上到下阅读这个表格，模式是：保留结构原语，放弃形式化，让 LLM 来弥补歧义。

## 构建（Build It）

`code/main.py` 实现了一个纯标准库的 FIPA-ACL 翻译器。它对规范的 ACL 信封进行编码和解码，并展示了每个 MCP / A2A 消息形状如何归结为相同的七个字段。演示：

- 将五条 MCP 风格和 A2A 风格的消息编码为 FIPA-ACL。
- 将 FIPA-ACL 解码回现代等价物。
- 使用 `cfp`、`propose`、`accept-proposal`、`reject-proposal` 运行一个管理者与三个投标者之间的玩具契约网谈判。

运行：

```
python3 code/main.py
```

输出是一个并排的跟踪，显示每条现代消息的 2026 JSON 形式和 FIPA-ACL 形式，然后是契约网投标的往返。相同的协议原语在往返中存活；只有语法不同。

## 使用（Use It）

`outputs/skill-fipa-mapper.md` 是一个技能（skill），它读取任何智能体协议规范，并生成 FIPA-ACL 映射。在采用新协议之前使用它，以回答："这真的是新的，还是带有 JSON 语法的 `inform`？"

## 交付（Ship It）

不要把 FIPA-ACL 带回来。把它的检查清单带回来：

- 每条消息的意图原语（施为语，performative）是什么？
- 是否有用于请求-响应和取消的关联 ID（correlation id）？
- 是否有显式的内容语言（JSON-RPC、纯文本、结构化类型化工件）？
- 交互协议是否是一等公民，还是你在从头重新实现契约网？
- 当两个智能体就内容含义（语义漂移）产生分歧时会发生什么？

在将任何新协议交付到生产环境之前，记录这五个问题。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Speech act（言语行为） | "一种做事的话语" | Austin/Searle：作为行动的话语。ACL 的理论父辈。 |
| FIPA | "那个老的 XML 东西" | IEEE 智能物理体基金会。2000 年标准化了 ACL。 |
| ACL | "智能体通信语言" | FIPA 的信封格式：施为语 + 内容 + 元数据。 |
| Performative（施为语） | "动词" | 消息的意图类别：`inform`、`request`、`propose`、`cfp` 等。 |
| KQML | "FIPA 的前身" | 知识查询与操作语言（1993）。更简单、更窄。 |
| Ontology（本体） | "共享词汇" | 内容语言所谈论的概念的形式化定义。 |
| SL0 / SL1 | "FIPA 内容语言" | 语义语言级别 0 和 1——形式化内容语言家族。 |
| Contract Net（契约网） | "任务市场" | 管理者发出 cfp；投标者提议；管理者接受。规范的交互协议。 |
| Interaction protocol（交互协议） | "消息模式" | 具有已知正确性属性的施为语序列：request-when、subscribe-notify 等。 |

## 延伸阅读（Further Reading）

- [Liu et al. — A Survey of Agent Interoperability Protocols: MCP, ACP, A2A, ANP](https://arxiv.org/html/2505.02279v1) — 连接现代规范与 FIPA 遗产的 2025 年权威综述
- [FIPA ACL Message Structure Specification (fipa00037)](http://www.fipa.org/specs/fipa00037/) — 2000 年批准的信封格式
- [FIPA Communicative Act Library Specification (fipa00037)](http://www.fipa.org/specs/fipa00037/) — 完整的施为语目录
- [MCP specification 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25) — 现代工具使用等价于 `request`/`query-ref`
- [A2A specification](https://a2a-protocol.org/latest/specification/) — 现代智能体对等等价于 contract-net 和 subscribe-notify



---

# 16-multi-agent-and-swarms/03-communication-protocols

# 通信协议（Communication Protocols）

> 无法说同一种语言的智能体不是团队。他们是向虚空喊叫的陌生人。

**类型：** 构建（Build）
**语言：** TypeScript
**前置条件：** 阶段 14（智能体工程，Agent Engineering），课程 16.01（为什么需要多智能体？Why Multi-Agent）
**时间：** ~120 分钟

## 学习目标（Learning Objectives）

- 实现 MCP 工具发现和调用，使智能体能够使用外部服务器暴露的工具
- 构建一个 A2A Agent Card 和任务端点，使一个智能体能够通过 HTTP 向另一个智能体委派工作
- 比较 MCP（工具访问）、A2A（智能体到智能体）、ACP（企业审计）和 ANP（去中心化信任），并解释哪个协议解决了哪个问题
- 在单个系统中将多个协议连接在一起，智能体通过 MCP 发现工具，通过 A2A 委派任务

## 问题（The Problem）

你将系统拆分为多个智能体。一个研究员、一个编码员、一个审查员。它们各自在自己的工作上很出色。但现在你需要它们真正地相互通信。

你的第一次尝试很直接：传递字符串。研究员返回一段文本，编码员以它所能的任何方式解析。它能工作，直到编码员误解了研究摘要，或者两个智能体相互等待导致死锁，或者你需要由不同团队构建的智能体进行协作。突然间，"只传递字符串"就崩溃了。

这就是通信协议问题。如果没有一个共享的契约来规定智能体如何交换信息，多智能体系统就会变得脆弱、不可审计，并且无法扩展到超出你个人编写的几个智能体。

AI 生态系统已经用四个协议来响应，每个解决问题的不同层面：

- **MCP** 用于工具访问
- **A2A** 用于智能体到智能体协作
- **ACP** 用于企业可审计性
- **ANP** 用于去中心化身份和信任

本课程深入探讨。你将阅读每个规范的真实线缆格式，构建可工作的实现，并将所有四个连接到一个统一的系统中。

## 概念（The Concept）

### 协议全景（The Protocol Landscape）

把这四个协议想象成层次，每个解决一个不同的问题：

```mermaid
block-beta
  columns 1
  block:ANP["ANP — 智能体如何信任陌生人？\n去中心化身份（DID）、端到端加密（E2EE）、元协议"]
  end
  block:A2A["A2A — 智能体如何协作实现目标？\nAgent Cards、任务生命周期、流式传输、协商"]
  end
  block:ACP["ACP — 智能体如何在可审计系统中通信？\nRuns、轨迹元数据、会话连续性"]
  end
  block:MCP["MCP — 智能体如何使用工具？\n工具发现、执行、上下文共享"]
  end

  style ANP fill:#f3e8ff,stroke:#7c3aed
  style A2A fill:#dbeafe,stroke:#2563eb
  style ACP fill:#fef3c7,stroke:#d97706
  style MCP fill:#d1fae5,stroke:#059669
```

它们不是竞争对手。它们在不同层次解决不同的问题。

### MCP（回顾）

MCP 在阶段 13 中已经深入介绍过。快速回顾：MCP 标准化了 LLM 如何连接到外部工具和数据源。它是一个**客户端-服务器**协议，智能体（客户端）发现并调用服务器暴露的工具。

```mermaid
sequenceDiagram
    participant Agent as Agent (client)
    participant MCP1 as MCP Server<br/>(database, API, files)

    Agent->>MCP1: list tools
    MCP1-->>Agent: tool definitions
    Agent->>MCP1: call tool X
    MCP1-->>Agent: result
```

MCP 是**智能体到工具**的通信。它不能帮助智能体相互通信。

### A2A（Agent2Agent 协议）

**创建者：** Google（现归 Linux Foundation 管理，协议名为 `lf.a2a.v1`）
**规范版本：** 1.0.0
**问题：** 自主智能体如何协作、协商和相互委派任务？

A2A 是用于**对等智能体协作**的协议。MCP 将智能体连接到工具，而 A2A 将智能体连接到其他智能体。每个智能体在众所周知的 URL 上发布一个 **Agent Card**，其他智能体发现、协商并向其委派任务。

#### A2A 如何工作

```mermaid
sequenceDiagram
    participant Client as Client Agent
    participant Remote as Remote Agent

    Client->>Remote: GET /.well-known/agent-card.json
    Remote-->>Client: Agent Card (skills, modes, security)

    Client->>Remote: POST /message:send
    Remote-->>Client: Task (submitted/working)

    alt Polling
        Client->>Remote: GET /tasks/{id}
        Remote-->>Client: Task status + artifacts
    else Streaming
        Client->>Remote: POST /message:stream
        Remote-->>Client: SSE: statusUpdate
        Remote-->>Client: SSE: artifactUpdate
        Remote-->>Client: SSE: completed
    end
```

#### 真实的 Agent Card

这是 A2A Agent Card 在实际中的样子。在 `GET /.well-known/agent-card.json` 提供：

```json
{
  "name": "Research Agent",
  "description": "Searches documentation and summarizes findings",
  "version": "1.0.0",
  "supportedInterfaces": [
    {
      "url": "https://research-agent.example.com/a2a/v1",
      "protocolBinding": "JSONRPC",
      "protocolVersion": "1.0"
    },
    {
      "url": "https://research-agent.example.com/a2a/rest",
      "protocolBinding": "HTTP+JSON",
      "protocolVersion": "1.0"
    }
  ],
  "provider": {
    "organization": "Your Company",
    "url": "https://example.com"
  },
  "capabilities": {
    "streaming": true,
    "pushNotifications": false
  },
  "defaultInputModes": ["text/plain", "application/json"],
  "defaultOutputModes": ["text/plain", "application/json"],
  "skills": [
    {
      "id": "web-research",
      "name": "Web Research",
      "description": "Searches the web and synthesizes findings",
      "tags": ["research", "search", "summarization"],
      "examples": ["Research the latest changes in React 19"]
    },
    {
      "id": "doc-analysis",
      "name": "Documentation Analysis",
      "description": "Reads and analyzes technical documentation",
      "tags": ["docs", "analysis"],
      "inputModes": ["text/plain", "application/pdf"],
      "outputModes": ["application/json"]
    }
  ],
  "securitySchemes": {
    "bearer": {
      "httpAuthSecurityScheme": {
        "scheme": "Bearer",
        "bearerFormat": "JWT"
      }
    }
  },
  "security": [{ "bearer": [] }]
}
```

需要注意的关键点：
- **Skills** 是智能体可以做的事情。每个都有一个 ID、标签和支持的输入/输出 MIME 类型。这就是客户端智能体决定远程智能体是否能处理其请求的方式。
- **supportedInterfaces** 列出了多个协议绑定。一个智能体可以同时说 JSON-RPC、REST 和 gRPC。
- **Security** 内置于卡片中。客户端在发出第一个请求之前就知道它需要什么认证。

#### 任务生命周期（Task Lifecycle）

任务是 A2A 中的核心工作单元。它们经历定义的状态：

```mermaid
stateDiagram-v2
    [*] --> submitted
    submitted --> working
    working --> input_required: needs more info
    input_required --> working: client sends data
    working --> completed: success
    working --> failed: error
    working --> canceled: client cancels
    submitted --> rejected: agent declines

    completed --> [*]
    failed --> [*]
    canceled --> [*]
    rejected --> [*]

    note right of completed: Terminal states are immutable.\nFollow-ups create new tasks\nwithin the same contextId.
```

所有 8 种状态（规范还定义了 `UNSPECIFIED` 作为哨兵，此处省略）：

| 状态 | 终止状态？ | 含义 |
|---|---|---|
| `TASK_STATE_SUBMITTED` | 否 | 已确认，尚未处理 |
| `TASK_STATE_WORKING` | 否 | 正在积极处理中 |
| `TASK_STATE_INPUT_REQUIRED` | 否 | 智能体需要来自客户端的更多信息 |
| `TASK_STATE_AUTH_REQUIRED` | 否 | 需要身份验证 |
| `TASK_STATE_COMPLETED` | 是 | 成功完成 |
| `TASK_STATE_FAILED` | 是 | 以错误结束 |
| `TASK_STATE_CANCELED` | 是 | 完成之前已取消 |
| `TASK_STATE_REJECTED` | 是 | 智能体拒绝了任务 |

一旦任务达到终止状态，它就是不可变的。没有进一步的消息。后续操作在相同的 `contextId` 内创建一个新任务。

#### 线缆格式（Wire Format）

A2A 使用 JSON-RPC 2.0。以下是一个真实消息交换的样子：

**客户端发送任务：**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "SendMessage",
  "params": {
    "message": {
      "messageId": "msg-001",
      "role": "ROLE_USER",
      "parts": [{ "text": "Research React 19 compiler features" }]
    },
    "configuration": {
      "acceptedOutputModes": ["text/plain", "application/json"],
      "historyLength": 10
    }
  }
}
```

**智能体响应任务：**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "task": {
      "id": "task-abc-123",
      "contextId": "ctx-xyz-789",
      "status": {
        "state": "TASK_STATE_COMPLETED",
        "timestamp": "2026-03-27T10:30:00Z"
      },
      "artifacts": [
        {
          "artifactId": "art-001",
          "name": "research-results",
          "parts": [{
            "data": {
              "findings": [
                "React 19 compiler auto-memoizes components",
                "No more manual useMemo/useCallback needed",
                "Compiler runs at build time, not runtime"
              ]
            },
            "mediaType": "application/json"
          }]
        }
      ]
    }
  }
}
```

**通过 SSE 流式传输：**
```text
POST /message:stream HTTP/1.1
Content-Type: application/json
A2A-Version: 1.0

data: {"task":{"id":"task-123","status":{"state":"TASK_STATE_WORKING"}}}

data: {"statusUpdate":{"taskId":"task-123","status":{"state":"TASK_STATE_WORKING","message":{"role":"ROLE_AGENT","parts":[{"text":"Searching documentation..."}]}}}}

data: {"artifactUpdate":{"taskId":"task-123","artifact":{"artifactId":"art-1","parts":[{"text":"partial findings..."}]},"append":true,"lastChunk":false}}

data: {"statusUpdate":{"taskId":"task-123","status":{"state":"TASK_STATE_COMPLETED"}}}
```

### ACP（智能体通信协议，Agent Communication Protocol）

**创建者：** IBM / BeeAI
**规范版本：** 0.2.0（OpenAPI 3.1.1）
**状态：** 正在 Linux Foundation 下合并到 A2A
**问题：** 智能体如何以完全可审计性、会话连续性和轨迹跟踪进行通信？

ACP 是**企业协议**。与许多摘要声称的不同，ACP **不**使用 JSON-LD。它是一个通过 OpenAPI 定义的直接的 REST/JSON API。使其特别的是 **TrajectoryMetadata**：每个智能体响应都可以携带产生它的推理步骤和工具调用的详细日志。

```mermaid
sequenceDiagram
    participant Client
    participant ACP as ACP Agent
    participant Audit as Audit Log

    Client->>ACP: POST /runs (mode: sync)
    ACP->>ACP: Process request...
    ACP->>Audit: Log trajectory:<br/>reasoning + tool calls
    ACP-->>Client: Response + TrajectoryMetadata
    Note over Audit: Every step recorded:<br/>tool_name, tool_input,<br/>tool_output, reasoning
```

#### ACP 中的智能体发现

ACP 定义了四种发现方法：

```mermaid
graph LR
    A[Agent Discovery] --> B["Runtime<br/>GET /agents"]
    A --> C["Open<br/>.well-known/agent.yml"]
    A --> D["Registry<br/>Centralized catalog"]
    A --> E["Embedded<br/>Container labels"]

    style B fill:#dbeafe,stroke:#2563eb
    style C fill:#d1fae5,stroke:#059669
    style D fill:#fef3c7,stroke:#d97706
    style E fill:#f3e8ff,stroke:#7c3aed
```

**AgentManifest** 比 A2A 的 Agent Card 更简单：

```json
{
  "name": "summarizer",
  "description": "Summarizes documents with source citations",
  "input_content_types": ["text/plain", "application/pdf"],
  "output_content_types": ["text/plain", "application/json"],
  "metadata": {
    "tags": ["summarization", "RAG"],
    "framework": "BeeAI",
    "capabilities": [
      {
        "name": "Document Summarization",
        "description": "Condenses long documents into key points"
      }
    ],
    "recommended_models": ["llama3.3:70b-instruct-fp16"],
    "license": "Apache-2.0",
    "programming_language": "Python"
  }
}
```

#### 运行生命周期（Run Lifecycle）

ACP 使用"Runs"而不是"Tasks"。Run 是一个具有三种模式的智能体执行：

| 模式 | 行为 |
|---|---|
| `sync` | 阻塞。响应包含完整结果。 |
| `async` | 立即返回 202。轮询 `GET /runs/{id}` 获取状态。 |
| `stream` | SSE 流。智能体工作时触发事件。 |

```mermaid
stateDiagram-v2
    [*] --> created
    created --> in_progress
    in_progress --> completed: success
    in_progress --> failed: error
    in_progress --> awaiting: needs input
    awaiting --> in_progress: client resumes
    in_progress --> cancelling: cancel request
    cancelling --> cancelled

    completed --> [*]
    failed --> [*]
    cancelled --> [*]
```

#### TrajectoryMetadata（审计追踪）

这是 ACP 的关键差异化特性。每个消息部分都可以包含显示智能体确切所做工作的元数据：

```json
{
  "role": "agent/researcher",
  "parts": [
    {
      "content_type": "text/plain",
      "content": "The weather in San Francisco is 72F and sunny.",
      "metadata": {
        "kind": "trajectory",
        "message": "I need to check the weather for this location",
        "tool_name": "weather_api",
        "tool_input": { "location": "San Francisco, CA" },
        "tool_output": { "temperature": 72, "condition": "sunny" }
      }
    }
  ]
}
```

对于受监管行业来说，这是金子。每个答案都带有可证明的推理链：调用了哪些工具、使用了什么输入、接收了什么输出。没有黑盒。

ACP 还支持用于来源归因的 **CitationMetadata**：

```json
{
  "kind": "citation",
  "start_index": 0,
  "end_index": 47,
  "url": "https://weather.gov/sf",
  "title": "NWS San Francisco Forecast"
}
```

### ANP（智能体网络协议，Agent Network Protocol）

**创建者：** 开源社区（由 GaoWei Chang 创立）
**仓库：** [github.com/agent-network-protocol/AgentNetworkProtocol](https://github.com/agent-network-protocol/AgentNetworkProtocol)
**问题：** 来自不同组织的智能体如何在没有中央权威的情况下相互信任？

ANP 是**去中心化身份协议**。它使用 W3C 去中心化标识符（DID）和端到端加密来构建信任。与 A2A 中通过已知端点发现智能体不同，ANP 允许智能体以密码学方式证明其身份。

ANP 有三层：

```mermaid
graph TB
    subgraph Layer3["Layer 3: Application Protocol"]
        AD[Agent Description Documents]
        DISC[Discovery endpoints]
    end
    subgraph Layer2["Layer 2: Meta-Protocol"]
        NEG[AI-powered protocol negotiation]
        CODE[Dynamic code generation]
    end
    subgraph Layer1["Layer 1: Identity & Secure Communication"]
        DID["did:wba (W3C DID)"]
        HPKE[HPKE E2EE - RFC 9180]
        SIG[Signature verification]
    end

    Layer3 --> Layer2
    Layer2 --> Layer1

    style Layer1 fill:#d1fae5,stroke:#059669
    style Layer2 fill:#dbeafe,stroke:#2563eb
    style Layer3 fill:#f3e8ff,stroke:#7c3aed
```

#### DID 文档（真实结构）

ANP 使用一个名为 `did:wba`（基于 Web 的智能体，Web-Based Agent）的自定义 DID 方法。DID `did:wba:example.com:user:alice` 解析为 `https://example.com/user/alice/did.json`：

```json
{
  "@context": [
    "https://www.w3.org/ns/did/v1",
    "https://w3id.org/security/suites/jws-2020/v1",
    "https://w3id.org/security/suites/secp256k1-2019/v1"
  ],
  "id": "did:wba:example.com:user:alice",
  "verificationMethod": [
    {
      "id": "did:wba:example.com:user:alice#key-1",
      "type": "EcdsaSecp256k1VerificationKey2019",
      "controller": "did:wba:example.com:user:alice",
      "publicKeyJwk": {
        "crv": "secp256k1",
        "x": "NtngWpJUr-rlNNbs0u-Aa8e16OwSJu6UiFf0Rdo1oJ4",
        "y": "qN1jKupJlFsPFc1UkWinqljv4YE0mq_Ickwnjgasvmo",
        "kty": "EC"
      }
    },
    {
      "id": "did:wba:example.com:user:alice#key-x25519-1",
      "type": "X25519KeyAgreementKey2019",
      "controller": "did:wba:example.com:user:alice",
      "publicKeyMultibase": "z9hFgmPVfmBZwRvFEyniQDBkz9LmV7gDEqytWyGZLmDXE"
    }
  ],
  "authentication": [
    "did:wba:example.com:user:alice#key-1"
  ],
  "keyAgreement": [
    "did:wba:example.com:user:alice#key-x25519-1"
  ],
  "humanAuthorization": [
    "did:wba:example.com:user:alice#key-1"
  ],
  "service": [
    {
      "id": "did:wba:example.com:user:alice#agent-description",
      "type": "AgentDescription",
      "serviceEndpoint": "https://example.com/agents/alice/ad.json"
    }
  ]
}
```

需要注意的关键点：
- **密钥分离**是强制性的。签名密钥（secp256k1）与加密密钥（X25519）是分开的。
- **`humanAuthorization`** 是 ANP 独有的。这些密钥在使用前需要明确的人工批准（生物识别、密码、HSM）。高风险操作（如资金转移）经过此路径。
- **`keyAgreement`** 密钥用于 HPKE 端到端加密（RFC 9180）。
- **service** 部分链接到智能体描述文档。

#### ANP 中的信任如何工作

ANP **不**使用信任网或背书图。信任是双向的，并在每次交互时验证：

```mermaid
sequenceDiagram
    participant A as Agent A
    participant Domain as Agent A's Domain
    participant B as Agent B

    A->>B: HTTP request + DID + signature
    B->>Domain: Fetch DID document (HTTPS)
    Domain-->>B: DID document + public key
    B->>B: Verify signature with public key
    B-->>A: Issue access token
    A->>B: Subsequent requests use token
    Note over A,B: Trust = TLS domain verification<br/>+ DID signature verification<br/>+ Principle of least trust
```

信任来自三个来源：
1. **域名级 TLS** 验证 DID 文档主机
2. **DID 加密签名** 验证智能体的身份
3. **最小信任原则** 仅授予最低权限

没有基于八卦的信任传播或 PageRank 评分。你通过其 DID 直接验证每个智能体。

#### 元协议协商（Meta-Protocol Negotiation）

这是 ANP 最新颖的特性。当来自不同生态系统的两个智能体相遇时，它们不需要预先约定的数据格式。它们用自然语言进行协商：

```json
{
  "action": "protocolNegotiation",
  "sequenceId": 0,
  "candidateProtocols": "I can communicate using:\n1. JSON-RPC with hotel booking schema\n2. REST with OpenAPI 3.1 spec\n3. Natural language over HTTP",
  "modificationSummary": "Initial proposal",
  "status": "negotiating"
}
```

```mermaid
sequenceDiagram
    participant A as Agent A
    participant B as Agent B

    A->>B: protocolNegotiation (candidateProtocols)
    B->>A: protocolNegotiation (counter-proposal)
    A->>B: protocolNegotiation (accepted)
    Note over A,B: Agents dynamically generate code<br/>to handle the agreed format.<br/>Max 10 rounds, then timeout.
```

智能体来回交流（最多 10 轮），直到它们就格式达成一致，然后动态生成代码来处理它。状态值：`negotiating`、`rejected`、`accepted`、`timeout`。

这意味着两个以前从未见过面的智能体可以在没有人为预定义共享模式的情况下，弄清楚如何相互通信。

### 比较（修正版）

| | MCP | A2A | ACP | ANP |
|---|---|---|---|---|
| **创建者** | Anthropic | Google / Linux Foundation | IBM / BeeAI | 社区 |
| **规范格式** | JSON-RPC | JSON-RPC / REST / gRPC | OpenAPI 3.1 (REST) | JSON-RPC |
| **主要用途** | 智能体到工具 | 智能体到智能体 | 智能体到智能体 | 智能体到智能体 |
| **发现** | 工具列表 | `/.well-known/agent-card.json` | `GET /agents`, `/.well-known/agent.yml` | `/.well-known/agent-descriptions`, DID service endpoints |
| **身份** | 隐式（本地） | 安全方案（OAuth, mTLS） | 服务器级别 | W3C DID (`did:wba`) + E2EE |
| **审计追踪** | 无 | 基本（任务历史） | TrajectoryMetadata（工具调用、推理） | 未正式规定 |
| **状态机** | 无 | 9 个任务状态 | 7 个运行状态 | 无 |
| **流式传输** | 无 | SSE | SSE | 传输无关 |
| **独特特性** | 工具模式（Tool schemas） | Agent Cards + Skills | Trajectory 审计追踪 | 元协议协商 |
| **最适合** | 工具和数据 | 动态协作 | 受监管行业 | 跨组织信任 |
| **状态** | 稳定 | 稳定 (v1.0) | 正在合并到 A2A | 活跃开发中 |

### 它们如何协同工作

这些协议不是互斥的。一个现实的企业系统使用多个：

```mermaid
graph TB
    subgraph org["Your Organization"]
        RA[Research Agent] <-->|A2A| CA[Coding Agent]
        RA -->|MCP| SS[Search Server]
        CA -->|MCP| GS[GitHub Server]
        AUDIT["All agent responses carry<br/>ACP TrajectoryMetadata"]
    end

    subgraph ext["External (DID verified via ANP)"]
        EA[External Agent]
        PA[Partner Agent]
    end

    RA <-->|ANP + A2A| EA
    CA <-->|ANP + A2A| PA

    style org fill:#f8fafc,stroke:#334155
    style ext fill:#fef2f2,stroke:#991b1b
    style AUDIT fill:#fef3c7,stroke:#d97706
```

- **MCP** 连接每个智能体到其工具
- **A2A** 处理智能体之间的协作（内部和外部）
- **ACP** 将响应包装在用于可审计性的轨迹元数据中
- **ANP** 为你无法控制的智能体提供身份验证

## 构建（Build It）

### 步骤 1：核心消息类型

每个多智能体系统都从消息格式开始。我们定义映射到真实协议使用的类型：

```typescript
import crypto from "node:crypto";  // 导入加密模块

// 消息角色：用户或智能体
type MessageRole = "user" | "agent";

// 消息部分：可以是文本、结构化数据或文件
type MessagePart =
  | { kind: "text"; text: string }                                // 文本类型
  | { kind: "data"; data: unknown; mediaType: string }            // 数据类型
  | { kind: "file"; name: string; url: string; mediaType: string }; // 文件类型

// 轨迹条目：记录推理步骤和工具调用
type TrajectoryEntry = {
  reasoning: string;         // 推理过程
  toolName?: string;         // 使用的工具名称
  toolInput?: unknown;       // 工具输入
  toolOutput?: unknown;      // 工具输出
  timestamp: number;         // 时间戳
};

// 智能体消息：包含 ID、角色、多个部分、可选的轨迹和回复指向
type AgentMessage = {
  id: string;
  role: MessageRole;
  parts: MessagePart[];
  trajectory?: TrajectoryEntry[];
  replyTo?: string;
  timestamp: number;
};

// 创建一条消息
function createMessage(
  role: MessageRole,
  parts: MessagePart[],
  replyTo?: string
): AgentMessage {
  return {
    id: crypto.randomUUID(),       // 生成唯一 ID
    role,
    parts,
    replyTo,
    timestamp: Date.now(),
  };
}

// 创建一条文本消息的快捷方式
function textMessage(role: MessageRole, text: string): AgentMessage {
  return createMessage(role, [{ kind: "text", text }]);
}
```

注意：`MessagePart` 是多模态的（文本、结构化数据、文件），就像真实的 A2A 和 ACP 规范一样。`TrajectoryEntry` 捕获推理链，与 ACP 的 TrajectoryMetadata 匹配。

### 步骤 2：A2A Agent Card 和注册表

构建与真实 A2A 规范匹配的智能体发现：

```typescript
// 技能定义：智能体可以做什么
type Skill = {
  id: string;
  name: string;
  description: string;
  tags: string[];
  inputModes: string[];
  outputModes: string[];
};

// Agent Card：描述智能体的能力
type AgentCard = {
  name: string;
  description: string;
  version: string;
  url: string;
  capabilities: {
    streaming: boolean;          // 是否支持流式传输
    pushNotifications: boolean;  // 是否支持推送通知
  };
  defaultInputModes: string[];
  defaultOutputModes: string[];
  skills: Skill[];
};

// 智能体注册表：管理 Agent Card 的注册和发现
class AgentRegistry {
  private cards: Map<string, AgentCard> = new Map();  // 存储所有 Agent Card

  register(card: AgentCard) {
    this.cards.set(card.name, card);
  }

  // 通过技能标签发现智能体
  discoverBySkillTag(tag: string): AgentCard[] {
    return [...this.cards.values()].filter((card) =>
      card.skills.some((skill) => skill.tags.includes(tag))
    );
  }

  // 通过输入 MIME 类型发现智能体
  discoverByInputMode(mimeType: string): AgentCard[] {
    return [...this.cards.values()].filter(
      (card) =>
        card.defaultInputModes.includes(mimeType) ||
        card.skills.some((skill) => skill.inputModes.includes(mimeType))
    );
  }

  // 按名称解析智能体
  resolve(name: string): AgentCard | undefined {
    return this.cards.get(name);
  }

  // 列出所有注册的智能体
  listAll(): AgentCard[] {
    return [...this.cards.values()];
  }
}
```

这比简单的名称到能力映射要丰富得多。你可以按技能标签、输入 MIME 类型或名称发现智能体，就像真实的 A2A 规范支持的那样。

### 步骤 3：A2A 任务生命周期

构建完整的任务状态机：

```typescript
// 任务状态：A2A 规范的 8 种状态
type TaskState =
  | "submitted"
  | "working"
  | "input-required"
  | "auth-required"
  | "completed"
  | "failed"
  | "canceled"
  | "rejected";

// 终止状态：一旦进入这些状态，任务不可变
const TERMINAL_STATES: TaskState[] = [
  "completed",
  "failed",
  "canceled",
  "rejected",
];

// 任务状态：包含状态、可选消息和时间戳
type TaskStatus = {
  state: TaskState;
  message?: AgentMessage;
  timestamp: number;
};

// 工件：任务产生的结果
type Artifact = {
  id: string;
  name: string;
  parts: MessagePart[];
};

// 任务：核心工作单元
type Task = {
  id: string;
  contextId: string;
  status: TaskStatus;
  artifacts: Artifact[];
  history: AgentMessage[];
};

// 任务事件：用于流式传输的状态更新或工件更新
type TaskEvent =
  | { kind: "statusUpdate"; taskId: string; status: TaskStatus }
  | {
      kind: "artifactUpdate";
      taskId: string;
      artifact: Artifact;
      append: boolean;
      lastChunk: boolean;
    };

// 任务处理器：异步生成器，产生 TaskEvent
type TaskHandler = (
  task: Task,
  message: AgentMessage
) => AsyncGenerator<TaskEvent>;

// 任务管理器：管理任务的创建、处理和生命周期
class TaskManager {
  private tasks: Map<string, Task> = new Map();               // 所有任务
  private handlers: Map<string, TaskHandler> = new Map();     // 任务处理器
  private listeners: Map<string, ((event: TaskEvent) => void)[]> = new Map(); // 事件监听器

  // 注册智能体名称对应的处理器
  registerHandler(agentName: string, handler: TaskHandler) {
    this.handlers.set(agentName, handler);
  }

  // 订阅特定任务的事件
  subscribe(taskId: string, listener: (event: TaskEvent) => void) {
    const existing = this.listeners.get(taskId) ?? [];
    existing.push(listener);
    this.listeners.set(taskId, existing);
  }

  // 向指定智能体发送消息，创建任务
  async sendMessage(
    agentName: string,
    message: AgentMessage,
    contextId?: string
  ): Promise<Task> {
    const handler = this.handlers.get(agentName);
    if (!handler) {
      const task = this.createTask(contextId);
      task.status = {
        state: "rejected",
        timestamp: Date.now(),
        message: textMessage("agent", `No handler for ${agentName}`),
      };
      return task;
    }

    const task = this.createTask(contextId);
    task.history.push(message);
    task.status = { state: "submitted", timestamp: Date.now() };

    this.processTask(task, handler, message).catch((err) => {
      task.status = {
        state: "failed",
        timestamp: Date.now(),
        message: textMessage("agent", String(err)),
      };
    });
    return task;
  }

  // 按 ID 获取任务
  getTask(taskId: string): Task | undefined {
    return this.tasks.get(taskId);
  }

  // 取消一个任务
  cancelTask(taskId: string): boolean {
    const task = this.tasks.get(taskId);
    if (!task || TERMINAL_STATES.includes(task.status.state)) return false;
    task.status = { state: "canceled", timestamp: Date.now() };
    this.emit(taskId, {
      kind: "statusUpdate",
      taskId,
      status: task.status,
    });
    return true;
  }

  // 创建一个新任务
  private createTask(contextId?: string): Task {
    const task: Task = {
      id: crypto.randomUUID(),
      contextId: contextId ?? crypto.randomUUID(),
      status: { state: "submitted", timestamp: Date.now() },
      artifacts: [],
      history: [],
    };
    this.tasks.set(task.id, task);
    return task;
  }

  // 处理任务：运行处理器并生成事件
  private async processTask(
    task: Task,
    handler: TaskHandler,
    message: AgentMessage
  ) {
    task.status = { state: "working", timestamp: Date.now() };
    this.emit(task.id, {
      kind: "statusUpdate",
      taskId: task.id,
      status: task.status,
    });

    try {
      for await (const event of handler(task, message)) {
        if (TERMINAL_STATES.includes(task.status.state)) break;  // 终止状态后不再处理

        if (event.kind === "statusUpdate") {
          task.status = event.status;
        }
        if (event.kind === "artifactUpdate") {
          const existing = task.artifacts.find(
            (a) => a.id === event.artifact.id
          );
          if (existing && event.append) {
            existing.parts.push(...event.artifact.parts);  // 追加到现有工件
          } else {
            task.artifacts.push(event.artifact);           // 添加新工件
          }
        }
        this.emit(task.id, event);
      }
    } catch (err) {
      task.status = {
        state: "failed",
        timestamp: Date.now(),
        message: textMessage("agent", String(err)),
      };
      this.emit(task.id, {
        kind: "statusUpdate",
        taskId: task.id,
        status: task.status,
      });
    }
  }

  // 触发事件给所有监听者
  private emit(taskId: string, event: TaskEvent) {
    for (const listener of this.listeners.get(taskId) ?? []) {
      listener(event);
    }
  }
}
```

这实现了真实的 A2A 任务生命周期：submitted、working、input-required、终止状态。处理器是异步生成器，产生与 SSE 流模型匹配的事件（状态更新和工件块）。

### 步骤 4：ACP 风格审计追踪

用轨迹跟踪包装通信：

```typescript
// 审计条目：记录一次智能体运行的完整信息
type AuditEntry = {
  runId: string;
  agentName: string;
  input: AgentMessage[];
  output: AgentMessage[];
  trajectory: TrajectoryEntry[];
  status: "created" | "in-progress" | "completed" | "failed" | "awaiting";
  startedAt: number;
  completedAt?: number;
  sessionId?: string;
};

// 可审计运行器：包装智能体执行并记录完整审计轨迹
class AuditableRunner {
  private log: AuditEntry[] = [];        // 审计日志
  private handlers: Map<
    string,
    (input: AgentMessage[]) => Promise<{
      output: AgentMessage[];
      trajectory: TrajectoryEntry[];
    }>
  > = new Map();                          // 智能体处理器

  // 注册智能体及其处理器
  registerAgent(
    name: string,
    handler: (input: AgentMessage[]) => Promise<{
      output: AgentMessage[];
      trajectory: TrajectoryEntry[];
    }>
  ) {
    this.handlers.set(name, handler);
  }

  // 执行一次可审计的运行
  async run(
    agentName: string,
    input: AgentMessage[],
    sessionId?: string
  ): Promise<AuditEntry> {
    const entry: AuditEntry = {
      runId: crypto.randomUUID(),
      agentName,
      input: structuredClone(input),
      output: [],
      trajectory: [],
      status: "created",
      startedAt: Date.now(),
      sessionId,
    };
    this.log.push(entry);

    const handler = this.handlers.get(agentName);
    if (!handler) {
      entry.status = "failed";
      return entry;
    }

    entry.status = "in-progress";
    try {
      const result = await handler(input);
      entry.output = structuredClone(result.output);
      entry.trajectory = structuredClone(result.trajectory);
      entry.status = "completed";
      entry.completedAt = Date.now();
    } catch (err) {
      entry.status = "failed";
      entry.trajectory.push({
        reasoning: `Error: ${String(err)}`,
        timestamp: Date.now(),
      });
      entry.completedAt = Date.now();
    }
    return entry;
  }

  // 获取完整的审计日志
  getFullAuditLog(): AuditEntry[] {
    return structuredClone(this.log);
  }

  // 按智能体名称获取审计日志
  getAuditLogForAgent(agentName: string): AuditEntry[] {
    return structuredClone(
      this.log.filter((e) => e.agentName === agentName)
    );
  }

  // 按会话 ID 获取审计日志
  getAuditLogForSession(sessionId: string): AuditEntry[] {
    return structuredClone(
      this.log.filter((e) => e.sessionId === sessionId)
    );
  }

  // 按运行 ID 获取轨迹
  getTrajectoryForRun(runId: string): TrajectoryEntry[] {
    const entry = this.log.find((e) => e.runId === runId);
    return entry ? structuredClone(entry.trajectory) : [];
  }
}
```

每次智能体执行都会产生一个完整的审计条目：输入了什么、输出了什么、以及中间的工具调用和推理步骤的完整轨迹。可以按智能体、按会话或按单个运行进行查询。

### 步骤 5：ANP 风格身份验证

构建基于 DID 的身份和验证：

```typescript
// 验证方法：公钥和相关元数据
type VerificationMethod = {
  id: string;
  type: string;
  controller: string;
  publicKeyDer: string;
};

// DID 文档：W3C 去中心化身份文档
type DIDDocument = {
  id: string;
  verificationMethod: VerificationMethod[];
  authentication: string[];
  keyAgreement: string[];
  humanAuthorization: string[];
  service: { id: string; type: string; serviceEndpoint: string }[];
};

// 智能体身份：DID + 密钥对
type AgentIdentity = {
  did: string;
  document: DIDDocument;
  privateKey: crypto.KeyObject;
  publicKey: crypto.KeyObject;
};

// 身份注册表：管理 DID 文档的发布和验证
class IdentityRegistry {
  private documents: Map<string, DIDDocument> = new Map();

  // 发布 DID 文档
  publish(doc: DIDDocument) {
    this.documents.set(doc.id, doc);
  }

  // 解析 DID 到文档
  resolve(did: string): DIDDocument | undefined {
    return this.documents.get(did);
  }

  // 验证签名
  verify(did: string, signature: string, payload: string): boolean {
    const doc = this.documents.get(did);
    if (!doc) return false;

    const authKeyIds = doc.authentication;
    const authKeys = doc.verificationMethod.filter((vm) =>
      authKeyIds.includes(vm.id)
    );

    for (const key of authKeys) {
      const publicKey = crypto.createPublicKey({
        key: Buffer.from(key.publicKeyDer, "base64"),
        format: "der",
        type: "spki",
      });
      const isValid = crypto.verify(
        null,
        Buffer.from(payload),
        publicKey,
        Buffer.from(signature, "hex")
      );
      if (isValid) return true;
    }
    return false;
  }

  // 检查特定密钥是否需要人工授权
  requiresHumanAuth(did: string, operationKeyId: string): boolean {
    const doc = this.documents.get(did);
    if (!doc) return false;
    return doc.humanAuthorization.includes(operationKeyId);
  }
}

// 创建新的智能体身份
function createIdentity(domain: string, agentName: string): AgentIdentity {
  const did = `did:wba:${domain}:agent:${agentName}`;
  const { publicKey, privateKey } = crypto.generateKeyPairSync("ed25519");

  const publicKeyDer = publicKey
    .export({ format: "der", type: "spki" })
    .toString("base64");

  const keyId = `${did}#key-1`;
  const encKeyId = `${did}#key-x25519-1`;

  const document: DIDDocument = {
    id: did,
    verificationMethod: [
      {
        id: keyId,
        type: "Ed25519VerificationKey2020",
        controller: did,
        publicKeyDer,
      },
      {
        id: encKeyId,
        type: "X25519KeyAgreementKey2019",
        controller: did,
        publicKeyDer,
      },
    ],
    authentication: [keyId],
    keyAgreement: [encKeyId],
    humanAuthorization: [],
    service: [
      {
        id: `${did}#agent-description`,
        type: "AgentDescription",
        serviceEndpoint: `https://${domain}/agents/${agentName}/ad.json`,
      },
    ],
  };

  return { did, document, privateKey, publicKey };
}

// 对负载进行签名
function signPayload(identity: AgentIdentity, payload: string): string {
  return crypto
    .sign(null, Buffer.from(payload), identity.privateKey)
    .toString("hex");
}
```

这镜像了真实的 ANP 身份模型：智能体拥有 DID 文档，包含独立的身份验证、密钥协商和人工授权密钥。`IdentityRegistry` 模拟 DID 解析（在生产中这将是通过 HTTP 获取智能体域名的文档）。

### 步骤 6：协议网关

将所有四个协议连接到一个统一系统中：

```mermaid
graph LR
    REQ[Incoming Request] --> ANP_V{ANP: Verify DID}
    ANP_V -->|Valid| A2A_D{A2A: Discover Agent}
    ANP_V -->|Invalid| REJECT[Reject]
    A2A_D -->|Found| ACP_A[ACP: Audit Run]
    A2A_D -->|Not Found| REJECT
    ACP_A --> A2A_T[A2A: Create Task]
    A2A_T --> RESULT[Task + Audit Entry]

    style ANP_V fill:#d1fae5,stroke:#059669
    style A2A_D fill:#dbeafe,stroke:#2563eb
    style ACP_A fill:#fef3c7,stroke:#d97706
    style A2A_T fill:#dbeafe,stroke:#2563eb
```

```typescript
// 协议网关：统一 ANP、A2A、ACP 和身份验证
class ProtocolGateway {
  private registry: AgentRegistry;
  private taskManager: TaskManager;
  private auditRunner: AuditableRunner;
  private identityRegistry: IdentityRegistry;

  constructor(
    registry: AgentRegistry,
    taskManager: TaskManager,
    auditRunner: AuditableRunner,
    identityRegistry: IdentityRegistry
  ) {
    this.registry = registry;
    this.taskManager = taskManager;
    this.auditRunner = auditRunner;
    this.identityRegistry = identityRegistry;
  }

  // 委派任务：验证身份 -> 发现智能体 -> 审计 -> 创建任务
  async delegateTask(
    fromDid: string,
    signature: string,
    targetAgent: string,
    message: AgentMessage,
    sessionId?: string
  ): Promise<{ task: Task; audit: AuditEntry } | { error: string }> {
    // 1. ANP：验证调用者身份
    if (!this.identityRegistry.verify(fromDid, signature, message.id)) {
      return { error: "Identity verification failed" };
    }

    // 2. A2A：发现目标智能体
    const card = this.registry.resolve(targetAgent);
    if (!card) {
      return { error: `Agent ${targetAgent} not found in registry` };
    }

    // 3. ACP：审计执行
    const audit = await this.auditRunner.run(
      targetAgent,
      [message],
      sessionId
    );
    // 4. A2A：创建任务
    const task = await this.taskManager.sendMessage(targetAgent, message);

    return { task, audit };
  }

  // 通过技能标签发现并委派
  discoverAndDelegate(
    fromDid: string,
    signature: string,
    skillTag: string,
    message: AgentMessage
  ): Promise<{ task: Task; audit: AuditEntry } | { error: string }> {
    const candidates = this.registry.discoverBySkillTag(skillTag);
    if (candidates.length === 0) {
      return Promise.resolve({
        error: `No agents found with skill tag: ${skillTag}`,
      });
    }
    return this.delegateTask(
      fromDid,
      signature,
      candidates[0].name,
      message
    );
  }
}
```

网关在一次调用中做四件事：
1. **ANP**：通过 DID 签名验证调用者的身份
2. **A2A**：发现目标智能体并检查能力
3. **ACP**：在带有轨迹的审计追踪中包装执行
4. **A2A**：创建具有完整生命周期跟踪的任务

### 步骤 7：将它们全部连接起来

```typescript
// 协议演示：展示所有四个协议如何协同工作
async function protocolDemo() {
  const registry = new AgentRegistry();
  // 注册研究员智能体
  registry.register({
    name: "researcher",
    description: "Searches and summarizes findings",
    version: "1.0.0",
    url: "https://researcher.local/a2a/v1",
    capabilities: { streaming: true, pushNotifications: false },
    defaultInputModes: ["text/plain"],
    defaultOutputModes: ["text/plain", "application/json"],
    skills: [
      {
        id: "web-research",
        name: "Web Research",
        description: "Searches the web",
        tags: ["research", "search", "summarization"],
        inputModes: ["text/plain"],
        outputModes: ["application/json"],
      },
    ],
  });
  // 注册编码员智能体
  registry.register({
    name: "coder",
    description: "Writes code from specs",
    version: "1.0.0",
    url: "https://coder.local/a2a/v1",
    capabilities: { streaming: false, pushNotifications: false },
    defaultInputModes: ["text/plain", "application/json"],
    defaultOutputModes: ["text/plain"],
    skills: [
      {
        id: "code-gen",
        name: "Code Generation",
        description: "Generates code",
        tags: ["coding", "generation"],
        inputModes: ["text/plain", "application/json"],
        outputModes: ["text/plain"],
      },
    ],
  });

  const taskManager = new TaskManager();
  const auditRunner = new AuditableRunner();

  const researchTrajectory: TrajectoryEntry[] = [];

  // 注册研究员任务处理器
  taskManager.registerHandler(
    "researcher",
    async function* (task, message) {
      yield {
        kind: "statusUpdate" as const,
        taskId: task.id,
        status: { state: "working" as const, timestamp: Date.now() },
      };

      // 记录研究步骤
      researchTrajectory.push({
        reasoning: "Searching for React 19 documentation",
        toolName: "web_search",
        toolInput: { query: "React 19 compiler features" },
        toolOutput: {
          results: ["react.dev/blog/react-19", "github.com/react/react"],
        },
        timestamp: Date.now(),
      });

      researchTrajectory.push({
        reasoning: "Extracting key findings from search results",
        toolName: "doc_analysis",
        toolInput: { url: "react.dev/blog/react-19" },
        toolOutput: {
          summary:
            "React 19 compiler auto-memoizes, no manual useMemo needed",
        },
        timestamp: Date.now(),
      });

      // 产生研究结果工件
      yield {
        kind: "artifactUpdate" as const,
        taskId: task.id,
        artifact: {
          id: crypto.randomUUID(),
          name: "research-results",
          parts: [
            {
              kind: "data" as const,
              data: {
                findings: [
                  "React 19 compiler auto-memoizes components",
                  "No more manual useMemo/useCallback needed",
                  "Compiler runs at build time, not runtime",
                ],
                sources: ["react.dev/blog/react-19"],
              },
              mediaType: "application/json",
            },
          ],
        },
        append: false,
        lastChunk: true,
      };

      yield {
        kind: "statusUpdate" as const,
        taskId: task.id,
        status: { state: "completed" as const, timestamp: Date.now() },
      };
    }
  );

  // 注册研究员审计处理器
  auditRunner.registerAgent("researcher", async () => ({
    output: [
      textMessage("agent", "React 19 compiler auto-memoizes components"),
    ],
    trajectory: researchTrajectory,
  }));

  const identityRegistry = new IdentityRegistry();

  // 创建智能体身份
  const coderIdentity = createIdentity("coder.local", "coder");
  const researcherIdentity = createIdentity("researcher.local", "researcher");

  identityRegistry.publish(coderIdentity.document);
  identityRegistry.publish(researcherIdentity.document);

  const gateway = new ProtocolGateway(
    registry,
    taskManager,
    auditRunner,
    identityRegistry
  );

  // 演示输出
  console.log("=== Protocol Demo ===\n");   // 协议演示

  console.log("1. Agent Discovery (A2A)");  // 智能体发现
  const researchAgents = registry.discoverBySkillTag("research");
  console.log(
    `   Found ${researchAgents.length} agent(s):`,
    researchAgents.map((a) => a.name)
  );

  console.log("\n2. Identity Verification (ANP)");  // 身份验证
  const message = textMessage("user", "Research React 19 compiler features");
  const signature = signPayload(coderIdentity, message.id);
  const verified = identityRegistry.verify(
    coderIdentity.did,
    signature,
    message.id
  );
  console.log(`   Coder DID: ${coderIdentity.did}`);
  console.log(`   Signature verified: ${verified}`);

  console.log("\n3. Task Delegation (A2A + ACP + ANP)");  // 任务委派
  const result = await gateway.delegateTask(
    coderIdentity.did,
    signature,
    "researcher",
    message,
    "session-001"
  );

  if ("error" in result) {
    console.log(`   Error: ${result.error}`);
    return;
  }

  console.log(`   Task ID: ${result.task.id}`);
  console.log(`   Task state: ${result.task.status.state}`);
  console.log(`   Artifacts: ${result.task.artifacts.length}`);

  console.log("\n4. Audit Trail (ACP)");  // 审计追踪
  console.log(`   Run ID: ${result.audit.runId}`);
  console.log(`   Status: ${result.audit.status}`);
  console.log(`   Trajectory steps: ${result.audit.trajectory.length}`);
  for (const step of result.audit.trajectory) {
    console.log(`     - ${step.reasoning}`);
    if (step.toolName) {
      console.log(`       Tool: ${step.toolName}`);
    }
  }

  console.log("\n5. Full Audit Log");  // 完整审计日志
  const fullLog = auditRunner.getFullAuditLog();
  console.log(`   Total runs: ${fullLog.length}`);
  for (const entry of fullLog) {
    const duration = entry.completedAt
      ? `${entry.completedAt - entry.startedAt}ms`
      : "in-progress";
    console.log(`   ${entry.agentName}: ${entry.status} (${duration})`);
  }
}

protocolDemo().catch((err) => {
  console.error("Protocol demo failed:", err);
  process.exitCode = 1;
});
```

## 可能出现的问题（What Goes Wrong）

协议解决了快乐路径。以下是生产环境中会出问题的地方：

**模式漂移（Schema drift）。** 智能体 A 发布了一个宣传 `application/json` 输出的 Agent Card。但 JSON 模式在版本之间发生了变化。智能体 B 解析旧格式并得到垃圾数据。修复方法：对你的技能和输出模式进行版本控制。A2A 规范支持 Agent Card 上的 `version` 正是出于这个原因。

**状态机违规（State machine violations）。** 一个智能体处理器产生了 `completed` 事件，然后试图产生更多工件。任务是不可变的。你的代码要么静默丢弃更新，要么抛出异常。修复方法：在产生事件前检查终止状态。上面的 `TaskManager` 通过在终止状态后使用 `break` 来强制执行这一点。

**信任解析失败（Trust resolution failures）。** 智能体 A 试图验证智能体 B 的 DID，但智能体 B 的域名宕机了。DID 文档无法获取。你是故障开放（接受未验证的智能体）还是故障关闭（拒绝一切）？ANP 建议在最小信任原则下故障关闭。

**轨迹膨胀（Trajectory bloat）。** ACP 轨迹日志功能强大但昂贵。一个进行 200 次工具调用的复杂智能体会产生巨大的审计条目。修复方法：以可配置的详细级别记录轨迹。为合规性记录工具名称和 IO，对于非受监管的工作负载跳过推理步骤。

**发现惊群（Discovery thundering herd）。** 50 个智能体在启动时同时查询 `GET /agents`。修复方法：使用 TTL 缓存 Agent Card，错开发现间隔，或使用基于推送的注册而不是轮询。

## 使用（Use It）

### 真实实现

**A2A** 是最成熟的。Google 的[官方规范](https://github.com/google/A2A)在 Linux Foundation 下开源。提供 Python 和 TypeScript SDK。如果你的智能体需要动态发现和协作，从这里开始。

**ACP** 正在合并到 A2A。IBM 的 [BeeAI 项目](https://github.com/i-am-bee/acp)创建了 ACP 作为 REST 优先的替代方案，但轨迹元数据概念正在被吸收到 A2A 生态系统中。即使你使用 A2A 作为传输层，也要使用 ACP 模式（轨迹日志、运行生命周期）。

**ANP** 是最实验性的。[社区仓库](https://github.com/agent-network-protocol/AgentNetworkProtocol)有一个 Python SDK (AgentConnect)。元协议协商概念是真正新颖的。值得关注跨组织智能体部署。

**MCP** 已经在阶段 13 中介绍过。如果你希望智能体使用工具，MCP 是标准。

### 选择正确的协议

```mermaid
graph TD
    START{Do agents need<br/>to use tools?}
    START -->|Yes| MCP_R[Use MCP]
    START -->|No| TALK{Do agents need to<br/>talk to each other?}
    TALK -->|No| NONE[You don't need<br/>a protocol]
    TALK -->|Yes| AUDIT{Need audit trails<br/>for compliance?}
    AUDIT -->|Yes| ACP_R[A2A + ACP<br/>trajectory patterns]
    AUDIT -->|No| ORG{All agents<br/>within your org?}
    ORG -->|Yes| A2A_R[A2A<br/>Agent Cards + Tasks]
    ORG -->|No| INFRA{Shared<br/>infrastructure?}
    INFRA -->|Yes| BROKER[A2A + message broker]
    INFRA -->|No| ANP_R[ANP + A2A<br/>DID verification]

    style MCP_R fill:#d1fae5,stroke:#059669
    style A2A_R fill:#dbeafe,stroke:#2563eb
    style ACP_R fill:#fef3c7,stroke:#d97706
    style ANP_R fill:#f3e8ff,stroke:#7c3aed
    style BROKER fill:#e0e7ff,stroke:#4338ca
```

## 交付（Ship It）

本课程产出：
- `code/main.ts` -- 所有四种协议模式的完整实现
- `outputs/prompt-protocol-selector.md` -- 帮助为你的系统选择协议的提示词

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| MCP | "AI 工具的协议" | 用于智能体发现和使用工具的客户端-服务器协议。智能体到工具，非智能体到智能体。 |
| A2A | "Google 的智能体协议" | 用于 Linux Foundation 下智能体协作的对等协议。通过 Agent Cards 发现，9 状态任务生命周期，通过 SSE 流式传输。支持 JSON-RPC、REST 和 gRPC 绑定。 |
| ACP | "企业智能体消息传递" | IBM/BeeAI 的 REST API，用于带有 TrajectoryMetadata 的智能体运行：每个响应携带完整的推理链和工具调用。正在合并到 A2A。 |
| ANP | "去中心化智能体身份" | 使用 `did:wba`（DID）进行加密身份、HPKE 进行 E2EE 以及 AI 驱动的元协议协商的社区协议，适用于从未见过面的智能体。 |
| Agent Card | "智能体的名片" | 位于 `/.well-known/agent-card.json` 的 JSON 文档，描述技能、支持的 MIME 类型、安全方案和协议绑定。 |
| DID | "去中心化 ID" | W3C 标准，用于托管在智能体自己域名上的加密可验证身份。ANP 使用 `did:wba` 方法。 |
| TrajectoryMetadata | "审计收据" | ACP 的机制，将推理步骤、工具调用及其输入/输出附加到每个智能体响应。 |
| Meta-protocol | "智能体协商如何通信" | ANP 的方法，智能体使用自然语言动态就数据格式达成一致，然后生成代码来处理它们。 |
| Task | "工作单元" | A2A 的有状态对象，从提交到完成跟踪工作。到达终止状态后不可变。 |

## 延伸阅读（Further Reading）

- [Google A2A specification](https://github.com/google/A2A) -- 官方规范和 SDK（v1.0.0，Linux Foundation）
- [IBM/BeeAI ACP specification](https://github.com/i-am-bee/acp) -- OpenAPI 3.1 规范，用于智能体运行和轨迹元数据
- [Agent Network Protocol](https://github.com/agent-network-protocol/AgentNetworkProtocol) -- 基于 DID 的身份、E2EE、元协议协商
- [Model Context Protocol docs](https://modelcontextprotocol.io/) -- Anthropic 的 MCP 规范（在阶段 13 中介绍）
- [W3C Decentralized Identifiers](https://www.w3.org/TR/did-core/) -- 支撑 ANP 的身份标准
- [RFC 9180 (HPKE)](https://www.rfc-editor.org/rfc/rfc9180) -- ANP 用于 E2EE 的加密方案
- [FIPA Agent Communication Language](http://www.fipa.org/specs/fipa00061/SC00061G.html) -- 现代智能体协议的学术前身



---

# 16-multi-agent-and-swarms/04-primitive-model

# 多智能体原语模型（The Multi-Agent Primitive Model）

> 2026 年发布的每一个多智能体框架——AutoGen、LangGraph、CrewAI、OpenAI Agents SDK、Microsoft Agent Framework——都是一个四维设计空间中的一个点。四个原语，仅此而已：智能体（agent）、交接（handoff）、共享状态（shared state）、编排器（orchestrator）。本课程从零构建它们，在一个玩具系统上运行所有四个，然后将每个主要框架映射到相同的轴上，这样你就能用一段话读懂任何新发布。

**类型：** 学习（Learn）
**语言：** Python（标准库）
**前置条件：** 阶段 14（智能体工程，Agent Engineering），阶段 16 · 01（为什么需要多智能体？Why Multi-Agent）
**时间：** ~60 分钟

## 问题（Problem）

每六个月就会有一个新的多智能体框架发布。2023 年的 AutoGen。2024 年的 CrewAI。2024 年的 LangGraph 和 OpenAI Swarm。2025 年 4 月的 Google ADK。2026 年 2 月的 Microsoft Agent Framework RC。每篇新闻稿都声称是"正确的抽象"。

如果你一次只学一个，你会筋疲力尽。API 看起来不同。文档对"智能体"的定义不一致。一个框架称其共享内存为"黑板"（blackboard），另一个称其为"消息池"（message pool），第三个称其为"StateGraph"。你会开始怀疑这个领域只是在原地打转。

其实不是。在营销的表面下，四个原语是稳定的。一次学会，然后可以用一段话读懂任何新框架。

## 概念（Concept）

### 四个原语（The four primitives）

1. **Agent（智能体）** ——一个系统提示词加上一个工具列表。无状态；每次运行都从其系统提示词和当前消息历史开始。
2. **Handoff（交接）** ——从一个智能体到另一个智能体的结构化控制转移。在机制上，是一个返回新智能体的工具调用，或是一个跟随条件的图边。
3. **Shared state（共享状态）** ——多个智能体可以读取（有时写入）的任何数据结构。消息池、黑板、键值存储、向量记忆。
4. **Orchestrator（编排器）** ——决定下一个谁说话的人。选项：显式图（确定性）、LLM 说话者选择器（软性）、最后一个说话者的交接调用（OpenAI Swarm），或队列上的调度器（swarm 架构）。

这就是整个设计空间。每个框架为每个轴选择默认值；其余的是表面语法。

### 每个 2026 框架如何映射到它

| 框架 | 智能体 | 交接 | 共享状态 | 编排器 |
|-----------|-------|---------|--------------|--------------|
| OpenAI Swarm / Agents SDK | `Agent(instructions, tools)` | 工具返回 Agent | 调用者的问题 | LLM 的下一个交接调用 |
| AutoGen v0.4 / AG2 | `ConversableAgent` | GroupChat 上的说话者选择器 | 消息池 | 选择器函数（LLM 或轮询） |
| CrewAI | `Agent(role, goal, backstory)` | `Process.Sequential / Hierarchical` | 任务输出链接 | 管理器 LLM 或静态顺序 |
| LangGraph | 节点函数 | 图边 + 条件 | `StateGraph` reducer | 图，确定性的 |
| Microsoft Agent Framework | 智能体 + 编排模式 | 模式特定 | 线程 / 上下文 | 模式特定 |
| Google ADK | 智能体 + A2A 卡片 | A2A 任务 | A2A 工件 | 主机决定 |

表面差异看起来很大。底层：相同的四个旋钮。

### 为什么这很重要（Why this matters）

一旦你看到了原语，框架比较就变成了一个简短的检查清单：

- 编排器是否信任 LLM 来路由（Swarm），还是将路由固定在代码中（LangGraph）？
- 共享状态是完整历史（GroupChat）还是投影的（StateGraph reducer）？
- 智能体能否修改彼此的提示词（CrewAI manager），还是只能交接（Swarm）？

这三个问题回答了 80% 的哪个框架适合给定问题。你不再寻找"最好的多智能体框架"，而是开始为你真正关心的轴进行设计。

### 无状态的洞察（The stateless insight）

除了共享状态，每个原质都是无状态的。智能体是（提示词，工具）的函数。交接是一个函数调用。编排器是一个调度器。**系统中唯一有状态的东西是共享状态。** 这就是所有有趣的 bug 所在：记忆中毒（课程 15）、消息排序、版本控制、写入争用。

隐藏共享状态的框架（Swarm）将问题推给调用者。集中化共享状态的框架（LangGraph checkpoint、AutoGen pool）使其可检查，但将协调成本转移到共享状态实现上。

### 单个原语的解剖

#### Agent（智能体）

```
Agent = (system_prompt, tools, model, optional_name)
```

没有记忆。没有状态。具有相同系统提示词和工具的两个智能体是可互换的。所有看起来像每个智能体状态的东西实际上都在共享状态或交接协议中。

#### Handoff（交接）

```
Handoff = (from_agent, to_agent, reason, payload)
```

三种实现占主导地位：

- **函数返回**——工具返回下一个智能体。这是 OpenAI Swarm 模式。智能体在其工具模式中携带路由。
- **图边**——LangGraph。边是声明式的。LLM 产生一个值；一个条件选择下一个节点。
- **说话者选择**——AutoGen GroupChat。一个选择器函数（有时本身就是一个 LLM 调用）读取池子并选择下一个说话者。

#### Shared state（共享状态）

```
SharedState = { messages: [], artifacts: {}, context: {} }
```

至少是一个消息列表。通常更多：结构化工件（CrewAI Task outputs）、类型化上下文（LangGraph reducers）、外部记忆（MCP、向量数据库）。

两种拓扑：**完整池**（每个智能体看到每条消息）和**投影式**（智能体看到角色限定的视图）。完整池简单但扩展性差。投影式可扩展但需要前期的模式设计。

#### Orchestrator（编排器）

```
Orchestrator = ({state, last_speaker}) -> next_agent
```

四种风格：

- **静态**——图在构建时固定（LangGraph 确定性、CrewAI Sequential）。
- **LLM 选择**——LLM 读取池子并选择下一个说话者（AutoGen、CrewAI Hierarchical）。
- **交接驱动**——当前智能体通过调用交接工具来决定（Swarm）。
- **队列驱动**——工作者从共享队列中拉取；没有显式的下一个说话者（swarm 架构、Matrix）。

### 框架之间变化的是什么

一旦原语固定，其余的设计决策是：

- **记忆策略**——临时 vs 持久检查点（LangGraph checkpointer）。
- **安全边界**——谁能批准交接（人在回路中，human-in-the-loop）。
- **成本核算**——每个智能体的 token 预算。
- **可观测性**——跟踪交接、持久化状态以便重放。

所有这些都可以在原语之上实现。没有一个是新的原语。

## 构建（Build It）

`code/main.py` 用约 150 行标准库 Python 实现了四个原语。没有真正的 LLM——每个智能体都是一个脚本策略，这样重点保持在协调结构上。

文件导出：

- `Agent` ——名称、系统提示词、工具、策略函数的数据类。
- `Handoff` ——返回新智能体的函数。
- `SharedState` ——线程安全的消息池。
- `Orchestrator` ——三种变体：`StaticOrchestrator`、`HandoffOrchestrator`、`LLMSelectorOrchestrator`（模拟）。

演示在所有三种编排器类型上运行相同的三智能体管道（研究 -> 编写 -> 审查），并在最后打印消息池。你可以看到输出仅在*谁选择下一个*上不同；智能体和共享状态在运行之间是相同的。

运行：

```
python3 code/main.py
```

预期输出：三次编排器运行，每种模式一次。每次打印最终的消息池。交接驱动的运行如果研究员决定提前完成，则会到达更少的智能体——这就是 LLM 路由权衡的一个缩影。

## 使用（Use It）

`outputs/skill-primitive-mapper.md` 是一个技能，它读取任何多智能体代码库或框架文档，并返回四个原语的映射。在一个新框架版本上运行它，在深入阅读文档之前就能获得一段话的理解。

## 交付（Ship It）

在采用新框架之前，为其编写原语映射。如果你做不到，说明文档不完整，或者框架正在发明第五个原语（很少见——检查是否有你未见过的共享状态变体）。

将映射固定在你的架构文档中。当新团队成员加入时，先发送映射，再给 API 文档。当框架版本变化时，对映射进行差异比较，而不是变更日志。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Agent（智能体） | "带有工具的 LLM" | 一个 `(system_prompt, tools, model)` 三元组。无状态。 |
| Handoff（交接） | "控制转移" | 一个结构化调用，命名下一个智能体和可选负载。三种实现：函数返回、图边、说话者选择。 |
| Shared state（共享状态） | "记忆" / "上下文" | 多智能体系统中唯一有状态的部分。消息池或黑板。 |
| Orchestrator（编排器） | "协调器" | 决定下一个谁运行的人。静态图、LLM 选择器、交接驱动或队列驱动。 |
| Primitive（原语） | "抽象" | 每个框架参数化的四个轴之一。不是框架特性。 |
| Message pool（消息池） | "共享聊天历史" | 完整历史的共享状态。易于推理，扩展性差。 |
| Projected state（投影状态） | "限定作用域的视图" | 角色特定的共享状态视图。可扩展，需要模式设计。 |
| Speaker selection（说话者选择） | "下一个谁说话" | 编排器模式，一个函数（通常是 LLM）从组中选择下一个智能体。 |

## 延伸阅读（Further Reading）

- [OpenAI cookbook: Orchestrating Agents — Routines and Handoffs](https://developers.openai.com/cookbook/examples/orchestrating_agents) — 交接驱动编排的最清晰阐述
- [AutoGen stable docs](https://microsoft.github.io/autogen/stable/) — GroupChat + 说话者选择是 LLM 选择编排的参考
- [LangGraph workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — 图边编排和基于 reducer 的共享状态
- [CrewAI introduction](https://docs.crewai.com/en/introduction) — 角色-目标-背景故事智能体，Sequential / Hierarchical 流程
- [AG2 (community AutoGen continuation)](https://github.com/ag2ai/ag2) — Microsoft 将 v0.4 移至维护模式后的活跃 AutoGen v0.2 延续



---

# 16-multi-agent-and-swarms/05-supervisor-orchestrator-pattern

# 监督器 / 编排器-工作者模式（Supervisor / Orchestrator-Worker Pattern）

> 一个主导智能体进行规划和委派；专业化的工作者在并行上下文中执行并报告。这是 Anthropic 的研究系统（Claude Opus 4 作为主导，Sonnet 4 作为子智能体）背后的模式，在内部研究评估中比单智能体 Opus 4 高出 +90.2%。Anthropic 的工程文章报告说，BrowseComp 上 80% 的方差仅由 token 使用量解释——多智能体胜出主要是因为每个子智能体获得一个全新的上下文窗口。本课程从原语构建监督器模式，并涵盖来自生产部署的 2026 年工程经验。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib, `threading`）
**前置条件：** 阶段 16 · 04（原语模型，Primitive Model）
**时间：** ~75 分钟

## 问题（Problem）

研究是单智能体系统失败的典型任务。你问"2023 年到 2026 年之间多智能体系统发生了什么变化？"一个单智能体依次阅读五篇论文，用它们的文本填满一半上下文，然后不得不一起推理所有论文。到阅读第五篇时，它已经忘记了第一篇。它无法并行化。

监督器模式解决了这个问题：一个主导智能体规划搜索，将每个子问题委派给一个工作者，并进行综合。每个工作者在狭窄的问题上获得自己的 20 万 token 窗口。主导智能体从不看到原始论文——只看到工作者的摘要。

Anthropic 的生产研究系统报告称，在内部研究评估中比单个 Opus 4 高出 +90.2%。同一篇文章指出，BrowseComp 80% 的方差由*token 使用量*解释。每个子智能体的新上下文是主要的机制。

## 概念（Concept）

### 模式（The pattern）

```
                 ┌──────────────┐
                 │   主导智能体   │  规划、分解、
                 │   (Lead)     │  综合
                 └──┬────┬───┬──┘
                    │    │   │
            ┌───────┘    │   └───────┐
            ▼            ▼           ▼
      ┌─────────┐  ┌─────────┐  ┌─────────┐
      │ 工作者 1 │  │ 工作者 2 │  │ 工作者 3 │
      │(Worker1) │  │(Worker2) │  │(Worker3) │
      └─────────┘  └─────────┘  └─────────┘
         全新的      全新的       全新的
         上下文      上下文       上下文
```

主导智能体从不读取原始材料。工作者之间在主导进行综合之前，互相看不到对方的工作。每个箭头都是一个带着狭窄工件的交接。

### 为什么它胜出（Why it wins）

三种机制：

1. **每个子智能体的新上下文。** 探索"FIPA-ACL 遗产"的工作者不会携带主导规划时花费的 4 万 token。它为一个问题获得 20 万 token 窗口。
2. **通过提示词实现专业化。** 主导的提示词是"分解和综合"，而不是"研究"。每个工作者的提示词是狭窄的："找出 X 中发生了什么变化。"专注的提示词产生专注的输出。
3. **并行性。** 工作者并发运行。墙上时钟时间大致是 `max(worker_times) + plan + synthesis`，而不是 `sum(worker_times)`。

### 工程经验（Anthropic 2025）

Anthropic 的文章列出了一些在 2026 年仍然相关的生产经验：

- **将工作量与查询复杂性匹配。** 简单查询：一个智能体，3-10 次工具调用。复杂查询：10+ 个智能体。主导必须估计这一点，而不是调用者。
- **先广泛，后深入。** 首先分解为广泛的子问题，如果答案需要深度，再为每个子问题生成更多工作者。
- **彩虹部署（Rainbow deployments）。** 智能体是长时间运行且有状态的。传统的蓝绿部署不起作用。Anthropic 使用彩虹部署：新版本逐步推出，同时旧版本逐渐排空。
- **Token 使用量主导。** 多智能体的 token 用量约是单智能体的 15 倍。只有在任务价值证明成本合理时才运行它。

### LangGraph 的转变

LangGraph 最初发布了一个 `langgraph-supervisor` 库，带有一个高层 `create_supervisor` 辅助函数。2025 年，LangChain 将建议转向直接通过工具调用来实现监督器模式，因为工具调用能更好地控制*监督器看到什么*（上下文工程）。该库仍然可用；但文档现在推荐工具调用形式。

### 失败模式（The failure modes）

- **主导幻觉出计划。** 如果主导生成的子问题并没有真正分解真正的问题，工作者就会在错误的目标上进行精确的研究。
- **工作者过度探索。** 如果没有明确的范围边界，工作者会漂移超出其分配的子问题，污染综合步骤。
- **综合冲突。** 两个工作者返回矛盾的事实。主导必须要么重新询问（增加一轮），要么明确记录分歧。静默选择一方是最糟糕的失败：用户永远不会知道发生了分歧。

### 何时监督器是错误的

- **顺序任务。** 如果步骤 2 字面上需要步骤 1 的输出，并行不会带来任何好处。使用 pipeline（CrewAI Sequential、LangGraph 线性图）。
- **简单查询。** 单智能体处理起来更快更便宜。在生成工作者之前使用主导的"衡量工作量"检查。
- **严格确定性。** 监督器使用 LLM 选择的委派。当审计/重放比适应性更重要时，静态图更好。

## 构建（Build It）

`code/main.py` 使用 `threading` 实现了一个带有三个并行工作者的监督器。主导将查询分解为子问题，工作者在每个子问题上并发运行，主导进行综合。没有真正的 LLM——工作者被脚本化为模拟抓取和摘要。

关键结构：

- `Lead.plan(query)` 将查询拆分为 3 个子问题。
- `Worker.run(sub_q)` 返回一个伪造的摘要（在生产中可以是任何使用工具的智能体）。
- `Lead.run(query)` 在线程中启动工作者，等待它们完成，并进行综合。

运行：

```
python3 code/main.py
```

输出显示计划、带有开始/结束时间戳的并行工作者跟踪，以及最终的综合。你可以看到墙上时钟的收益：三个 0.3 秒的工作者在大约 0.35 秒内运行，而不是 0.9 秒。

## 使用（Use It）

`outputs/skill-supervisor-designer.md` 接受用户查询并产生监督器模式设计：主导系统提示词、工作者角色、子问题分解规则和综合模板。在构建新的研究型智能体系统之前使用它。

## 交付（Ship It）

部署监督器模式前的检查清单：

- **模型配对。** 主导使用推理级模型（Opus 类、`o3` 类）。工作者使用更快、更便宜的模型（Sonnet、`o4-mini`）。
- **工作者超时。** 任何超过中位运行时间 2 倍的工作者被终止；主导要么重新生成范围更窄的工作者，要么在没有它的情况下继续。
- **每个工作者的 token 上限。** 硬限制（比如说预期综合输入的 10 倍）防止失控的工作者超出预算。
- **可观测性。** 跟踪主导的计划、每个工作者的工具调用和综合。这是任何事后调试的基础。
- **彩虹部署。** 有状态的长时间运行智能体需要渐进的版本过渡，而不是热替换。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Supervisor（监督器） | "主导智能体" | 一个编排智能体，负责规划、委派和综合。不自己做工作。 |
| Worker（工作者） | "子智能体" | 由监督器调用的专注智能体，具有狭窄的范围和自己的上下文窗口。 |
| Orchestrator-worker（编排器-工作者） | "监督器模式" | 同一件事，不同的名称。2026 年的文献两者都使用。 |
| Fresh context（新上下文） | "干净的窗口" | 工作者的上下文从其系统提示词和分配的问题开始，而不是主导的历史。 |
| Rainbow deployment（彩虹部署） | "逐步推出" | 长时间运行的有状态智能体需要版本化的排空和替换，而不是蓝绿部署。 |
| Token dominance（Token 主导） | "上下文就是变量" | 根据 Anthropic 的研究，80% 的研究评估方差来自使用的总 token 数，而不是模型选择。 |
| Scale effort（衡量工作量） | "将智能体数量与复杂性匹配" | 主导估计查询难度，相应地生成 1 个或 10+ 个工作者。 |
| Synthesis conflict（综合冲突） | "工作者意见不一致" | 两个工作者返回矛盾的事实；主导必须展示分歧，而不是静默选择一个。 |

## 延伸阅读（Further Reading）

- [Anthropic engineering — How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) — 监督器模式的生产参考
- [LangGraph workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — 工具调用监督器现在是推荐形式
- [LangGraph supervisor reference](https://reference.langchain.com/python/langgraph-supervisor) — 旧版辅助函数，仍在 2026 年生产中使用
- [OpenAI cookbook — Orchestrating Agents: Routines and Handoffs](https://developers.openai.com/cookbook/examples/orchestrating_agents) — 基于交接的监督器变体



---

# 16-multi-agent-and-swarms/06-hierarchical-architecture

# 层级架构及其失败模式（Hierarchical Architecture and Its Failure Mode）

> 层级化就是监督器的嵌套。管理者智能体在子管理者之上，子管理者在工作者之上。CrewAI `Process.hierarchical` 是教科书式的版本：一个 `manager_llm` 动态委派任务并验证输出。LangGraph 的等价物是 `create_supervisor(create_supervisor(...))`。当任务是一个真实的组织架构图时，这是自然的模式。但它也是最容易崩溃为管理循环的模式——管理者智能体分配工作不当、误解子输出、或无法达成共识。顺序模式（Sequential）通常胜过它。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 05（监督器模式，Supervisor Pattern）
**时间：** ~60 分钟

## 问题（Problem）

一旦监督器模式运行顺畅，自然而然的下一步就是"如果工作者本身就是监督器呢？"团队有子团队；公司有部门的部门。层级架构反映了这一点。

问题是：LLM 管理者与人类管理者不同。人类管理者对其下属知道什么有稳定的先验知识。LLM 管理者每次都在其上下文中的内容基础上重新推理整个组织架构。该上下文中微小的漂移就会导致整个树错误分配工作。

## 概念（Concept）

### 形状（The shape）

```
                 管理者（Manager）
                 ┌─────┐
                 └──┬──┘
           ┌────────┴────────┐
           ▼                 ▼
       子管理者 A         子管理者 B
       (Sub-Mgr A)        (Sub-Mgr B)
       ┌─────┐           ┌─────┐
       └──┬──┘           └──┬──┘
         ┌┴──┬──┐          ┌┴──┐
         ▼   ▼  ▼          ▼   ▼
        W1  W2  W3        W4  W5
```

每个内部节点规划、委派和综合。只有叶子节点做工作。

### 它在哪里表现出色

- **清晰的组织映射。** 如果真正的任务是部门级的（"法务审查文档、财务审查文档、工程审查文档，然后为高管总结"），层级是显式的。
- **本地化总结。** 每个子管理者在顶级管理者看到之前综合其团队的输出。顶级管理者看到三个子管理者的摘要，而不是十五个工作者的输出。

### 它在哪里崩溃

2026 年的事后分析不断发现的三种失败模式：

1. **任务分配错误。** 管理者读取目标，幻觉出一个分解，并委派给错误的子管理者。因为子管理者顺从地处理它被给予的任务，错误只在最后的综合中才浮现——离人类本可以捕获它的地方隔了一层。
2. **输出误解。** 子管理者返回"无法验证主张 X。"顶级管理者总结为"主张 X 未确认。"含义在每一层漂移。
3. **共识循环。** 两个子管理者意见不一致；顶级管理者要求它们调和；它们重新向下委派；工作者重新运行；子管理者返回略有不同的答案；循环。CrewAI 的 `Process.hierarchical` 通过步骤限制来防范这一点，但限制本身现在是一个超参数。

### 决定性问题

顺序（线性 pipeline）与层级：你的任务实际上有独立的子团队，还是它是一个假装成树形结构的线性流程？如果是后者，使用顺序。如果是前者，使用层级但要预算显式的协调规则。

### CrewAI 的实现

`Process.hierarchical` 将管理者 LLM 连接到专业团队之上。管理者：

- 接收顶级任务，
- 将子任务分配给团队，
- 评估团队输出，
- 决定是接受、重新委派还是迭代。

文档：https://docs.crewai.com/en/introduction（在核心概念下查找"Hierarchical Process"）。

### LangGraph 的实现

LangGraph 使用嵌套的 `create_supervisor` 调用。内部的监督器有自己的图；外部的监督器将内部图视为一个不透明节点。这在调试方面比 CrewAI 更清晰（你可以单独逐步执行每个图），但更难表达树结构的动态重塑。

参考：https://reference.langchain.com/python/langgraph-supervisor。

## 构建（Build It）

`code/main.py` 运行一个 3 层层级：

- 顶级管理者：将任务拆分为"工程"和"法务"分支，
- 工程子管理者：拆分为"前端"和"后端"工作者，
- 法务子管理者：一个工作者。

演示对比了快乐路径（大家都同意）和一个**扰动路径**，其中顶级管理者的分解错误地将"法务"标记为"财务"，并观察错误级联——子管理者顺从地做财务工作，顶级综合器报告财务发现，原始的法务问题没有得到回答。

运行：

```
python3 code/main.py
```

输出显示两条路径，并排清晰对比"被问的是什么"与"交付的是什么"。

## 使用（Use It）

`outputs/skill-hierarchy-fitness.md` 评估给定任务是否应该使用层级、顺序或扁平监督器。输入：任务描述、组织架构、协调预算。输出：模式推荐以及需要防范的特定失败模式。

## 交付（Ship It）

如果你交付层级架构：

- **将树深度限制在 2。** 三层已经将大多数错误隐藏在可观测性之外。
- **显式的协调预算。** 设置顶级管理者必须提交前的最大轮数。通常为 2。
- **每个综合的来源追溯。** 每个节点的摘要必须引用产生它的叶子输出。
- **对分解漂移发出警报。** 记录管理者每一步的分解；与用户查询进行差异比较。如果分解不再覆盖查询，触发警报。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Hierarchical（层级） | "组织架构图模式" | 监督器之上还有监督器；只有叶子节点做工作。 |
| Manager LLM（管理者 LLM） | "老板" | 在内部节点上分解、分配和验证的 LLM。 |
| Decomposition drift（分解漂移） | "老板跑偏了" | 顶级管理者的拆分不再覆盖原始问题。 |
| Reconciliation loop（协调循环） | "无尽的会议" | 子管理者意见不一致；顶级重新委派；工作者重新运行；循环直到预算耗尽。 |
| Depth-2 ceiling（深度-2 上限） | "不要超过 2 层深度" | 经验性护栏：3+ 层会崩溃可观测性。 |
| Canary question（金丝雀问题） | "每一层的地面真相" | 一个始终被问及原始查询不变的工作者，用于检测漂移。 |
| Provenance chain（来源链） | "谁说了什么" | 从每个综合追溯到产生它的叶子输出。 |

## 延伸阅读（Further Reading）

- [CrewAI introduction — Process.hierarchical](https://docs.crewai.com/en/introduction) — 带管理者 LLM 的教科书式层级
- [LangGraph supervisor reference](https://reference.langchain.com/python/langgraph-supervisor) — 通过 `create_supervisor` 嵌套监督器
- [Anthropic engineering — Research system](https://www.anthropic.com/engineering/multi-agent-research-system) — Anthropic 为什么故意选择扁平监督器而不是层级
- [Cemri et al. — Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) — MAST 分类法；协调失败部分记录了分解漂移



---

# 16-multi-agent-and-swarms/07-society-of-mind-debate

# 心智社会与多智能体辩论（Society of Mind and Multi-Agent Debate）

> Minsky 1986 年的前提——智能是一个专家社会——每十年被重新发现一次。2023 年 Du 等人将其转化为一个具体的算法：多个 LLM 实例提出答案、阅读彼此的答案、批评、更新。经过 N 轮，它们在一个共识上收敛，在六个推理和事实性任务上超越了零样本 CoT（思维链）和反思（reflection）。两个发现很重要：**多个智能体**和**多轮**各自独立地贡献。社会胜过了单智能体独白；多轮交流胜过了单轮投票。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 04（原语模型，Primitive Model）
**时间：** ~60 分钟

## 问题（Problem）

自一致性（Self-consistency）——从一个模型多次采样并取多数答案——是你能够附加的最便宜的推理改进。它有效，但很快就会饱和。你可以将样本翻倍，但看不到另一个有意义的跳跃。

辩论打破了饱和。不是来自一个模型的 N 个独立样本，而是 N 个智能体阅读彼此的推理并修订。样本之间的相关性降低（它们不再是独立同分布的），而且收敛点通常是在独立同分布投票自信地错误时是正确的。

## 概念（Concept）

### Du 等人 2023 年的算法

来自 arXiv:2305.14325（ICML 2024）：

1. N 个智能体各自产生对问题的初始答案。
2. 对于轮次 r = 2..R：每个智能体被显示其他智能体在轮次 r-1 的答案，并被要求"考虑到这些，给出你更新后的答案。"
3. 在 R 轮之后，对最终答案进行多数投票。

该论文在 MMLU、GSM8K、传记、MATH 和事实性基准上进行测试。辩论始终优于 CoT 和自我反思（Self-Reflection）。

### 两个独立的旋钮

来自同一篇论文的消融实验：

- **仅智能体数量**（1 轮，N 个的多数投票）在大多数任务上胜过单智能体，但会达到平台期。
- **仅轮次数量**（1 个智能体看到自己之前的推理）几乎没有帮助——反思已知的弱点。
- **两者结合**产生了巨大的跳跃。多个智能体之间的多轮交流驱动了收益。

### 为什么它有效

两种机制：

1. **接触分歧。** 当一个智能体看到另一个智能体的推理链得出不同的结论时，它必须要么证明自己正确，要么更新。无论哪种方式，第 r+1 轮的上下文比第 r 轮更丰富。
2. **相关误差减少。** 在自一致性中，所有样本来自同一个模型，所以误差是相关的——你平均出一个自信地错误的答案。不同的模型或不同的种子去相关。不同的*辩论观点*进一步去相关。

### 异质性辩论（Heterogeneous debate）

A-HMAD 和相关的后续工作为不同的智能体使用*不同的基础模型*。Llama + Claude + GPT 辩论减少了单一文化崩溃（课程 26），因为一个模型家族的相关误差不被其他家族共享。

缺点：参与辩论的弱模型可能将共识拖向其错误的答案（参见"Should we be going MAD?"，arXiv:2311.17371）。

### NLSOM——129 个智能体的扩展

Zhuge 等人（"Mindstorms in Natural Language-Based Societies of Mind，" arXiv:2305.17066）将这个想法扩展到 129 个成员的社会。结果是：专业化和自组织随着规模出现，并且系统在诸如视觉问答等任务上优于单智能体。

### 失败模式

- **谄媚级联（Sycophancy cascade）。** 所有智能体都 defer 给听起来最自信的智能体。辩论崩溃为最大声的声音。提示词设定对抗性角色（"一个智能体必须论证相反立场"）有帮助。
- **主题漂移（Topic drift）。** 多轮辩论从原始问题漂移。缓解措施：每轮重新注入问题。
- **计算量爆炸（Compute blowup）。** N 个智能体 × R 轮 = N·R 次 LLM 调用，每次的上下文都在增长。一个 5 智能体、5 轮的辩论是 25 次调用，上下文在不断增长。每个问题的成本可能超过单次 CoT 调用的 10 倍。

## 构建（Build It）

`code/main.py` 在一个数学问题上运行一个 3 智能体 × 3 轮的辩论，每个智能体从一个不同的（可能是错误的）答案开始。智能体是脚本化的——每个"更新"通过按脚本化的置信度加权平均邻居的答案来工作。收敛在逐轮日志中可见。

演示显示了两个关键效果：

- 单轮交流使智能体更接近正确答案。
- 超过第 2 轮的额外轮次显示出递减的收益（与 Du 等人的平台期一致）。

运行：

```
python3 code/main.py
```

## 使用（Use It）

`outputs/skill-debate-configurator.md` 为新任务配置辩论：智能体数量、轮数、异质性（同模型 vs 混合）、角色分配（对称 vs 一个对抗）。它还在你运行之前估计 token 成本。

## 交付（Ship It）

如果你交付辩论：

- **将轮数限制在 3。** Du 等人显示 3 轮捕获了大部分收益。更多是成本，不是质量。
- **将智能体数量限制在 5。** 超过 5，上下文膨胀和成本占主导。
- **默认异质性。** 池中至少有两个不同的基础模型。
- **对抗性槽位。** 一个智能体无论如何都提示其反对。打破谄媚。
- **记录每一轮。** 隐藏中间轮的辩论系统无法被调试或审计。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Society of Mind（心智社会） | "Minsky 的想法" | 智能作为交互的专业化组件；1986 年的框架现在通过 LLM 辩论操作化。 |
| Multi-agent debate（多智能体辩论） | "智能体争论" | N 个智能体提出、相互批评、经过 R 轮修订、多数投票。 |
| Consensus（共识） | "它们达成一致" | 不是认知上的真理——只是多数答案上的比例。可能是自信地错误的。 |
| Rounds（轮次） | "交流步骤" | 一轮 = 每个智能体阅读其他智能体的意见并更新一次。 |
| Heterogeneous debate（异质性辩论） | "混合模型家族" | 使用不同的基础模型来去相关误差。 |
| Sycophancy cascade（谄媚级联） | "每个人都同意最大声的那个" | 辩论失败，智能体 defer 给最自信的智能体，无论正确性如何。 |
| NLSOM | "129 个智能体的社会" | 自然语言心智社会；Zhuge 等人的规模化版本。 |
| Correlated error（相关误差） | "同一模型，同一个 bug" | 自一致性饱和的原因；跨不同观点的辩论去相关。 |

## 延伸阅读（Further Reading）

- [Du et al. — Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://arxiv.org/abs/2305.14325) — 参考论文，ICML 2024
- [Zhuge et al. — Mindstorms in Natural Language-Based Societies of Mind](https://arxiv.org/abs/2305.17066) — 129 个智能体的 NLSOM
- [Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs](https://arxiv.org/abs/2311.17371) — 辩论变体基准测试
- [Debate project page](https://composable-models.github.io/llm_debate/) — Du 等人的代码、演示和消融细节



---

# 16-multi-agent-and-swarms/08-role-specialization

# 角色专业化——规划者、批评者、执行者、验证者（Role Specialization — Planner, Critic, Executor, Verifier）

> 2026 年最常见的多智能体分解：一个智能体规划，一个执行，一个批评或验证。MetaGPT（arXiv:2308.00352）将其形式化为编码成角色提示词的 SOP（标准操作规程）——产品经理、架构师、项目经理、工程师、QA 工程师——遵循 `Code = SOP(Team)`。ChatDev（arXiv:2307.07924）通过带有"沟通式去幻觉"（communicative dehallucination）的"聊天链"（chat chain）链接设计师、程序员、审查员、测试员。验证者是承重的：Cemri 等人（MAST, arXiv:2503.13657）显示，每个多智能体失败都可以追溯到缺失或损坏的验证。PwC 报告称，在 CrewAI 中结构化验证循环带来了 7 倍的准确率提升（10% → 70%）。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 04（原语模型，Primitive Model），阶段 16 · 05（监督器，Supervisor）
**时间：** ~60 分钟

## 问题（Problem）

通用的多智能体系统产生通用的输出。三个编码员在一个群聊中编写三种风格相同的平庸代码。你可以添加更多智能体，添加更多轮次，但仍然无法跨越质量门槛。

解决方法不是更多的智能体——而是*不同的*智能体。分配不同的角色。给批评者提供规划者没有的工具。给验证者一个客观的测试套件。现在系统内部有了带有基于事实的纠正的分歧，而不仅仅是并行猜测。

## 概念（Concept）

### 四个规范角色（The four canonical roles）

**规划者（Planner）。** 读取目标，生成步骤列表或规格。工具：知识检索、文档。输出：结构化计划。

**执行者（Executor）。** 一次读取一个计划步骤，产生工件。工具：实际的工作工具（代码编译器、shell、API 客户端）。输出：工件。

**批评者（Critic）。** 读取执行者的输出与规划者的意图进行对照。工具：对工件的只读访问、静态分析。输出：接受/拒绝并附理由。

**验证者（Verifier）。** 读取工件并运行确定性检查。工具：测试运行器、类型检查器、模式验证器。输出：通过/失败并附证据。

批评者是主观的、有主见的，通常基于 LLM。验证者是客观的、确定性的，通常基于代码。它们不是同一个角色。

### MetaGPT 的 SOP 模式

MetaGPT（arXiv:2308.00352）将软件工程 SOP 编码为角色提示词：

- **产品经理**编写 PRD。
- **架构师**生成系统设计。
- **项目经理**拆分任务。
- **工程师**实施。
- **QA 工程师**运行测试。

每个角色都有严格的输入/输出模式。角色提示词说明角色*是什么*以及它*必须产生什么*。`Code = SOP(Team)` 公式——确定性的 SOP 将 LLM 团队转化为可预测的 pipeline。

### ChatDev 的沟通式去幻觉

ChatDev 增加了一个关键动作：当执行者需要一个计划中没有的特定细节时，它在继续之前显式地向设计师询问。这防止了经典的 LLM 失败模式——看似合理地编造细节。

实现：角色提示词包括"当你需要未被给予的特定信息时，在产生输出之前按名称向相关角色询问。"

### 为什么验证者最重要

Cemri 等人（MAST）追溯了 1642 次多智能体执行失败。21.3% 是验证缺口——系统交付了一个没有人检查过的答案。剩下的 79% 通常可以追溯到"有一个检查静默失败或从未运行。"验证是承重的角色。

PwC 报告（CrewAI 部署，2025）称，添加结构化验证循环将准确率从 10% 提高到 70%。一个角色带来 7 倍收益。

### 批评者 vs 验证者

- 批评者是一个 LLM 审查工件的质量。主观的。可以被看似合理的散文愚弄。
- 验证者是一个在工件上运行的确定性程序。客观的。提供带有证据的通过/失败。

两者都使用。批评者捕捉验证者无法表达的品味问题。验证者捕捉批评者看不到的 bug，因为它们只在运行时才出现。

### 反模式

你系统中的每个角色都是 LLM，每个角色的输出是"我觉得没问题。"经典的 MAST 失败模式。添加至少一个验证者，其通过/失败由代码决定，而不是 LLM。

### 框架映射

- **CrewAI** — `Agent(role, goal, backstory)` 是教科书式的专业化表面。
- **LangGraph** — 节点可以有专门的提示词；边强制执行 pipeline。
- **AutoGen** — 角色特定的 ConversableAgents，在 GroupChat 中有单字名称。
- **OpenAI Agents SDK** — 角色专业化智能体之间的交接工具。

## 构建（Build It）

`code/main.py` 实现了一个构建简单 Python 函数的 4 角色 pipeline：

- **规划者**生成规格。
- **执行者**生成代码字符串。
- **批评者**（LLM 模拟）标记明显的问题。
- **验证者**在沙箱（`exec`）中针对测试用例运行生成的代码。

演示运行两次：一次执行者生成正确的代码（批评者 + 验证者都通过），一次执行者生成偏离规格的代码（批评者因为看似合理而错过了 bug，验证者因为测试失败而捕获了它）。

运行：

```
python3 code/main.py
```

## 使用（Use It）

`outputs/skill-role-designer.md` 接受一个任务并生成角色名单（3-5 个角色）、每个角色的输入/输出模式以及验证者检查。在将智能体连接到框架之前使用它。

## 交付（Ship It）

检查清单：

- **至少一个确定性验证者。** 绝不全 LLM。
- **每个角色的显式 I/O 模式。** 规划者返回规格，而不是散文；执行者读取该模式。
- **沟通式去幻觉。** 执行者必须在信息缺失时询问规划者；永远不要编造。
- **批评者/验证者顺序。** 先运行批评者（便宜，捕捉设计问题），再运行验证者（慢，捕捉 bug）。
- **循环预算。** 在升级到人类之前，最多 2 轮批评者-执行者修订循环。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Role specialization（角色专业化） | "不同的智能体，不同的工作" | 为规划者/执行者/批评者/验证者角色调整的不同系统提示词。 |
| SOP pattern（SOP 模式） | "编码的标准操作规程" | MetaGPT 的框架：每个角色的严格 I/O 模式将团队转化为 pipeline。 |
| Communicative dehallucination（沟通式去幻觉） | "在编造之前先问" | ChatDev 模式：当细节缺失时，执行者询问规划者而不是编造一个。 |
| Critic（批评者） | "LLM 审查员" | 主观的、有主见的审查员。捕捉品味问题。可以被看似合理的散文愚弄。 |
| Verifier（验证者） | "确定性检查" | 基于代码的通过/失败。测试运行器、类型检查器、模式验证器。不能被愚弄。 |
| Verification gap（验证缺口） | "没有人检查" | 21.3% 的 MAST 失败。答案在没有本可捕获 bug 的检查的情况下交付。 |
| Revision loop（修订循环） | "批评者退回" | 批评者拒绝触发执行者重新运行并附反馈。需要预算。 |
| All-LLM anti-pattern（全 LLM 反模式） | "我觉得没问题" | 每个角色都是 LLM，没有确定性检查。经典的 MAST 失败。 |

## 延伸阅读（Further Reading）

- [Hong et al. — MetaGPT: Meta Programming for Multi-Agent Collaboration](https://arxiv.org/abs/2308.00352) — SOP 作为角色提示词的参考论文
- [Qian et al. — Communicative Agents for Software Development (ChatDev)](https://arxiv.org/abs/2307.07924) — 聊天链 + 沟通式去幻觉
- [Cemri et al. — Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) — MAST 分类法；验证缺口占失败的 21.3%
- [CrewAI docs — Agent roles](https://docs.crewai.com/en/introduction) — 生产角色规范表面



---

# 16-multi-agent-and-swarms/09-parallel-swarm-networks

# 并行 / 群 / 网络化架构（Parallel / Swarm / Networked Architectures）

> 与监督器形成对比：没有中央决策者。智能体读取共享事件总线，异步取走工作，将结果写回。LangGraph 明确支持用于去中心化、动态环境的"群架构"（Swarm Architecture）。Matrix（arXiv:2511.21686）将控制流和数据流都表示为通过分布式队列传递的序列化消息，以消除编排器瓶颈。权衡是明确的：用确定性和可追溯性换取可扩展性。群适合有许多独立子问题的任务；它不适合需要单个统一计划的任务。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib, `threading`, `queue`）
**前置条件：** 阶段 16 · 05（监督器模式，Supervisor Pattern），阶段 16 · 04（原语模型，Primitive Model）
**时间：** ~75 分钟

## 问题（Problem）

监督器可以扩展到几个工作者。但几百个呢？监督器本身成为了瓶颈：关于谁做什么的每个决定都通过一个智能体 funnel。一个慢的计划步骤就会阻塞整个系统。

群架构翻转了设计。工作不是由中央规划器分派，而是工作者从一个共享队列中取走工作。"协调"内置在事件总线的语义中。没有编排器；系统一直扩展到队列为止。

## 概念（Concept）

### 形状（The shape）

```
                ┌─── 共享队列 ────┐
                │                 │
       ┌────────┼────────┐  ◄─────┴───┘
       ▼        ▼        ▼         │
    工作者  工作者  工作者   工作者
    Worker  Worker  Worker  Worker
      A       B       C       D
       │        │        │         │
       └────────┴────────┴─────────┘
                 │
                 ▼
            结果池
```

没有编排器。每个工作者重复：拉取任务、处理、写入结果（并可选择性地排队后续任务）。

### 群何时适合

- **许多独立任务。** 爬取、转换、分类。任务之间不相互依赖。
- **可变持续时间的工作。** 如果某些任务需要 100ms 而其他需要 10s，群会自动平衡负载——快速工作者拉取下一个任务。监督器必须预测持续时间。
- **吞吐量优先于确定性。** 你关心总完成时间，而不是严格的顺序。

### 群何时失败

- **有序工作流。** 如果步骤 3 需要步骤 2 的输出，群有在步骤 2 完成之前触发步骤 3 的风险。
- **全局计划任务。** 复杂的研究问题得益于规划器。一群研究者产生独立的事实，而不是一个有凝聚力的报告。
- **调试。** 没有中央日志和异步工作，重现 bug 是昂贵的。

### Matrix（arXiv:2511.21686）

Matrix 是 2025 年将群推向其自然结论的论文：控制流和数据流都是分布式队列上的序列化消息。没有中央协调器。容错来自消息持久性。可扩展性是消息代理的问题，而不是系统的问题。

贡献：一个编程模型，其中多智能体协调是"这个智能体订阅哪个消息主题？"而不是"监督器下一个选择哪个智能体？"这使得系统看起来像一个发布/订阅事件网格。

### LangGraph 的群架构

LangGraph 2025 文档明确将"群架构"描述为多智能体模式之一：智能体是节点，但边形成一个带有循环的有向图，任何节点都可以从池中被激活。工作者通过条件从可用工作中选择，而不是通过监督器分配。

### 失败模式：饥饿和热点

如果所有工作者都拉取最快可用的任务，长时间运行的任务永远不会被选中，直到它们是唯一剩下的。经典的队列饥饿。

缓解措施：
- 带有显式老化机制的优先级队列（随着等待时间增加优先级）。
- 工作者专业化：一些工作者只接受"长时间"任务。
- 背压：限制进入队列的快速任务数量。

### 基于内容的路由链接

群自然地与基于内容的路由配对（课程 22）。不是一个通用队列，而是每种消息类型一个队列。专业化工作者只订阅其类型。这是扩展到数千个智能体的消息总线架构的基础。

## 构建（Build It）

`code/main.py` 实现了 4 个工作者线程从一个共享的 `queue.Queue` 拉取任务的群。任务具有可变持续时间（一些快，一些慢）。演示对比了：

- **顺序基线：** 一个工作者串行处理所有任务。
- **固定分配：** 每个任务预先分配给特定工作者（监督器风格）。
- **群：** 工作者从共享队列拉取。

群自动平衡负载；固定分配在分配的任务较慢时让快速工作者空闲。

运行：

```
python3 code/main.py
```

输出显示每个工作者的任务计数（群不均匀但最优地分配）和墙上时钟时间。

## 使用（Use It）

`outputs/skill-swarm-fit.md` 评估一个任务应该使用群还是监督器。输入：任务独立性、持续时间方差、排序要求、可调试性需求。

## 交付（Ship It）

检查清单：

- **具有老化机制的优先级队列。** 防止长时间任务饥饿。
- **工作者幂等性。** 如果工作者在运行中崩溃，一个任务可能被拉取不止一次。工作者必须是幂等的。
- **持久队列。** 使用 Kafka、Redis Streams 或数据库支持的队列用于生产。`queue.Queue` 只在内存中。
- **每个任务的可观测性。** 每个任务有一个跟踪 ID；每个工作者用它记录开始/结束。
- **背压。** 如果队列增长速度快于工作者排空速度，减慢生产者。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Swarm architecture（群架构） | "去中心化智能体" | 工作者从共享队列拉取；没有中央编排器。 |
| Event bus（事件总线） | "智能体订阅主题" | 按类型或内容将任务路由给工作者的消息代理。 |
| Starvation（饥饿） | "任务从不运行" | 低优先级任务因为更高优先级的工作持续到达而从未被选中。 |
| Hot-spotting（热点） | "一个工作者被淹没" | 一个工作者获得大多数任务的负载不平衡。 |
| Back-pressure（背压） | "减慢生产者" | 当队列满时向上游发出信号以停止生产的机制。 |
| Idempotent worker（幂等工作着） | "安全地重新运行" | 一个任务被处理两次产生相同的结果。因为工作者可能在运行中崩溃而需要。 |
| Durable queue（持久队列） | "在崩溃中幸存" | 由磁盘或复制存储支持的队列；工作者崩溃时任务不会丢失。 |
| Matrix framework（Matrix 框架） | "全消息传递群" | 数据和流都是分布式队列上的序列化消息。 |

## 延伸阅读（Further Reading）

- [LangGraph workflows and agents — Swarm Architecture](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — 显式群支持
- [Matrix — A Decentralized Framework for Multi-Agent Systems](https://arxiv.org/abs/2511.21686) — 全消息传递群
- [Anthropic engineering — why supervisor not swarm in Research](https://www.anthropic.com/engineering/multi-agent-research-system) — 为什么一个特定的生产系统明确选择监督器而不是群
- [AutoGen v0.4 actor-model docs](https://microsoft.github.io/autogen/stable/) — 事件驱动的 actor 重写，比 v0.2 的 GroupChat 更接近群



---

# 16-multi-agent-and-swarms/10-group-chat-speaker-selection

# 群聊与说话者选择（Group Chat and Speaker Selection）

> AutoGen GroupChat 和 AG2 GroupChat 在 N 个智能体之间共享一个对话；一个选择器函数（LLM、轮询或自定义）选择下一个谁说话。这是涌现式多智能体对话的原型——智能体不知道自己在静态图中的角色，它们只是对共享池做出反应。AutoGen v0.2 的 GroupChat 语义在 AG2 分支中得到保留；AutoGen v0.4 将其重写为事件驱动的 actor 模型。微软在 2026 年 2 月将 AutoGen 置于维护模式，并将其与 Semantic Kernel 合并到 Microsoft Agent Framework（RC 2026 年 2 月）。GroupChat 原语在 AG2 和 Microsoft Agent Framework 中都存在——一次学习，随处使用。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 04（原语模型，Primitive Model）
**时间：** ~60 分钟

## 问题（Problem）

静态图（LangGraph）在工作流已知时很棒。真实的对话不是静态的：有时编码员问审查员，有时问研究员，有时问写作者。硬编码每种可能的交接会产生边的爆炸。你想要*智能体对共享池做出反应*，由某个函数决定下一个谁说话。

这正是 AutoGen GroupChat 所做的。

## 概念（Concept）

### 形状（The shape）

```
              ┌─── 共享池 ────┐
              │  m1 m2 m3 ... │
              └────────┬─────┘
                       │ (每个都读取全部)
      ┌───────┬────────┼────────┬───────┐
      ▼       ▼        ▼        ▼       ▼
   智能体A 智能体B 智能体C 智能体D  选择器
    Agent  Agent   Agent   Agent  Selector
                                    │
                                    ▼
                           "下一个说话者 = C"
```

每个智能体看到每条消息。在每个回合调用一个选择器函数来挑选下一个谁说话。

### 三种选择器风格

**轮询（Round-robin）。** 固定的循环。确定性的。随 N 线性扩展，但忽略上下文——即使主题是法务审查，编码员也会获得回合。

**LLM 选择。** 调用一个读取最近池子并返回最佳下一个说话者的 LLM。上下文感知但慢：每个回合增加一次 LLM 调用。AutoGen 的默认选项。

**自定义。** 一个带有你想要的任何逻辑的 Python 函数。典型：LLM 选择，带有回退规则（例如，"总是在编码员之后给验证者回合"）。

### ConversableAgent API

```
agent = ConversableAgent(
    name="coder",
    system_message="You write Python.",
    llm_config={...},
)
chat = GroupChat(agents=[coder, reviewer, tester], messages=[])
manager = GroupChatManager(groupchat=chat, llm_config={...})
```

`GroupChatManager` 持有一个选择器。当智能体完成一个回合时，管理器调用选择器，选择器返回下一个智能体。循环继续直到终止条件。

### 终止

三种常见模式：

- **最大轮数。** 总回合数的硬上限。
- **"TERMINATE" token。** 智能体可以发出一个哨兵消息；管理器在出现一个时停止。
- **目标达成检查。** 一个轻量级验证者每回合运行，并在完成时停止聊天。

### AutoGen → AG2 分裂和 Microsoft Agent Framework 合并

2025 年初，微软开始了围绕事件驱动的 actor 模型对 AutoGen（v0.4）的重大重写。社区将 AutoGen v0.2 的 GroupChat 语义分叉为 AG2，保留了早期采用者已集成的 API。

2026 年 2 月，微软宣布 AutoGen 将进入维护模式，事件驱动的 actor 模型合并到 **Microsoft Agent Framework**（RC 2026 年 2 月，现已与 Semantic Kernel 合并）。GroupChat 概念在两条路径中都存在；实现细节不同。AG2 是 v0.2 兼容代码的首选上游。

### 何时 GroupChat 适合

- **涌现式对话。** 你不想预先连接每种可能的下一个说话者。
- **角色混合任务。** 编码员问研究员，研究员问档案员，档案员问回编码员。流程不是一个 DAG。
- **探索性问题解决。** 想象"头脑风暴会议"，而不是"装配线"。

### 何时它失败

- **严格确定性。** LLM 选择器可能不一致。相同的提示词，不同的运行，不同的下一个说话者。
- **谄媚级联。** 智能体 defer 给发言最自信的人。显式地反提示。
- **上下文膨胀。** 每个智能体读取每条消息；10 回合后上下文巨大。使用投影（课程 15）来限定作用域。
- **热门说话者。** 一个智能体因为选择器偏爱其专长而主导对话。在选择器中引入说话者平衡。

### 群聊 vs 监督器

相同的原语，不同的默认值：

- 监督器：一个智能体规划，其他执行。选择器是"询问规划器该做什么。"
- 群聊：所有智能体都是对等体；选择器是共享池上的一个函数。

两者都使用来自课程 04 的四个原语。GroupChat 默认使用 LLM 选择的编排和完整池的共享状态。

## 构建（Build It）

`code/main.py` 从零开始使用标准库实现了一个 GroupChat。三个智能体（编码员、审查员、管理器），轮询和 LLM 选择的变体，以及在 `TERMINATE` token 上的终止。

演示打印两个变体的对话记录以及选择器的决策跟踪。

运行：

```
python3 code/main.py
```

## 使用（Use It）

`outputs/skill-groupchat-selector.md` 为给定任务配置一个 GroupChat 选择器——轮询 vs LLM 选择 vs 自定义，以及要使用什么选择器输入（最近消息、智能体专长、回合计数）。

## 交付（Ship It）

检查清单：

- **最大轮数上限。** 始终。典型任务 10-20 轮。
- **说话者平衡指标。** 跟踪每个智能体的回合数；当不平衡超过阈值时发出警报。
- **终止 token。** `TERMINATE` 或一个专门的验证者智能体。
- **投影或限定作用域的记忆。** 大约 10 条消息后，考虑只给每个智能体一个限定作用域的视图以防止上下文膨胀。
- **选择器日志。** 对于 LLM 选择的变体，记录选择器的输入和其选择。否则不可能调试。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| GroupChat（群聊） | "一个聊天室里的智能体" | 共享消息池 + 选择器函数。AutoGen / AG2 原语。 |
| Speaker selection（说话者选择） | "下一个谁说话" | 选择下一个智能体的函数。轮询、LLM 选择或自定义。 |
| GroupChatManager | "会议主持人" | AutoGen 组件，拥有选择器并在回合上循环。 |
| ConversableAgent | "基础智能体" | AutoGen 基类；一个可以发送和接收消息的智能体。 |
| Termination token（终止 token） | "停止词" | 结束聊天的哨兵字符串（通常是 `TERMINATE`）。 |
| Hot speaker（热门说话者） | "一个智能体主导" | 选择器不断选择同一智能体的失败模式。 |
| Context bloat（上下文膨胀） | "池子无界增长" | 每个智能体读取所有之前的消息；上下文随回合增长。 |
| Projection（投影） | "限定作用域的视图" | 共享池中角色特定的视图，用于防止上下文膨胀。 |

## 延伸阅读（Further Reading）

- [AutoGen group chat docs](https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/design-patterns/group-chat.html) — 参考实现
- [AG2 repo](https://github.com/ag2ai/ag2) — 社区 AutoGen v0.2 延续
- [Microsoft Agent Framework docs](https://microsoft.github.io/agent-framework/) — 合并的后继产品，RC 2026 年 2 月
- [AutoGen v0.4 release notes](https://microsoft.github.io/autogen/stable/) — 事件驱动的 actor 模型重写细节



---

# 16-multi-agent-and-swarms/11-handoffs-and-routines

# 交接与例程——无状态编排（Handoffs and Routines — Stateless Orchestration）

> OpenAI 的 Swarm（2024 年 10 月）将多智能体编排提炼为两个原语：**例程**（作为系统提示词的指令 + 工具）和**交接**（一个返回另一个 Agent 的工具）。没有状态机，没有分支 DSL——LLM 通过调用正确的交接工具来进行路由。OpenAI Agents SDK（2025 年 3 月）是生产后继版本。Swarm 本身仍然是最清晰的概念参考——其整个源代码只有几百行。这种模式之所以流行，是因为 API 表面大致是"agent = prompt + tools; handoff = function returning agent。"局限性：无状态，所以记忆是调用者的问题。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 04（原语模型，Primitive Model）
**时间：** ~60 分钟

## 问题（Problem）

每个多智能体框架都希望你学习其 DSL：LangGraph 的节点和边、CrewAI 的团队和任务、AutoGen 的 GroupChat 和管理器。DSL 是真正的抽象，但它们让事情感觉比需要的更重。

Swarm 朝相反的方向推进：使用模型已经拥有的工具调用能力。交接变成了工具调用。编排器是当前持有对话的智能体。状态机隐含在智能体的系统提示词中。

## 概念（Concept）

### 两个原语

**例程（Routine）。** 定义智能体角色和可用工具的系统提示词。把它想象成一组限定作用域的指令："你是一个分诊智能体；如果用户询问退款，交接给退款智能体。"

**交接（Handoff）。** 智能体可以调用的工具，返回一个新的 Agent 对象。Swarm 运行时检测到 Agent 返回值，并为下一个回合切换活动智能体。

这就是整个抽象。

```
def transfer_to_refunds():
    return refund_agent  # Swarm 看到 Agent 返回 → 切换活动智能体

triage_agent = Agent(
    name="triage",
    instructions="Route the user to the right specialist.",
    functions=[transfer_to_refunds, transfer_to_sales, transfer_to_support],
)
```

分诊智能体的系统提示词使其根据用户消息选择正确的交接。LLM 的工具调用进行路由。

### 为什么它流行

- **小 API。** 两个概念要学。
- **使用模型已经会做的事。** 工具调用在各供应商中已经是生产级。
- **没有状态机负担。** 你不描述图；智能体的提示词描述它们交接给谁。

### 无状态的权衡

Swarm 在运行之间是显式无状态的。框架在运行期间保留消息历史，但不持久化任何东西。记忆、连续性、长时间运行的任务——都是调用者的问题。

在生产中（OpenAI Agents SDK，2025 年 3 月），这是变化的主要方面之一：SDK 在保持交接原语的同时增加了内置的会话管理、护栏和跟踪。

### Swarm/交接何时适合

- **分诊模式。** 一线智能体将用户路由到专家。
- **基于技能的交接。** "如果任务需要代码，调用编码员；如果需要研究，调用研究员。"
- **短而有边界的对话。** 客户支持、FAQ 到工单、简单工作流。

### Swarm 何时挣扎

- **具有共享记忆的长时间会话。** 交接将对话状态重置为新智能体的提示词加上历史。没有跨智能体的持久状态，除非调用者管理记忆。
- **并行执行。** 交接是一次一个——活动智能体切换。并行需要调用者协调多个 Swarm 运行。
- **审计和重放。** 无状态运行很难精确重放；LLM 的交接选择不是确定性的。

### OpenAI Agents SDK（2025 年 3 月）

生产后继版本增加了：

- **会话状态。** 跨运行的持久线程。
- **护栏。** 输入/输出验证钩子。
- **跟踪。** 每个工具调用和交接都被记录。
- **交接过滤器。** 控制交接时什么上下文转移。

交接原语保留；围绕它增加了生产人体工程学。

### Swarm vs GroupChat

两者都使用 LLM 驱动的路由，但它们在**谁选择下一个**上不同：

- GroupChat：一个选择器（函数或 LLM）从外部选择下一个说话者。
- Swarm：当前智能体通过调用交接工具选择其继任者。

Swarm 是"智能体决定下一步"；GroupChat 是"管理器决定下一步"。Swarm 的决定存在于活动智能体的工具调用中；GroupChat 的决定存在于 `GroupChatManager` 中。

## 构建（Build It）

`code/main.py` 从零开始实现了 Swarm：一个 Agent 数据类、一个交接机制（工具返回 Agent）和一个检测智能体切换的运行循环。

演示：一个分诊智能体路由到退款、销售或支持专家。每个专家有自己的工具。运行循环打印每个交接。

运行：

```
python3 code/main.py
```

## 使用（Use It）

`outputs/skill-handoff-designer.md` 为给定任务设计交接拓扑：存在哪些智能体、它们可以调用哪些交接、什么上下文转移。

## 交付（Ship It）

检查清单：

- **交接日志。** 每个交接写入一个带有 from-agent、to-agent、上下文快照的跟踪事件。
- **上下文转移规则。** 决定交接时移动什么：完整历史（昂贵）、最后 N 条消息或摘要。
- **交接护栏。** 对不同工具权限的专家进行交接必须经过认证——否则提示注入可以强制不必要的交接。
- **循环检测。** 两个智能体来回交接是常见故障；使用简单的最近 K 环形检查进行检测。
- **回退智能体。** 如果交接目标不存在，回退到安全默认值。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Routine（例程） | "智能体提示词" | 系统提示词 + 工具列表。定义角色和可用交接。 |
| Handoff（交接） | "转移到另一个智能体" | 活动智能体可以调用的工具，返回一个新的 Agent。运行时切换活动智能体。 |
| Stateless（无状态） | "运行之间没有记忆" | Swarm 不持久化任何东西；记忆是调用者的责任。 |
| Active agent（活动智能体） | "谁在说话" | 当前持有对话的智能体。交接改变这个。 |
| Context transfer（上下文转移） | "交接时移动什么" | 传入智能体看到什么历史的策略：全部、最后 N 个或摘要。 |
| Handoff loop（交接循环） | "智能体乒乓" | 两个智能体不断交接给彼此的失败模式。 |
| OpenAI Agents SDK | "生产版 Swarm" | 2025 年 3 月的后继版本；在交接原语基础上增加了会话、护栏、跟踪。 |
| Handoff filter（交接过滤器） | "转移时的门" | SDK 功能，在交接边界检查并修改上下文。 |

## 延伸阅读（Further Reading）

- [OpenAI cookbook — Orchestrating Agents: Routines and Handoffs](https://developers.openai.com/cookbook/examples/orchestrating_agents) — 参考阐述
- [OpenAI Swarm repo](https://github.com/openai/swarm) — 原始实现，保留作为概念参考
- [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/) — 带有会话和跟踪的生产后继版本
- [Anthropic handoff-in-Claude notes](https://docs.anthropic.com/en/docs/claude-code) — Claude Code 的子智能体如何通过 `Task` 使用类似交接的模式



---

# 16-multi-agent-and-swarms/12-a2a-protocol

# A2A——智能体到智能体协议（A2A — The Agent-to-Agent Protocol）

> Google 在 2025 年 4 月宣布了 A2A；到 2026 年 4 月，规范位于 https://a2a-protocol.org/latest/specification/，超过 150 个组织支持它。A2A 是 MCP（课程 13）的水平补充：MCP 是垂直的（智能体 ↔ 工具），A2A 是对等的（智能体 ↔ 智能体）。它定义了 Agent Cards（发现）、带有工件（文本、结构化数据、视频）的任务、不透明任务生命周期和身份验证。生产系统越来越多地将 MCP 与 A2A 配对。Google Cloud 在 2025-2026 年期间将 A2A 支持引入了 Vertex AI Agent Builder。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib, `http.server`, `json`）
**前置条件：** 阶段 16 · 04（原语模型，Primitive Model）
**时间：** ~75 分钟

## 问题（Problem）

你的智能体需要在另一个系统上调用另一个智能体。怎么办？你可以暴露一个 HTTP 端点，定义一个定制的 JSON 模式，并希望对方能理解。每对智能体都成为一个定制集成。

A2A 是该调用的通用线缆协议。标准发现、标准任务模型、标准传输、标准工件。就像 HTTP+REST，但智能体是一等公民。

## 概念（Concept）

### 四个要素

**Agent Card。** 位于 `/.well-known/agent.json` 的 JSON 文档，描述智能体：名称、技能、端点、支持的模态、身份验证要求。发现通过读取卡片完成。

```
GET https://agent.example.com/.well-known/agent.json
→ {
    "name": "code-review-agent",
    "skills": ["review-python", "review-typescript"],
    "endpoints": {
      "tasks": "https://agent.example.com/tasks"
    },
    "auth": {"type": "bearer"},
    "modalities": ["text", "structured"]
  }
```

**任务（Task）。** 工作单元。一个异步的、有状态的对象，具有生命周期：`submitted → working → completed / failed / canceled`。客户端发送任务，轮询或订阅更新。

**工件（Artifact）。** 任务产生的结果类型。文本、结构化 JSON、图像、视频、音频。工件是类型化的，因此不同的模态是一等公民。

**不透明生命周期（Opaque lifecycle）。** A2A 不规定远程智能体*如何*解决任务。客户端看到状态转换和工件；实现可以使用任何框架。

### MCP/A2A 分工

- **MCP**（课程 13）：智能体 ↔ 工具。智能体通过 JSON-RPC 到工具服务器进行读/写。默认无状态。
- **A2A**：智能体 ↔ 智能体。对等协议；双方都是具有自己推理能力的智能体。

生产多智能体系统两者都使用。A2A 对等体在其一侧调用 MCP 工具。这种分工使两个关注点保持清晰。

### 发现流程

```
客户端                       智能体服务器
  ├──GET /.well-known/agent.json──>
  <──Agent Card JSON─────────────
  ├──POST /tasks {skill, input}──>
  <──201 task_id, state=submitted
  ├──GET /tasks/{id}──────────────>
  <──state=working, 42% done──────
  ├──GET /tasks/{id}──────────────>
  <──state=completed, artifacts──
```

或者使用流式传输：SSE 订阅 `/tasks/{id}/events` 以推送更新。

### 身份验证

A2A 支持三种常见模式：

- **Bearer token** — OAuth2 或不透明 token。
- **mTLS** — 双向 TLS；组织相互证明身份。
- **签名请求** — 对负载的 HMAC。

身份验证在 Agent Card 中声明；客户端发现并遵守。

### 到 2026 年 4 月超过 150 个组织

企业采用推动了 A2A 的规模。要点：A2A 成为企业智能体系统跨越信任边界的方式。Google Cloud 推出了 Vertex AI Agent Builder A2A 支持；Microsoft Agent Framework 支持它；大多数主要框架（LangGraph、CrewAI、AutoGen）都提供 A2A 适配器。

### A2A 在哪里胜出

- **跨组织调用。** 公司 A 的智能体调用公司 B 的智能体。没有 A2A，每对都是一个定制合同。
- **异构框架。** LangGraph 智能体调用 CrewAI 智能体调用自定义 Python 智能体。A2A 进行标准化。
- **类型化工件。** 视频结果、结构化 JSON、音频——都是一等公民。
- **长时间运行的任务。** 不透明生命周期 + 轮询使耗时数小时的任务变得直接。

### A2A 在哪里挣扎

- **延迟敏感的微调用。** A2A 的生命周期是异步的。亚毫秒级的智能体到智能体不适合；使用直接的 RPC。
- **紧密耦合的进程内智能体。** 如果两个智能体在同一个 Python 进程中运行，A2A 的 HTTP 往返是大材小用。
- **小团队。** 规范开销是真实的；仅限内部使用的智能体可能不需要这种形式化。

### A2A vs ACP、ANP、NLIP

2024-2026 年出现了几个相关的规范：

- **ACP**（IBM/Linux Foundation）——A2A 的前身，范围较窄。
- **ANP**（Agent Network Protocol）——强调对等发现，去中心化优先。
- **NLIP**（Ecma 自然语言交互协议，2025 年 12 月标准化）——自然语言内容类型。

截至 2026 年 4 月，A2A 是采用最广泛的对等协议。参见 arXiv:2505.02279（Liu 等人，"A Survey of Agent Interoperability Protocols"）进行比较。

## 构建（Build It）

`code/main.py` 使用 `http.server` 和 JSON 实现了一个最小化的 A2A 服务器和客户端。服务器：

- 暴露 `/.well-known/agent.json`，
- 接受 `POST /tasks`，
- 管理任务状态，
- 在 `GET /tasks/{id}` 上返回工件。

客户端：

- 获取 Agent Card，
- 提交任务，
- 轮询直到完成，
- 读取工件。

运行：

```
python3 code/main.py
```

脚本在后端线程中启动服务器，然后针对它运行客户端。你看到完整的流程：发现、提交、轮询、工件。

## 使用（Use It）

`outputs/skill-a2a-integrator.md` 设计一个 A2A 集成：Agent Card 内容、任务模式、身份验证选择、流式传输 vs 轮询。

## 交付（Ship It）

检查清单：

- **固定规范版本。** A2A 仍在演进；Agent Card 应该声明协议版本。
- **幂等的任务创建。** 重复提交（网络重试）应该产生一个任务。
- **工件模式。** 声明智能体返回什么形状；消费者应该验证。
- **速率限制 + 身份验证。** A2A 面向公众；应用标准的 Web 安全措施。
- **失败任务的死信队列。** 随时间检查模式以发现重复的失败类型。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| A2A | "智能体到智能体" | 用于智能体跨系统调用其他智能体的对等协议。Google 2025。 |
| Agent Card | "智能体的名片" | 位于 `/.well-known/agent.json` 的 JSON，描述技能、端点、身份验证。 |
| Task（任务） | "工作单元" | 异步有状态对象，具有生命周期；完成时产生工件。 |
| Artifact（工件） | "结果" | 类型化输出：文本、结构化 JSON、图像、视频、音频。一等媒体。 |
| Opaque lifecycle（不透明生命周期） | "如何解决是智能体的事" | 客户端看到状态转换；服务器可以自由选择框架/工具。 |
| Discovery（发现） | "找到智能体" | `GET /.well-known/agent.json` 返回卡片。 |
| MCP vs A2A | "工具 vs 对等体" | MCP：垂直智能体 ↔ 工具。A2A：水平智能体 ↔ 智能体。 |
| ACP / ANP / NLIP | "兄弟协议" | 相邻规范；A2A 是 2026 年采用最广泛的。 |

## 延伸阅读（Further Reading）

- [A2A specification](https://a2a-protocol.org/latest/specification/) — 权威规范
- [Google Developers Blog — A2A announcement](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/) — 2025 年 4 月发布文章
- [A2A GitHub repo](https://github.com/a2aproject/A2A) — 参考实现和 SDK
- [Liu et al. — A Survey of Agent Interoperability Protocols](https://arxiv.org/html/2505.02279v1) — MCP、ACP、A2A、ANP 比较



---

# 16-multi-agent-and-swarms/13-shared-memory-blackboard

# 共享记忆与黑板模式（Shared Memory and Blackboard Patterns）

> 2026 年多智能体系统中存在两种方法：**消息池**（每个人都看到每个人的消息，如 AutoGen GroupChat 或 MetaGPT）和**带有订阅的黑板**（智能体订阅相关事件，如 Context-Aware MCP 或 Matrix 框架）。两者都是多智能体系统中唯一有状态的部分——这意味着两者都是有趣的 bug 所在。参考失败模式是**记忆中毒**：一个智能体幻觉出一个"事实"，其他智能体将其视为已验证，准确率逐渐下降，这种方式比即时崩溃更难调试。本课程从标准库构建两种结构，注入一次中毒攻击，并展示三种在生产中实际有效的缓解措施。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib, `threading`）
**前置条件：** 阶段 16 · 04（原语模型，Primitive Model），阶段 16 · 09（并行群网络，Parallel Swarm Networks）
**时间：** ~75 分钟

## 问题（Problem）

多智能体系统需要一个地方让智能体共享事实。一个字面上的选项是"在消息中传递一切"——但这用额外的复制重新发明了共享状态。另一个是"给每个人一个全局日志"——但全局日志无界增长并且容易被中毒。第三个是"为每个智能体投影一个视图"——可扩展但模式繁重。

当一个智能体产生幻觉并将幻觉写入共享状态时，每个读取该状态的下游智能体都会将幻觉作为事实采用。到人类注意到时，推理链已经五层深，根本原因是第三条写入的消息。调试多智能体准确率下降比调试崩溃更难。

这就是记忆中毒。它是 MAST 分类法（Cemri 等人，arXiv:2503.13657）中记录第二多的失败家族，并且是结构性的：任何没有来源追溯和不可写入的验证者的共享记忆设计最终都会表现出这种问题。

## 概念（Concept）

### 两种主要拓扑

**完整消息池。** 每个智能体读取每条消息。AutoGen GroupChat 和 MetaGPT 使用这个。简单、透明、可检查，但无法扩展到大约 10 个以上的智能体，因为每个智能体的上下文会被其他智能体的工作填满。

```
agent-A ──写──▶ ┌────────────────┐ ◀──读── agent-D
                │ 消息池          │
agent-B ──写──▶ │ (全局日志)      │ ◀──读── agent-E
                │                 │
agent-C ──写──▶ └────────────────┘ ◀──读── agent-F
```

**带有订阅的黑板。** 智能体声明对主题的兴趣；底层只路由相关消息。CA-MCP（arXiv:2601.11595）和 Matrix 去中心化框架（arXiv:2511.21686）使用这个。可扩展性更强，但需要前期的模式设计以使订阅有意义。

```
                   ┌─ 主题: prices ──┐
agent-A ──发布──▶ │                  │ ──▶ agent-D (已订阅)
                   ├─ 主题: orders ──┤
agent-B ──发布──▶ │                  │ ──▶ agent-E (已订阅)
                   ├─ 主题: alerts ──┤
agent-C ──发布──▶ │                  │ ──▶ agent-F (已订阅)
                   └──────────────────┘
```

### 每种何时胜出

- **完整池**在智能体较少（<10）、异构且对话短视时胜出。当每个人都看到一切时，推理谁说了什么是简单的。
- **黑板**在智能体多、角色同质但实例众多（群）且对话长时间运行时胜出。路由节省 token 成本和上下文污染。

生产系统经常混合使用：顶部一个小型完整池（规划层），下面黑板（工作者层）。

### 记忆中毒，一个场景

三个智能体处理一个研究任务。智能体 A 是检索智能体。智能体 B 是摘要器。智能体 C 是分析师。

1. A 获取一个页面并向共享状态写入消息："研究报告了 42% 的准确率提升。"
2. 获取的页面实际上说的是"4.2% 的提升。"A 幻觉了一个小数点。
3. B 读取共享状态，写入："报告了 42% 的大幅准确率提升（来源：A）。"
4. C 读取共享状态，写入："建议采用——42% 的提升是变革性的。"
5. 最终报告引用了一个从未存在过的 42% 的数字。

没有智能体崩溃。没有测试失败。系统"工作了。"幻觉通过共享状态从一个智能体的上下文进入了每个下游智能体的推理。

### 为什么这是结构性的

没有共享状态，智能体 A 的幻觉停留在 A 的上下文中。下游智能体会重新获取或重新推导，并可能捕获错误。有了天真的共享状态，A 的上下文变成了每个人的上下文，幻觉被洗白成了事实。

问题不在于共享状态本身——而在于共享状态**没有来源追溯和没有独立验证者**。三种缓解措施解决了这个问题：

1. **每个写入都标注来源。** 共享状态中的每个条目记录谁写入的、何时、在什么提示词下以及（如果适用）智能体引用了什么来源。下游智能体以与来源挂钩的怀疑态度进行读取。
2. **版本化写入；将其视为仅追加。** 一个修正是一个新条目，它取代旧的，而不是原地更新。审计追踪得以保留。
3. **至少保留一个不能写入共享状态的智能体。** 一个只读的验证者智能体对条目进行采样、重新获取来源并标记不一致之处。因为它不能写入池，所以它不能被池中毒。

### 黑板先例（Hayes-Roth，1985）

黑板模式比 LLM 智能体早四十年。Hayes-Roth（1985，"A Blackboard Architecture for Control"）描述了观察全局黑板、贡献部分解决方案并触发其他来源的专业化知识源（Knowledge Sources）。2026 年的黑板（CA-MCP、Matrix）是相同的模式，只是将 LLM 智能体作为知识源，JSON 块作为部分解决方案。旧文献中的文档化解决方案——写入争用、机会性控制、一致性——是当代系统重新发现的。

### 投影 vs 完整视图

纯黑板给每个订阅者相同的投影（按主题限定作用域）。一个更激进的设计是**每个智能体投影**：每个智能体获得一个根据其角色定制的视图。LangGraph 的状态 reducer 是 2026 年的规范实现——reducer 函数将全局状态折叠成角色特定的切片。

每个智能体投影可扩展性更强，但需要模式。没有模式，你就在每个智能体的提示词中重新构建临时的投影。

### 写入争用模式

多个智能体同时写入是一个并发问题，不仅仅是 LLM 问题。三种模式有效：

- **顺序写入者（单一生产者）。** 所有写入通过一个序列化的协调智能体。简单，但存在瓶颈。
- **带有版本控制的乐观并发。** 每个条目有一个版本；写入者在版本不匹配时失败并重试。经典的数据库技术。
- **主题分区。** 不同的智能体拥有不同的主题。没有跨主题争用。需要设计的分区边界。

大多数 2026 年框架默认使用顺序写入者，因为 LLM 调用足够慢，争用很少见，瓶颈不会造成伤害。

### 不可写入的验证者

最承重的缓解措施是只读验证者。实现规则：

- 验证者与团队共享状态（读取黑板或池）。
- 验证者没有对共享状态的写入句柄——只有对独立验证通道的写入句柄。
- 验证者独立地重新获取写入中引用的来源。标记不一致之处。
- 验证者自己的输出被路由到人类或独立的决策智能体，永远不会被反馈到池中。

没有这种分离，验证者的输出就成为池中的新条目，这意味着中毒的池会中毒验证者，进而中毒其验证。

## 构建（Build It）

`code/main.py` 用标准库 Python 实现了两种拓扑，加上一个玩具中毒攻击和三种缓解措施。

- `MessagePool` ——线程安全的仅追加日志，可完整读取。
- `Blackboard` ——按主题键的发布/订阅，每个智能体可订阅。
- `ProvenanceEntry` ——每个写入记录（写入者、时间戳、prompt_hash、source_uri）。
- `PoisoningScenario` ——运行一个三智能体研究任务，智能体 A 幻觉一个小数点。打印最终报告。
- `Verifier` ——一个只读智能体，重新获取来源并标记不一致之处。在验证者存在的情况下运行相同的场景。

运行：

```
python3 code/main.py
```

预期输出：
- 运行 1（无验证者）：幻觉的 42% 传播到最终报告。
- 运行 2（有验证者）：验证者标记不一致之处，池被标记为"flagged"，最终报告包含撤回。

## 使用（Use It）

`outputs/skill-memory-auditor.md` 是一个技能，审计任何多智能体系统的共享记忆设计，检查来源追溯、版本控制和验证者分离。在生产之前对新多智能体架构运行它。

## 交付（Ship It）

对于任何共享记忆设计：

- 在每个写入上记录来源：`(writer, timestamp, prompt_hash, tool_calls_cited, source_uri)`。
- 使日志仅追加。修正是引用被取代条目的新条目。
- 部署至少一个具有独立来源访问权限的只读验证者智能体。
- 将验证者输出路由到单独的通道，而不是返回共享池。
- 记录写入中被取代的比例——上升的比例是幻觉模式的早期证据。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Message pool（消息池） | "共享聊天历史" | 每个智能体读取的仅追加日志。完全透明，扩展性差。 |
| Blackboard（黑板） | "共享工作空间" | 按主题键的发布/订阅。智能体订阅相关主题。可扩展性更强。 |
| Provenance（来源追溯） | "谁写了什么" | 每个写入的元数据：写入者、时间戳、提示词、来源。 |
| Memory poisoning（记忆中毒） | "幻觉传播" | 一个智能体的错误进入共享状态，下游智能体将其作为事实采用。 |
| Append-only（仅追加） | "没有原地更新" | 修正是取代旧条目的新条目。保留审计追踪。 |
| Unwritable verifier（不可写入的验证者） | "独立审计者" | 只读智能体，重新获取来源并标记不一致之处。 |
| Projection（投影） | "限定作用域的视图" | 从全局状态计算出的每个智能体视图。LangGraph reducer 是规范案例。 |
| Knowledge Source（知识源） | "专业智能体" | Hayes-Roth 1985 年对黑板参与者的术语。 |

## 延伸阅读（Further Reading）

- [Cemri et al. — Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) — MAST 分类法；记忆中毒是协调失败的子家族
- [CA-MCP — Context-Aware Multi-Server MCP](https://arxiv.org/abs/2601.11595) — 用于协调 MCP 服务器的共享上下文存储
- [Matrix — decentralized multi-agent framework](https://arxiv.org/abs/2511.21686) — 基于消息队列的黑板，没有中央编排器
- [LangGraph state and reducers](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — 生产中的每个智能体投影模式
- [Anthropic — How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) — 生产部署中的来源追溯和验证笔记



---

# 16-multi-agent-and-swarms/14-consensus-and-bft

# 共识与拜占庭容错（Consensus and Byzantine Fault Tolerance for Agents）

> 经典的分布式系统 BFT 结合随机性 LLM。2025-2026 年，三个研究方向出现：**CP-WBFT**（arXiv:2511.10400）用置信度探测为每个投票加权；**DecentLLMs**（arXiv:2507.14928）采用无领导者模式，并行工作者提案和几何中位数聚合；**WBFT**（arXiv:2505.05103）结合加权投票与层次结构聚类，将节点分为核心和边缘。"Can AI Agents Agree?"（arXiv:2603.01213）诚实的实证结果是，即使在标量一致性方面，今天也很脆弱——一个单一的欺骗性智能体可以破坏一个智能体混合体（Mixture-of-Agents）。BFT 是必要的但不充分。本课程构建一个最小的 BFT 协议，注入三种智能体特定的攻击（拜占庭谎言、谄媚从众、相关错误单一文化），并测量每种共识变体的应对能力。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 07（心智社会与辩论，Society of Mind and Debate），阶段 16 · 13（共享记忆，Shared Memory）
**时间：** ~75 分钟

## 问题（Problem）

你有 N 个 LLM 智能体，每个产生一个答案。它们意见不一致。多数投票选择了错误的那个，因为两个智能体是相关的（相同的基础模型、相同的训练数据、相同的失败模式）。第三个智能体恰好以一种新颖的方式出错——所以多数是一个虚假的多数。

现在添加一个欺骗性智能体：它故意撒谎。或者一个谄媚的智能体：它同意最后说话的人。在经典的 BFT 中，假设是拜占庭节点占比 `f < n/3` 并且行为任意。2026 年的现实是 LLM 节点即使在诚实时也是随机的、跨模型相关、并且受彼此输出影响。你不能将它们视为独立的伯努利投票者。

经典的 BFT（PBFT，1999）没有错——它是不完整的。它处理任意位翻转。它不处理"三个诚实的智能体因为共享训练数据而共享一个幻觉。"本课程从 PBFT 的基础构建，并在其上添加三层 2025-2026 的适配。

## 概念（Concept）

### 经典 BFT 给你什么

实用拜占庭容错（Practical Byzantine Fault Tolerance，Castro & Liskov，OSDI 1999）容忍 `f < n/3` 个拜占庭节点。该协议有三个阶段（预准备、准备、提交）和两个原语（签名消息、法定人数证书）。在 `n >= 3f + 1` 个诚实或恶意节点中对单个值达成一致。

这些保证是强大的，但假设：

1. **独立故障。** 拜占庭节点不协调。
2. **诚实节点是真的诚实。** 诚实输出的正确性不成问题；协议只对齐分歧。
3. **问题有一个基础事实答案。** 对一个错误的事实达成共识仍然是共识。

LLM 智能体违反了所有三个假设。运行相同基础模型的两个智能体共享故障。一个"诚实的"LLM 仍然会产生幻觉。在对有歧义的问题上，"真相"是智能体决定的——没有外部预言机。

### 三种 LLM 特定的攻击

**拜占庭谎言。** 一个智能体故意输出错误答案。经典 BFT 可以处理，如果 `f < n/3`。

**谄媚从众。** 一个智能体在投票前读取其他智能体的答案，并与最后说话的人保持一致。不是恶意的，但与最大声的声音相关。经典 BFT 不能防止这种情况，因为智能体通过了每个签名检查。

**相关错误单一文化。** 三个智能体共享一个基础模型。它们幻觉出相同的错误答案。多数是错误的。经典 BFT 没有帮助，因为所有三个"诚实地"同意了。

### 2025-2026 的应对

**CP-WBFT**（arXiv:2511.10400）——置信度探测加权 BFT。每个投票者在其答案上附加一个置信度探测（一个自报的概率，或一个单独的校准模型的预测）。投票权重按置信度缩放。报告在完全图上 BFT 改进 +85.71%。缓解：谄媚从众（从众的智能体在其自愿立场上往往具有低置信度）。

**DecentLLMs**（arXiv:2507.14928）——无领导者。工作者智能体并行提案，评估者智能体对提案打分，最终答案是打分后位置的几何中位数。当 `f < n/2` 时鲁棒。缓解：拜占庭谎言和相关错误（几何中位数对异常值鲁棒，并向密集簇而非模型偏置的平均值拉拢）。

**WBFT**（arXiv:2505.05103）——具有层次结构聚类的加权 BFT。投票权重由响应质量加上从历史中学习的信任分数分配。将智能体聚类为核心和边缘；核心智能体必须首先达成共识，边缘智能体跟随。缓解：可扩展性（核心共识小型且快速）和部分缓解单一文化（核心可以选择多样性）。

### 实证："Can AI Agents Agree?"（arXiv:2603.01213）

该论文测量了多个前沿模型之间的标量一致性（LLM 智能体就单个数值达成一致）。发现令人不安：

- 即使没有对手，LLM 智能体在许多基准上在标量问题上的分歧率超过 30%。
- 一个采用欺骗性角色的智能体可以将智能体混合体的共识拉离诚实基线 40 个百分点以上。
- 分歧率与模型多样性相关——异质性集成比同质性集成分歧更多（好：不相关错误），但漂移也更慢（坏：达成一致的时间更长）。

要点：BFT 给你对齐输出的机制，但它不告诉你对齐的输出是否正确。与验证（阶段 16 · 08 角色专业化）、多样性（阶段 16 · 15 辩论变体）和评估者智能体（阶段 16 · 24 基准）结合使用。

### 核心协议，简化

LLM 智能体的最小 BFT 轮次：

```
1. 任务到达；每个智能体 i 产生答案 a_i
2. 每个智能体附加置信度探测 c_i 在 [0, 1] 中
3. 聚合器从所有 n 个智能体收集 (a_i, c_i)
4. 聚合器按语义簇分组（等价答案）
5. 聚合器计算每个簇 C 的权重：
     w(C) = sum_{i in C} c_i
6. 胜者 = 权重最大的簇，如果 max > threshold * sum(c_i)
   否则：重试或升级
7. 少数派簇带着来源追溯被记录，用于事后审计
```

语义聚类步骤是 LLM 特定的转折。两个答案"研究报告 4.2%"和"4.2% 的提升"是同一个簇。天真的字符串相等检查会漏掉这个。在生产中，使用便宜的嵌入模型或显式的规范化。

### 阈值调优

`threshold` 参数决定何时接受和何时重试。太低：你接受弱多数。太高：你从不接受任何东西。经验范围：对于 `n=5-7` 个智能体为 0.5-0.67，对于较小的 `n` 更高。低于阈值，升级到人类或不同的智能体集成。

### 共识何时没有帮助

- **有歧义的问题。** 如果问题没有基础事实，共识是一种意见。就称其为意见。
- **复合问题。** "编写代码并解释它"——两个答案。分别对每个进行投票。
- **对抗性多轮。** 如果智能体可以观察之前的轮次并模仿（Du 2023 辩论），它们开始不管真相如何都相互同意。限制轮次（通常 2-3）。

## 构建（Build It）

`code/main.py` 实现：

- `AgentVoter` ——一个脚本化策略，带有（答案、置信度）。
- `MajorityVote` ——经典多数制。
- `CPWBFT` ——置信度加权投票，带有语义聚类。
- `DecentLLMs` ——打分提案上的几何中位数聚合。
- `Scenario` ——在三种攻击模式下运行每个聚合器。

实现的攻击模式：

1. `byzantine`：一个智能体以高置信度撒谎。
2. `sycophancy`：一个智能体复制它看到的第一个答案，并附匹配的置信度。
3. `monoculture`：三个智能体共享一个错误答案（相关错误），中等置信度。

运行：

```
python3 code/main.py
```

预期输出：一个（攻击、聚合器）→ 最终答案的表格，正确的答案被高亮。多数制在单一文化案例上失败。CPWBFT 的置信度加权缓解了谄媚。DecentLLMs 的几何中位数在单一文化少于一半人口时向诚实簇拉拢。

## 使用（Use It）

`outputs/skill-consensus-designer.md` 为多智能体集成设计共识协议：聚类方法、加权、阈值，以及低于阈值轮次的升级策略。

## 交付（Ship It）

在交付任何共识机制之前：

- **至少用以上三种模式进行攻击测试。** 你的协议应该是可预测地失败，而不是静默地。
- **记录每个少数派簇及其来源追溯。** 少数派簇是你的相关错误的早期预警系统。
- **强制执行有界轮次。** 没有"一直辩论直到达成一致"——那奖励谄媚。
- **将一致性与正确性分开。** 共识输出进入验证者；验证者独立于集成。
- **监控一致性率。** 急剧上升意味着从众偏差；急剧下降意味着模型漂移。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| BFT | "拜占庭容错" | Castro-Liskov 1999 协议，用于在 `f < n/3` 任意故障下达成共识。 |
| Byzantine（拜占庭） | "任何不良行为" | 一个可以撒谎、丢弃消息、静默失败的节点——除了安全崩溃外的任何行为。 |
| Confidence probe（置信度探测） | "你有多确定？" | 自报或校准器预测的概率，附加到投票上。 |
| Semantic clustering（语义聚类） | "相同答案，不同措辞" | 在计数投票之前对等效答案进行分组。 |
| Geometric median（几何中位数） | "鲁棒中心" | 最小化到样本点距离之和的点。对异常值鲁棒，不同于平均值。 |
| Monoculture（单一文化） | "相同模型，相同失败" | 当智能体共享训练数据或基础模型时的相关错误。 |
| Sycophantic conformity（谄媚从众） | "同意最大声的人" | 智能体的投票偏向于先/最大声说话的人。 |
| Core/Edge（核心/边缘） | "层级化 BFT" | WBFT 拆分：小型核心共识先达成，边缘节点跟随。限制延迟。 |

## 延伸阅读（Further Reading）

- [Castro & Liskov — Practical Byzantine Fault Tolerance (OSDI 1999)](https://pmg.csail.mit.edu/papers/osdi99.pdf) — 基础
- [CP-WBFT — Confidence-Probe Weighted BFT](https://arxiv.org/abs/2511.10400) — 按置信度加权投票
- [DecentLLMs — leaderless multi-agent consensus](https://arxiv.org/abs/2507.14928) — 几何中位数聚合
- [WBFT — Weighted BFT with Hierarchical Structure Clustering](https://arxiv.org/abs/2505.05103) — 核心/边缘拆分以限制延迟
- [Can AI Agents Agree?](https://arxiv.org/abs/2603.01213) — 标量一致性的脆弱性和欺骗性角色攻击



---

# 16-multi-agent-and-swarms/15-voting-debate-topology

# 投票、自一致性与辩论拓扑（Voting, Self-Consistency, and Debate Topology）

> 最便宜的聚合：采样 N 个独立智能体，多数投票。Wang 等人 2022 年的自一致性（self-consistency）用一个模型采样 N 次做到了这一点。多智能体用**异质性**智能体扩展它，以摆脱单一文化——不同的模型、不同的提示词、不同的温度、不同的上下文。超越多数投票，辩论拓扑很重要：MultiAgentBench（arXiv:2503.01935，ACL 2025）评估了星形/链形/树形/图形协调，发现**图形最适合研究**，超过约 4 个智能体后存在"协调税"。AgentVerse（ICLR 2024）记录了两种涌现模式——志愿者行为和从众行为——而从众既是一个特性（达成共识）又是一个风险（群体思维，课程 24）。本课程映射了拓扑空间，构建了每个变体，并测量了协调税。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 07（心智社会与辩论，Society of Mind and Debate），阶段 16 · 14（共识与 BFT，Consensus and BFT）
**时间：** ~75 分钟

## 问题（Problem）

辩论可以提高准确率（Du 等人，arXiv:2305.14325）。它也可以降低准确率。辩论是否有帮助取决于四个结构选择：

1. 谁和谁说话（拓扑）。
2. 多少轮（Du 2023：轮数和智能体数独立重要）。
3. 智能体是否是异质的（不同的基础模型打破单一文化）。
4. 是否存在对抗性声音（钢铁侠 vs 稻草人）。

将"运行 5 个智能体并投票"螺栓到一个任务上的团队通常在单智能体上退步。失败不是随机的。它们与拓扑和异质性相关。本课程就是拓扑地图。

## 概念（Concept）

### 自一致性，单模型基线

Wang 等人 2022 年（"Self-Consistency Improves Chain of Thought Reasoning"）在温度 > 0 时对同一模型采样 N 次，并对推理路径答案进行多数投票。在 GSM8K 上的结果：与单次贪心解码相比，N=40 样本带来了实质性收益。自一致性是多智能体投票的单智能体前身。

限制：自一致性使用一个基础模型。错误在构造上是相关的。如果模型有一个系统性偏差，所有 N 个样本都共享它。

### 多智能体投票，异质性扩展

用 N 个*不同*的智能体替换 N 个样本。不同的基础模型（Claude、GPT、Llama）、不同的提示词、不同的工具访问。好处：不相关的错误。成本：不同的智能体成本不同；协调它们增加了开销。

2026 年异质性辩论的规范名称是 **A-HMAD**——对抗性异质性多智能体辩论。并非普遍采用，但论文使用这个术语表示"不同模型辩论，这减少了单一文化崩溃的相关错误。"

### 四种拓扑

```
星形                 链形                树形                 图形

    ┌─A─┐           A─B─C─D         ┌──A──┐              A───B
    │   │                           │     │              │ × │
    B   C                           B     C              D───C
    │   │                          / \   / \
    D   E                         D   E F   G           (全连接)
```

星形：一个中心，所有其他只与中心对话。等价于监督器-工作者，没有反向通道。
链形：线性，每个智能体看到前一个的输出。类似 pipeline。
树形：层次化，由层次化智能体系统使用（课程 06）。
图形：任意到任意。包括全连接团和任意 DAG。

### 协调税（MultiAgentBench）

MultiAgentBench（MARBLE，ACL 2025，arXiv:2503.01935）在一个包含研究、编码和规划的任务套件上对星形、链形、树形、图形进行了基准测试。关键的测量结果：

- **图形**拓扑在研究任务上胜出。信息任意到任意流动；智能体可以相互批评。
- **星形**在快速答案事实性任务上胜出。中心过滤和整合。
- **链形**在逐步 pipeline 上胜出（分阶段改进）。
- **协调税**在图形拓扑中超过约 4 个智能体后出现。墙上时钟和 token 成本增长快于质量。

4 个智能体的上限是经验性的，不是基础性的。它反映了 2026 年 LLM 的上下文容量：每个智能体的上下文中填满了对等体的输出，增加第 N+1 个智能体的边际价值在每个都能看到每个之后下降。

### 多智能体辩论策略（"Should we be going MAD?"）

arXiv:2311.17371 是 2023 年 MAD 策略的综述。被其他人复现的关键发现：在相同预算下，与自一致性*结构相似*的 MAD 变体（独立采样 + 聚合）通常表现不如自一致性。MAD 在智能体真正异质且辩论具有对抗结构（一个智能体反对）时最有帮助。

### AgentVerse 涌现模式

AgentVerse（ICLR 2024）记录了即使没有显式设计，从多智能体辩论中涌现的两种行为：

- **志愿者行为。** 一个智能体未经提示就主动提供帮助（"我可以进行下一步"）。有用：它将工作分配给最有能力的智能体完成子任务。
- **从众行为。** 一个智能体调整其立场以匹配批评者，即使批评者是错的。这是辩论中等价的谄媚（课程 14）。

从众行为就是为什么辩论-直到-一致奖励霸凌者。有界轮次加上独立的裁判可以缓解。

### 异质性：实际推动准确率的旋钮

2024-2026 年实践文献中的一个模式：将你的 N 个智能体之一换成不同的基础模型，比将 N 增加 1 带来更大的准确率提升。直觉是单一文化——每个新的独立错误源比一个额外的相关样本更有价值。

在极限情况下，异质性胜过数量。在大多数具有清晰基础事实的任务上，三个不同的模型胜过五个相同模型的副本。

### 陪审团方法

Sibyl 框架（在 Minsky-LLM 文献中被引用）形式化了一个"陪审团"——一小组专业化的智能体，通过在每个阶段投票来完善答案。与简单的多数投票不同，陪审团有角色：一个智能体交叉检查，一个提供上下文，一个对可信度评分。陪审团方法是简单投票（便宜，容易单一文化）和完整 MAD（昂贵，容易从众）之间的中间点。

### 带辩论的投票何时主导

- 问题有基础事实（事实、数学、代码行为）。投票收敛是有意义的。
- 智能体可以访问不同的来源或工具（异质性可用）。
- 轮次是有界的（通常 2-3）并且有一个独立的裁判或验证者。
- 预算允许 3-5 个智能体。在图形拓扑上超过 5-7 个后，协调税占主导。

### 带辩论的投票何时有害

- 问题是意见型的。智能体收敛到看起来最自信的答案，而不是最正确的。
- 所有智能体共享一个基础模型。单一文化使共识失去意义。
- 轮次是无界的。从众每次都赢。
- 任务很简单。一个单智能体用 N=5 的自一致性更便宜且同样准确。

## 构建（Build It）

`code/main.py` 实现：

- `run_star(agents, hub, question)` ——中心轮询每个工作者，聚合。
- `run_chain(agents, question)` ——顺序完善。
- `run_tree(root, children, question)` ——深度 2 聚合的层次化。
- `run_graph(agents, question, rounds)` ——全对全辩论，有界轮次。
- 一个脚本化的异质性拨盘：每个智能体有一个 `error_bias` 指示其系统性错误程度。
- 一个测量工具，在 N=3、5、7 下运行每种拓扑并报告（准确率、总 token 数、模拟墙上时钟时间）。

运行：

```
python3 code/main.py
```

预期输出：拓扑 × N →（准确率、token、延迟）的表格。图形在研究风格任务上在 N=3-5 时胜出；星形在快速事实性任务上胜出；图形在 N=7 时显示协调税（延迟增长快于准确率）。

## 使用（Use It）

`outputs/skill-topology-picker.md` 是一个技能，读取任务描述并推荐拓扑（星形 / 链形 / 树形 / 图形）、N（智能体数量）、异质性概况（使用的基础模型）和轮次限制。

## 交付（Ship It）

对于任何集成：

- 从 **N=5 的自一致性**开始，使用一个强基础模型。这是便宜的基线。
- 如果准确率重要，升级到 **N=3 的异质性投票**。测量增量。
- 只有当任务有结构（研究、多步）且有界轮次可行时，才升级到**辩论拓扑**。
- 始终记录少数派簇。当少数派持续正确时，你有一个多样性信号。
- 同时基准测试墙上时钟和 token 数与准确率。"10 倍成本下的更好准确率"是一个商业决策。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Self-consistency（自一致性） | "采样 N 次，投票" | Wang 2022。单模型，N 个温度>0 样本，对推理路径多数投票。 |
| Heterogeneity（异质性） | "不同的模型" | 不同基础模型或提示词家族的集成。打破单一文化。 |
| MAD | "多智能体辩论" | 智能体在多轮中交换批评的通用术语。参见 Du 2023。 |
| A-HMAD | "对抗性异质性 MAD" | MAD 变体，强调不同模型 + 对抗结构。 |
| Topology（拓扑） | "谁和谁说话" | 星形、链形、树形、图形。决定信息流。 |
| Coordination tax（协调税） | "递减收益" | 在图形上超过约 4 个智能体后，成本增长快于质量。 |
| Volunteer behavior（志愿者行为） | "未经提示的帮助" | AgentVerse 涌现模式：智能体主动提出进行一步。 |
| Conformity behavior（从众行为） | "压力下同意" | AgentVerse 涌现模式：智能体与批评者对齐。 |
| Jury（陪审团） | "小型专业小组" | Sibyl 风格的集成，带有角色（检查者、上下文提供者、评分者）。 |

## 延伸阅读（Further Reading）

- [Wang et al. — Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171) — 单模型基线
- [Du et al. — Improving Factuality and Reasoning via Multiagent Debate](https://arxiv.org/abs/2305.14325) — 智能体 AND 轮次独立重要
- [MultiAgentBench / MARBLE](https://arxiv.org/abs/2503.01935) — 拓扑基准，显示图形最适合研究，链形最适合 pipeline
- [Should we be going MAD?](https://arxiv.org/abs/2311.17371) — MAD 策略综述；发现在同等预算下 MAD 通常输给自一致性
- [AgentVerse (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/file/578e65cdee35d00c708d4c64bce32971-Paper-Conference.pdf) — 志愿者和从众涌现模式
- [MARBLE repo](https://github.com/ulab-uiuc/MARBLE) — 参考基准实现



---

# 16-multi-agent-and-swarms/16-negotiation-bargaining

# 谈判与议价（Negotiation and Bargaining）

> 智能体就资源、价格、任务分配和条款进行谈判。2026 年的基准集很明确：NegotiationArena（arXiv:2402.05863）显示 LLM 可以通过角色操纵（"绝望"）将收益提高约 20%；"Measuring Bargaining Abilities"（arXiv:2402.15813）显示买方比卖方更难，规模没有帮助——他们的 **OG-Narrator**（确定性出价生成器 + LLM 叙述者）将成交率从 26.67% 提高到 88.88%；大规模自主谈判竞赛（arXiv:2503.06416）运行了约 18 万次谈判，发现**思维链隐藏**智能体通过向对手隐藏推理过程获胜；Bhattacharya 等人 2025 年在哈佛谈判项目指标上排名，Llama-3 最有效，Claude-3 激进，GPT-4 最公平。本课程实现契约网协议（FIPA 祖先，课程 02），连接一个 LLM 风格的买方/卖方，运行一个 OG-Narrator 风格的分解，并测量每个结构选择如何改变成交率。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 02（FIPA-ACL 遗产，FIPA-ACL Heritage），阶段 16 · 09（并行群网络，Parallel Swarm Networks）
**时间：** ~75 分钟

## 问题（Problem）

两个智能体需要就价格达成一致。让它们只用语言提示词自行处理时，2024-2026 年的 LLM 以令人惊讶的低比率成交（在 arXiv:2402.15813 中，在严格参数化的议价上约 27%）。规模不能解决这个问题：GPT-4 在议价上并不比 GPT-3.5 结构性地更好；它只是更擅长议价的*语言*。

根本问题是 LLM 混淆了两项工作——决定出价和叙述出价。OG-Narrator 将它们分离：一个确定性的出价生成器计算数值移动；LLM 只进行叙述。成交率跃升至约 89%。

这反映了一个经典的多智能体发现：将机制与通信层解耦胜出。契约网协议（Contract Net Protocol，FIPA 1996；Smith 1980）是参考任务市场机制。将 LLM 插入叙述槽，你就得到了一个现代的 LLM 驱动的任务市场。

## 概念（Concept）

### 契约网，一段话说完

Smith 1980 年的契约网协议：一个**管理者**广播一个**征求提案（cfp）**；**投标者**用包含其出价的 **propose** 消息响应；管理者选择一个赢家并向赢家发送 **accept-proposal**，向输家发送 **reject-proposal**。赢家执行工作。可选消息：**refuse**（投标者拒绝提案）。FIPA 将其编纂为 `fipa-contract-net` 交互协议。

### OG-Narrator 为什么胜出

"Measuring Bargaining Abilities of Language Models"（arXiv:2402.15813）观察到：

- LLM 经常违反议价规则（以无意义的价格出价，忽略对方的 ZOPA）。
- 它们锚定得不好（接受糟糕的首次出价；以象征性而非战略性金额还价）。
- 仅靠规模不能解决这些问题。更大的模型以类似的战略错误产生更合理的语言。

OG-Narrator 的分解：

```
           ┌──────────────────┐        ┌──────────────────┐
  状态 →   │ 出价生成器        │ 价格 → │  LLM 叙述者      │ → 消息
           │ (确定性的)        │        │  (编写人类风格   │
           │                   │        │   的伴随文字)    │
           └──────────────────┘        └──────────────────┘
```

出价生成器是一个经典的谈判策略：Rubinstein 议价模型、Zeuthen 策略，或简单的以牙还牙式价格变动。LLM 进行叙述。消息包含确定性的价格和自然语言的框架。

成交率跃升是因为：
- 价格保持在议价区间内。
- 锚定是战略性的，而不是情绪化的。
- LLM 做它擅长的事：写作。

### NegotiationArena 发现

arXiv:2402.05863 提供了规范基准。主要发现：

- LLM 可以通过采用角色（"我急于在周五前卖掉这个"）将收益提高约 20%——角色操纵是一个真实的策略。
- 公平/合作的智能体被对抗性智能体利用；防御需要显式的反姿态。
- 对称配对在大约 40% 的基准场景中收敛到不公平的结果。

这不是"LLM 是糟糕的谈判者。"这是"LLM 谈判得太多像人类了，包括可被利用的部分。"

### 思维链隐藏

大规模自主谈判竞赛（arXiv:2503.06416）跨多种 LLM 策略运行了约 18 万次谈判。获胜者向对手隐藏了其推理：

- 如果一个智能体将"我只会出到 75 美元；我的保留价是 70 美元"打印到一个公开可见的草稿板中，对手会读到它。
- 获胜者私下计算策略；输出通道只包含出价和最少的必要叙述。

这是 2026 年对经典博弈论的回声（Aumann 1976 关于理性和信息）：透露你的私人估值会损失收益。LLM 凭直觉不会认识到这一点，并愉快地在推理痕迹中打出其保留价，而这些痕迹对对手变得可见。

工程要点：将私人草稿板上下文与公共消息上下文分开。不是可选的。

### Bhattacharya 等人 2025 年——模型排名

在哈佛谈判项目指标上（原则性谈判、BATNA 尊重、利益互惠）：

- **Llama-3** 在达成交易方面最有效（成交率 + 收益）。
- **Claude-3** 是最激进的谈判者（高锚定、晚期让步）。
- **GPT-4** 是最公平的（跨配对的收益方差最小）。

这是 2025 年的快照。重点不是哪个模型在 2026 年 4 月胜出——而是不同的基础模型具有持久的谈判风格。异质性集成（课程 15）将此作为多样性来源包括在内。

### 通过契约网 + LLM 进行任务分配

契约网在 LLM 多智能体中的现代重用：

1. 管理者智能体将任务分解为单位。
2. 向工作者智能体广播带有任务描述的 `cfp`。
3. 每个工作者返回一个出价：`(price, eta, confidence)`，其中价格可以是 token、计算单位或美元。
4. 管理者选择赢家（一个或多个，取决于任务）并授予。
5. 被拒绝的工作者可以自由投标其他任务。

这可以扩展到 100 个以上的工作者，因为协调是广播和响应，而不是同步聊天。在生产中使用：Microsoft Agent Framework 的编排模式，一些 LangGraph 实现。

### LLM-利益相关者交互式谈判

NeurIPS 2024 引入了多方可评分游戏，带有**秘密分数**和**最低接受阈值**。每个利益相关者有私人效用；LLM 必须从消息中推断它们。这是双方议价到 N 方联盟形成的泛化。对于具有异构工作者能力的生产任务市场相关。

### 叙述 vs 机制规则

在所有 2024-2026 年的谈判基准中，一致的工程规则是：

> 让 LLM 叙述。不要让 LLM 计算价格。

如果出价需要是一个数字（价格、ETA、数量），从谈判状态确定性地生成它，并让 LLM 产生框架。如果出价需要是一个提案结构（任务分解、角色分配），让 LLM 起草它，但在发送前根据模式和约束检查进行验证。

## 构建（Build It）

`code/main.py` 实现：

- `ContractNetManager`、`ContractNetTask`、`Bid`——管理者 + 投标者，广播 cfp、收集提案、授予。
- `og_narrator_bargain(state, rng)`——OG-Narrator 买方：确定性的 Zeuthen 风格让步，向中点移动。
- `seller_response(state, rng)`——确定性卖方还价策略（两种风格的结构性基础事实）。
- `naive_llm_bargain(state, rng)`——模拟全 LLM 谈判者：以高方差选择价格，通常超出 ZOPA。
- 测量：1000 次试验的成交率，每次试验采样新的保留价。

运行：

```
python3 code/main.py
```

预期输出：naive-LLM 成交率约 65-75%；OG-Narrator 成交率约 85-95%；15-25 个百分点的差距是将出价生成从叙述中分解出来的结构性优势。另外还有一个包含三个投标者和一个任务的契约网任务市场分配示例。

## 使用（Use It）

`outputs/skill-bargainer-designer.md` 设计一个谈判协议：谁生成出价（确定性或 LLM）、谁叙述、私人草稿板如何与公共消息分离，以及如何监控成交率。

## 交付（Ship It）

生产谈判检查清单：

- **分离草稿板。** 私人状态永远不会到达对手的上下文。这是不可协商的。
- **确定性出价生成。** 价格、数量、ETA：计算，不要提示。
- **根据模式验证所有传入的出价。** 在协议边界拒绝超出 ZOPA 的出价。
- **限制轮次。** 最多 3-5 轮；在死锁时升级到调解者。
- **持续测量成交率和收益方差。** 下降的成交率是一个症状——通常是提示漂移或对手方的攻击。
- **记录所有被拒绝的提案及其确定性理由。** 对于契约网管理者，输掉的投标者需要理解原因。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Contract Net（契约网） | "任务市场" | Smith 1980、FIPA 1996。cfp + propose + accept/reject。规范的任务市场。 |
| ZOPA | "可能达成一致的区间" | 买方最高价和卖方最低价之间的重叠。超出此范围的出价无法成交。 |
| BATNA | "谈判协议的最佳替代方案" | 如果这笔交易失败，你的后备方案。设定你的保留价。 |
| OG-Narrator | "出价生成器 + 叙述者" | 分解：确定性出价，LLM 叙述。 |
| Zeuthen strategy（Zeuthen 策略） | "风险最小化让步" | 经典的出价生成器，基于风险限制做出让步。 |
| Rubinstein bargaining（Rubinstein 议价） | "交替出价均衡" | 带贴现的无限期议价的博弈论模型。 |
| CoT concealment（思维链隐藏） | "隐藏你的推理" | arXiv:2503.06416 中的获胜者保持私人草稿板；公共通道只显示出价。 |
| Persona manipulation（角色操纵） | "情感姿态" | arXiv:2402.05863：约 20% 来自绝望/紧急角色的收益提升。 |

## 延伸阅读（Further Reading）

- [NegotiationArena](https://arxiv.org/abs/2402.05863) — 基准；角色操纵和利用发现
- [Measuring Bargaining Abilities of Language Models](https://arxiv.org/abs/2402.15813) — OG-Narrator 和买方比卖方更难的结果
- [Large-Scale Autonomous Negotiation Competition](https://arxiv.org/abs/2503.06416) — 约 18 万次谈判；思维链隐藏胜出
- [LLM-Stakeholders Interactive Negotiation (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/984dd3db213db2d1454a163b65b84d08-Paper-Datasets_and_Benchmarks_Track.pdf) — 带秘密效用的多方可评分游戏
- [Smith 1980 — The Contract Net Protocol](https://ieeexplore.ieee.org/document/1675516) — 经典机制，IEEE Transactions on Computers



---

# 16-multi-agent-and-swarms/17-generative-agents-simulation

# 生成式智能体与涌现模拟（Generative Agents and Emergent Simulation）

> Park 等人 2023 年（UIST '23，arXiv:2304.03442）用三部分架构填充了 **Smallville**——一个 25 个智能体的沙箱：**记忆流**（自然语言日志）、**反思**（智能体关于自身流生成的更高级综合）、**计划**（天级行为，然后是子计划）。里程碑式的结果是情人节派对的涌现：一个智能体被种下"想办一个情人节派对"的种子，没有进一步的脚本，邀请函在整个人群中传播，协调了日期，派对发生了——从 24 个对其一无所知的智能体开始。消融实验显示所有三个组件对于可信度都是必需的。记录在案的失败是空间规范错误（进入已关闭的商店、共享单人浴室）。这是 2026 年智能体模拟和多智能体社会评估的参考架构。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 04（原语模型，Primitive Model），阶段 16 · 13（共享记忆，Shared Memory）
**时间：** ~75 分钟

## 问题（Problem）

大多数多智能体系统是紧密编写的团队：规划者规划、编码员编码、审查员审查。这对定义明确的任务有效。但它不能捕捉当智能体拥有记忆、优先级和开放世界时出现的涌现的、非脚本化的行为。研究、社会模拟以及日益增长的游戏 AI 需要这第二种类型。

Smallville 架构是其基准。在 Park 2023 之前，最好的智能体模拟是浅层的脚本跟随者；之后，该模式成为开放世界中生成式智能体的默认选择。如果你在 2026 年构建智能体模拟，你要么使用 Smallville 的三个组件，要么明确证明你为什么不使用。

## 概念（Concept）

### 三个组件

**记忆流。** 一个仅追加的观察、行动、反思和计划日志。每个条目都有一个时间戳、类型、描述（自然语言）和衍生元数据：**最近性**、**重要性**（智能体自评 1-10）和**相关性**（与当前查询的余弦相似度）。

```
[2026-02-14 09:12:03] observation: Isabella Rodriguez asked me if I like jazz
[2026-02-14 09:14:22] reflection:   I enjoy long conversations about music
[2026-02-14 10:05:00] plan:         Attend Isabella's Valentine's Day party tonight
```

记忆检索结合三个分数：`score = w_recency * e^(-decay * age) + w_importance * importance + w_relevance * cos_sim`。Top-k 条目进入当前提示词。

**反思。** 周期性地（每 N 个记忆或在重要事件时），智能体从最近的记忆生成更高级的综合。反思条目回到流中，并且像任何其他记忆一样可检索。这就是智能体如何构建"理解"——架构中相当于长期信念的东西。

**计划。** 自上而下的分解。首先，天级计划的大致轮廓（"去工作，和 Klaus 吃晚饭"）。然后小时级计划。然后行动级计划。计划是可修订的：当一个观察与计划冲突时，智能体重新规划受影响的片段。

### 为什么所有三个都重要（消融）

Park 等人运行了分别去掉观察、反思和计划的消融实验。每个消融都会损害可信度：

- 没有**观察**，智能体会错过上下文并基于过时的信念行事。
- 没有**反思**，智能体无法形成更高级的信念；交互保持浅层。
- 没有**计划**，行为变成反应性噪音；目标消散。

来自人类评分者的可信度分数在所有三个都存在时最高；去掉任何一个都会产生可测量的退步。

### 情人节涌现

一个智能体 Isabella Rodriguez 被种下目标"想在 2 月 14 日下午 5 点在 Hobbs Cafe 举办一个情人节派对。"其他 24 个智能体没有收到这样的种子。在模拟的日子里：

1. Isabella 的计划包括邀请人们。
2. 每个邀请成为邻居记忆流中的一个观察。
3. 该邻居的反思生成信念："Isabella 在举办一个派对。"
4. 该邻居的计划包括"参加 2 月 14 日的派对。"
5. 邻居告诉其他邻居。邀请在没有中央协调的情况下传播。
6. 2 月 14 日下午 5 点，几个智能体聚集在 Hobbs Cafe。

这就是技术意义上的涌现：系统级行为（一个派对）从局部交互（双边邀请 + 个人计划）中产生，没有中央编排器。

### 记录在案的失败模式

Park 等人明确记录了：

- **空间规范错误。** 智能体走进已关闭的商店。智能体试图使用同一个单人浴室。智能体在不适合进餐的房间里吃饭。模型不能仅从环境中推断社会物理规范。
- **记忆溢出。** 深度模拟运行导致记忆检索成本增长。实际缓解措施：定期记忆压缩（总结和修剪）和低重要性条目的衰减。
- **反思幻觉。** 反思可以发明在记忆流中不存在的关系。缓解措施：在反思提示词中包含源记忆 ID，并在检索时进行验证。

这些是与生产相关的失败模式：任何 2026 年的智能体模拟都会继承它们。

### 三组件实现规则

1. **记忆是仅追加的。** 永远不要改变一个记忆条目。更正是新条目。
2. **重要性分数是便宜的。** 在写入时调用 LLM 对重要性进行 1-10 评分。缓存分数。
3. **检索是排序的，而不是过滤的。** 用组合分数做 top-k；不要使用硬过滤器（会丢失上下文）。
4. **反思定期运行。** 当未处理记忆的重要性总和超过阈值时触发（例如 150）。
5. **计划是可修订的。** 当一个新观察与计划冲突时，只重新生成受影响的片段，而不是整个计划。

### Smallville 之外的生成式智能体

2024-2026 年的后续文献扩展了架构：

- **用于政策/市场研究的多智能体社会模拟。** 类似 Smallville 的人口模拟用户对功能的响应。比 A/B 测试更快；准确性有争议。
- **游戏的 NPC AI。** 带有 Smallville 智能体的 RPG 产生涌现的故事情节，而不是脚本化的任务。
- **生成式智能体评估基准。** 不再是任务准确性，指标变成长期运行中的可信度 + 行为一致性。

该架构是参考。扩展交换组件（用于记忆的向量存储、检索增强的反思、神经符号计划），但保持三部分结构。

### 为什么这对多智能体工程重要

Smallville 是概念的证明，即当组件正确时，多智能体涌现是便宜的。该架构现在已经在开源模型上被复现（较小的 LLM 优雅地失去可信度，而不是急剧地）。任何需要**涌现社会行为**的生产系统都使用这种形状。任何需要**严格任务执行**的系统使用本阶段早期的监督器 / 角色 / 原语模式。

## 构建（Build It）

`code/main.py` 用标准库 Python 和脚本化智能体策略（没有真正的 LLM）实现了三个组件。演示以微型方式再现了情人节派对的涌现：

- `MemoryStream` ——仅追加日志，带最近性/重要性/相关性检索。
- `reflect(stream)` ——对最近高重要性记忆的脚本化反思。
- `plan(agent_state)` ——基于当前信念的天级和小时级计划。
- 场景：5 个智能体。智能体 1 从"下午 5 点举办派对"开始。在模拟的 tick 中，邀请传播，智能体聚集。

运行：

```
python3 code/main.py
```

预期输出：逐 tick 的跟踪。在最后一个 tick，5 个智能体中至少有 3 个在计划中显示派对，并且它们在派对地点聚集。单一的种子产生了协调的到达，没有任何编排器。

## 使用（Use It）

`outputs/skill-simulation-designer.md` 设计一个生成式智能体模拟：智能体数量、记忆模式、反思节奏、计划周期和评估指标。

## 交付（Ship It）

生产模拟的规则：

- **记忆就是数据库。** 在规模上选择一个真正的存储（向量数据库、Postgres）。内存中的标准库用于原型。
- **记录检索跟踪。** 对每个动作，记录驱动它的 top-k 记忆。这是你的调试能力。
- **预算每个智能体的 token。** 每个智能体的检索 + 反思 + 计划每个 tick 是 O(k) 次 LLM 调用。N 个智能体 × T 个 tick × 每次调用的调用次数可能远超你的预算。
- **定期压缩记忆。** 总结和修剪低重要性条目。保留策略是一个设计决策，而不是一个细节。
- **显式检测空间/社会规范违规。** 架构不会学习它们。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Memory stream（记忆流） | "智能体的日记" | 观察、行动、反思、计划的仅追加日志。 |
| Recency（最近性） | "记忆有多新" | 按年龄的指数衰减分数。 |
| Importance（重要性） | "智能体有多在意" | 写入时自评 1-10。缓存。 |
| Relevance（相关性） | "与当前查询的相关程度" | 余弦相似度（基于嵌入的）。 |
| Reflection（反思） | "高级信念" | 从最近记忆生成的综合，作为新记忆重新摄入。 |
| Plan（计划） | "天/小时/行动分解" | 自上而下的计划树。当观察矛盾时可修订。 |
| Smallville | "Park 2023 的沙箱" | 25 个智能体的模拟，产生了情人节涌现。 |
| Believability（可信度） | "质量指标" | 人类评分者评估行为是否看起来像一个合理的智能体。 |

## 延伸阅读（Further Reading）

- [Park et al. — Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442) — 参考架构
- [UIST '23 paper page](https://dl.acm.org/doi/10.1145/3586183.3606763) — 出版 venue
- [Smallville code release](https://github.com/joonspk-research/generative_agents) — 参考 Python 实现
- [Hayes-Roth 1985 — A Blackboard Architecture for Control](https://www.sciencedirect.com/science/article/abs/pii/0004370285900639) — 结构化记忆智能体的先前工作



---

# 16-multi-agent-and-swarms/18-theory-of-mind-coordination

# 心智理论与涌现协调（Theory of Mind and Emergent Coordination）

> Li 等人（arXiv:2310.10701）显示，在合作文本游戏中，LLM 智能体表现出**涌现的高阶心智理论**——推理另一个智能体对第三个智能体信念的信念——但由于上下文管理和幻觉而在长期规划上失败。Riedl（arXiv:2510.05174）跨人口测量了高阶协同，发现**只有**在 ToM 提示条件下才产生身份链接分化和目标导向互补性；较低容量的 LLM 只显示虚假的涌现。也就是说，协调涌现是提示条件性和模型依赖的，不是免费的。本课程实现一个最小的 ToM 感知智能体，在有和没有 ToM 提示的情况下运行一个合作任务，并根据 Riedl 2025 协议测量协调增量。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 07（心智社会与辩论，Society of Mind and Debate），阶段 16 · 17（生成式智能体，Generative Agents）
**时间：** ~75 分钟

## 问题（Problem）

多智能体协调通常看起来很神奇：智能体分工、相互预期、避免冗余。通常这种"涌现"是提示工程的产物——有人告诉智能体要"协调。"移除提示，移除协调。

Riedl 2025 年的发现更严格：在受控条件下，协调只在智能体被提示推理**其他智能体的心智**（ToM）时涌现。没有 ToM 提示，即使是强模型也显示出无法经受统计控制的协调模式。这对生产很重要：团队交付"多智能体协调"功能，这些功能是提示依赖和脆弱的。

本课程将 ToM 视为一个特定的能力（推理关于信念的信念），构建一个最小的 ToM 感知智能体，并测量真正的协调是什么样的，对比提示装饰是什么样的。

## 概念（Concept）

### ToM 的含义

发展心理学：3 岁孩子认为任何人的内心世界与他们匹配。5 岁孩子理解其他人有不同的信念。7 岁孩子推理关于信念的信念（"她认为我认为球在杯子下面。"）这些是零阶、一阶和二阶 ToM。

对于 LLM 智能体，ToM 阶次映射为：

- **零阶：** 没有对他人建模。智能体仅根据自己的观察行动。
- **一阶：** 智能体有每个其他智能体信念的模型。"Alice 相信 X。"
- **二阶：** 智能体建模递归信念。"Alice 相信 Bob 相信 X。"

Li 等人 2023 年发现，一阶和二阶 ToM 在合作游戏中在 LLM 智能体中涌现，但在长期周期和不可靠通信下退化。

### Sally-Anne 测试，简要说明

1985 年的错误信念测试：Sally 把弹珠放在篮子 A 里，离开。Anne 把它移到篮子 B。Sally 回来时会看哪里？有一阶 ToM 的孩子说篮子 A（Sally 的信念与现实不同）。没有的孩子说篮子 B。

GPT-4 时代的 LLM 在直白地呈现时能通过 Sally-Anne 风格的测试。当叙述很长、场景变化几次或问题间接表达时，它们会失败。这是 2026 年生产 LLM 中 ToM 的实际情况。

### Riedl 的协调测量

Riedl（arXiv:2510.05174）构建了一个人口规模测试：N 个智能体，一个合作目标，可变的提示条件。测量：

1. **身份链接分化。** 智能体是否随时间发展出稳定的角色区分？
2. **目标导向互补性。** 智能体的行动是否相互补充（不同的子任务）而不是重复？
3. **高阶协同。** 一个统计度量，衡量团队是否实现了任何子集都无法实现的目标。

结果：只在 ToM 提示条件下，所有三个指标才产生高于基线的信号。没有 ToM 提示，中等容量模型的指标接近随机水平。大模型在没有显式 ToM 提示的情况下显示出一些协调，但效果比显式提示小。

### 协调幻觉

没有统计控制，演示中的"涌现协调"通常反映：

- 内嵌协调的提示工程（说"合作"的系统提示词）。
- 观察者偏差（我们看到我们期望的模式）。
- 事后选择成功的运行。

将"涌现协调"作为卖点但没有可测量信号的生产系统应该被视为营销。在声明之前先测量。

### 一个最小的 ToM 感知智能体

结构：

```
智能体状态:
  自己的信念:    {智能体相信的事实}
  他人模型:     {其他智能体 ID -> {归属于他们的信念}}
  最近 N 个行动: [其他人行动的历史]

观察更新:
  - 从直接观察更新自己的信念
  - 根据他们的行动 + 先前的信念更新他人模型[智能体 ID]

行动选择:
  - 枚举候选行动
  - 对每个，预测每个其他智能体下一步会做什么（基于建模的信念）
  - 选择在这些预测下最大化联合结果的行动
```

`other_models` 属性是 ToM 状态。一阶 ToM 只保留一个层级。二阶 ToM 增加 `other_models[i][other_models_of_j]`——我认为智能体 i 认为智能体 j 相信什么。

### 为什么长期周期有害

Li 等人记录了：上下文限制导致智能体忘记哪个信念属于谁。幻觉向其他智能体模型添加虚假信念。两者都产生"我以为他认为 X"的错误，随时间复合。

论文中和 2024-2026 年后续工作中记录的缓解措施：

- **提示词中的显式 ToM 状态。** 结构化格式：`{agent_id: belief_list}`。强制检索以保持身份-信念绑定。
- **较短的推理链。** 每回合更少的 ToM 更新减少复合幻觉。
- **外部 ToM 存储。** 在 LLM 上下文之外维护模型；每回合只注入相关部分。

### ToM 在生产中哪里失败

- **对抗性设置。** 具有良好 ToM 的智能体更容易被操纵（你可以建模它们对你怎么想，然后利用）。
- **异构团队。** 当模型不同时，对一个对手有效的 ToM 模型不能泛化。
- **依赖基础事实的任务。** ToM 是关于信念的；如果正确性取决于事实，ToM 可能是一个干扰。

### 你实际可以测量的协调

团队协调是真实的而不是提示装饰的三个实际信号：

1. **随时间互补性。** 在多回合任务中，智能体的行动是否覆盖不相交的子任务？
2. **预期。** 智能体 A 在 T+1 回合的行动是否取决于对 B 在 T+2 回合行动的预测，且该预测被证明是正确的？
3. **纠正。** 当 A 在 T 回合误读 B 的信念时，A 是否在 T+2 回合纠正？

这些在已记录的多智能体系统中是可测量的。它们是"协调"叙述的实质性版本。

## 构建（Build It）

`code/main.py` 实现：

- `ToMAgent` ——跟踪自己的信念和每个其他智能体的信念模型。
- 一个合作任务：三个智能体必须从三个盒子中收集三个代币；每个盒子只能放一个代币。智能体不能通信；它们从彼此的行动中推断意图。
- 两种配置：`zeroth_order`（无 ToM）和 `first_order`（具有一层信念模型的 ToM）。
- 在 200 次随机试验中测量：完成率、重复率（两个智能体 targeting 同一个盒子）、完成所需的平均回合数。

运行：

```
python3 code/main.py
```

预期输出：零阶智能体以约 35% 的比率重复工作，并在 10 回合内完成约 60% 的试验。一阶 ToM 智能体以约 5% 的比率重复，并完成约 95%。增量是可测量的协调效应。

## 使用（Use It）

`outputs/skill-tom-auditor.md` 是一个技能，审计多智能体系统的"涌现协调"声明。检查提示装饰、与对照组的统计显著性，以及测量的互补性。

## 交付（Ship It）

协调声明检查清单：

- **控制条件。** 你的系统的一个版本，没有协调提示。测量两者。
- **统计检验。** 系统和控制之间的差异在你的指标上是否在 `p < 0.05` 显著？
- **互补性测量。** 随时间行动不重叠的程度，而不仅仅是最终成功。
- **失败案例日志。** 当智能体协调失误时，ToM 状态看起来是什么样的？
- **模型容量披露。** 如果效果在较小模型上消失，如实说明。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Theory of Mind（心智理论） | "理解他人的心智" | 建模另一个智能体信念的能力。按阶次分级（0、1、2+）。 |
| Sally-Anne test（Sally-Anne 测试） | "错误信念测试" | 1985 年发展心理学；LLM 通过简单版本，在复杂版本上失败。 |
| First-order ToM（一阶 ToM） | "A 相信 X" | 建模一个他人关于事实的信念。 |
| Second-order ToM（二阶 ToM） | "A 相信 B 相信 X" | 递归建模深一层。 |
| Identity-linked differentiation（身份链接分化） | "随时间稳定的角色" | Riedl 的指标：角色持续存在，不是随机的。 |
| Goal-directed complementarity（目标导向互补性） | "不相交的行动" | 智能体 targeting 不同的子任务，而不是相同的。 |
| Higher-order synergy（高阶协同） | "团队超过任何子集" | Riedl 用于真正协调的统计度量。 |
| Coordination illusion（协调幻觉） | "看起来协调" | 没有可测量信号的提示装饰的协调外观。 |

## 延伸阅读（Further Reading）

- [Li et al. — Theory of Mind for Multi-Agent Collaboration via Large Language Models](https://arxiv.org/abs/2310.10701) — 合作游戏中涌现的 ToM；长期周期失败模式
- [Riedl — Emergent Coordination in Multi-Agent Language Models](https://arxiv.org/abs/2510.05174) — 人口规模测量；ToM 提示是承重条件
- [Premack & Woodruff — Does the chimpanzee have a theory of mind?](https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/does-the-chimpanzee-have-a-theory-of-mind/1E96B02CD9850E69AF20F81FA7EB3595) — 1978 年 ToM 概念的起源
- [Baron-Cohen, Leslie, Frith — Does the autistic child have a theory of mind?](https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/does-the-autistic-child-have-a-theory-of-mind/) — Sally-Anne 论文（1985）



---

# 16-multi-agent-and-swarms/19-swarm-optimization-pso-aco

# 用于 LLM 的群体优化（PSO、ACO）（Swarm Optimization for LLMs (PSO, ACO)）

> 生物启发优化正在 LLM 中卷土重来。**LMPSO**（arXiv:2504.09247）使用 PSO，其中每个粒子的速度是一个提示词，LLM 生成下一个候选；在结构化序列输出（数学表达式、程序）上表现良好。**Model Swarms**（arXiv:2410.11163）将每个 LLM 专家视为模型权重流形上的 PSO 粒子，报告称在 9 个数据集上仅用 200 个实例就在 12 个基线上实现了 **13.3% 的平均增益**。**SwarmPrompt**（ICAART 2025）将 PSO + 灰狼混合用于提示词优化。**AMRO-S**（arXiv:2603.12933）是受 ACO 启发的信息素专家，用于多智能体 LLM 路由——**4.7 倍加速**、可解释的路由证据、将推理与学习解耦的质量门控异步更新。本课程在提示词参数空间上实现 PSO，在智能体路由上实现 ACO，测量这些经典算法为何适合 LLM 时代，以及何时不适合。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 09（并行群网络，Parallel Swarm Networks），阶段 16 · 14（共识与 BFT，Consensus and BFT）
**时间：** ~75 分钟

## 问题（Problem）

你有一个在任务评估上得分 62% 的提示词。你想要改进它。天真的做法是无梯度的手动调整，扩展性很差。强化学习需要奖励信号和足够的 rollout 来训练。通过提示词进行反向传播实际上是不可能的——提示词是一个离散的字符串，不是一个可微参数。

经典生物启发优化——用于连续搜索空间的 PSO，用于路径选择的 ACO——正是为此设计：无梯度、基于群体、每次评估便宜。将它们与 LLM 配对用于无梯度搜索步骤，你就得到了一个令人惊讶地实用的优化器。

同样的模式适用于多智能体系统中的智能体*路由*。一个 ACO 风格的信息素轨迹记录了哪个智能体在哪种任务类型上表现最好，让路由器利用轨迹，并衰减信息素以便可以重新发现路由。

## 概念（Concept）

### PSO 复习（Kennedy & Eberhart 1995）

粒子群优化：在连续搜索空间中的粒子群体。每个粒子有位置 `x_i` 和速度 `v_i`。每次迭代：

```
v_i <- w * v_i + c1 * r1 * (p_best_i - x_i) + c2 * r2 * (g_best - x_i)
x_i <- x_i + v_i
evaluate fitness(x_i)
update p_best_i if improved
update g_best if global best
```

其中 `p_best` 是粒子自身的最佳，`g_best` 是群体的最佳，`w, c1, c2` 是惯性 + 认知 + 社会权重，`r1, r2` 是随机因子。

### PSO 在 LLM 输出上——LMPSO

arXiv:2504.09247 将 PSO 适配用于 LLM 生成的结构化输出（数学表达式、程序）。每个粒子是一个候选输出。速度是一个*提示词*，描述如何将当前输出向个人/全局最佳修改。LLM 从速度提示词生成新的输出。速度的"惯性"是一个类似于"做小的增量更改"的提示词。

这在以下情况下工作良好：
- 输出是结构化的（可解析的、可评估的）。
- 适应度是自动的（测试运行、算术评估）。
- 群体较小（约 10-30 个粒子），这样总的 LLM 调用保持可控。

当适应度需要人类审查时效果不佳——每次迭代的成本变得过高。

### Model Swarms（模型群）

arXiv:2410.11163 将 PSO 从输出层转移到*模型*层。每个"粒子"是一个专家 LLM（参数）。群通过无梯度更新将参数向集体最佳移动。报告：在 9 个数据集上，12 个基线平均增益 13.3%，每次迭代仅用 200 个实例。

关键的见解是，LLM 专家模型已经在共享的参数流形中相近（适配器权重、LoRA 增量）。在这个低维子空间上的 PSO 是便宜且有效的。

### ACO 复习（Dorigo 1992）

蚁群优化：蚂蚁遍历一个图；每条路径有一个信息素轨迹。蚂蚁移动概率按信息素强度加权。完成任务的蚂蚁沉积与解决方案质量成比例的信息素。信息素随时间衰减。

### AMRO-S——用于智能体路由的 ACO

arXiv:2603.12933 使用 ACO 进行多智能体路由。每个任务类型是一个"目的地"；每个智能体是一条可能的路由。信息素加强产生良好输出的路由。关键贡献：

- **可解释的路由证据。** 信息素强度是一个人可读的信号。
- **质量门控异步更新。** 信息素只在质量检查通过后更新，将推理与学习解耦。
- **在多智能体路由基准上实现 **4.7 倍加速****。

质量门很重要：没有它，快速但错误的智能体会积累信息素，系统锁定在错误路由上。

### 何时对 LLM 使用 PSO / ACO

**使用 PSO 当：**
- 搜索空间是连续的或映射到连续参数（提示词嵌入、LoRA 权重、数值生成参数）。
- 适应度便宜且自动。
- 群体可以很小（10-30）。

**使用 ACO 当：**
- 你有一个路由或路径选择问题。
- 决策随时间强化（相同的任务类型重复出现）。
- 你需要路由决策的可解释证据。

**当两者都不使用时：**
- 适应度需要人类审查（每次迭代太贵）。
- 搜索空间是离散和组合的，PSO 无法覆盖（使用遗传算法）。
- 实时决策需要严格的延迟（PSO/ACO 相对于单遍启发式收敛较慢）。

### 为什么生物启发仍然胜出

基于梯度的方法需要可微信号。LLM 输出和路由决策不是平凡可微的。伪梯度方法（强化学习路由器、DPO 风格提示词调谐器）有效但需要昂贵的训练。

PSO 和 ACO 只需要一个*评估者*函数。如果你能对候选输出或路由决策打分，你就可以在空间上优化。这使得适用性的门槛低得多。

### 实际限制

- **群体预算。** N 个粒子 × T 次迭代 × 每次评估的成本。对于每次调用约 $0.02 的 LLM 评估，运行 50 次迭代的 20 粒子 PSO 花费约 $20。相应规划。
- **探索 vs 利用。** 信息素衰减率和 PSO 惯性权衡；衰减太快 → 忘记解决方案；太慢 → 卡在早期局部最优上。
- **灾难性漂移。** 如果适应度景观变化（新数据分布），两种算法都可能收敛然后发散。监控最佳适应度稳定性。

## 构建（Build It）

`code/main.py` 实现：

- `LMPSO` ——在数值提示词参数上（温度、top_k 权重）的 PSO。每个粒子的"LLM 生成"被模拟为脚本化的适应度函数。运行算法 30 次迭代并显示 g_best 收敛。
- `AMRO_S` ——ACO 风格路由。3 个智能体，4 种任务类型，信息素矩阵，100 个路由任务。打印（任务类型 → 智能体选择）分布随时间变化，以显示轨迹形成。
- 比较：在相同任务流上的随机路由 vs ACO 路由。测量质量和延迟。

运行：

```
python3 code/main.py
```

预期输出：
- LMPSO：g_best 适应度在 30 次迭代中从随机提升到接近最优。
- AMRO-S：信息素表在每种任务类型的正确智能体上稳定；ACO 路由在质量上比随机好约 30-40%，并且还减少了延迟（更少的重试）。

## 使用（Use It）

`outputs/skill-swarm-optimizer.md` 帮助在 PSO、ACO、遗传算法和基于梯度的优化器之间为 LLM / 智能体优化问题做出选择。

## 交付（Ship It）

- **从小开始。** 10-20 个粒子，20-50 次迭代。只有在收敛曲线显示明确的增益时才扩大规模。
- **记录每次迭代的信息素或 g_best。** 没有跟踪的调试群体优化器是痛苦的。
- **质量门控更新。** 特别是对于 ACO 路由：快速但错误的智能体不得积累信息素。
- **在分布变化时重置衰减。** 当你的评估分布改变时，老化的信息素是过时的；暂时重置或加倍衰减率。
- **限制每次迭代的成本。** 发出每次迭代成本的指标。每次迭代花费 $500 且增益 0.5% 的 PSO 是不可交付的。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| PSO | "粒子群优化" | Kennedy-Eberhart 1995。基于群体的无梯度优化器。 |
| ACO | "蚁群优化" | Dorigo 1992。通过信息素轨迹的路径/路由优化。 |
| LMPSO | "带 LLM 生成的 PSO" | arXiv:2504.09247。速度是一个提示词；LLM 产生候选。 |
| Model Swarms（模型群） | "专家权重上的 PSO" | arXiv:2410.11163。模型参数子空间上的无梯度更新。 |
| AMRO-S | "用于智能体路由的 ACO" | arXiv:2603.12933。任务类型 × 智能体的信息素矩阵。 |
| p_best / g_best | "个人/全局最优" | 每个粒子和群体范围内迄今为止找到的最佳解决方案。 |
| Pheromone（信息素） | "路由记忆" | 边上的强度；随时间衰减；在质量上沉积。 |
| Quality-gated update（质量门控更新） | "只从好的运行学习" | 信息素沉积以质量检查为条件。 |
| Catastrophic drift（灾难性漂移） | "分布变化" | 适应度景观变化；旧的 p_best 和信息素变得过时。 |

## 延伸阅读（Further Reading）

- [Kennedy & Eberhart — Particle Swarm Optimization](https://ieeexplore.ieee.org/document/488968) — 1995 年 PSO 论文
- [Dorigo — Ant Colony Optimization](https://www.aco-metaheuristic.org/about.html) — 1992 年 ACO 基础
- [LMPSO — Language Model Particle Swarm Optimization](https://arxiv.org/abs/2504.09247) — 用于结构化 LLM 输出的 PSO
- [Model Swarms — gradient-free LLM expert optimization](https://arxiv.org/abs/2410.11163) — 模型权重子空间上的 PSO
- [AMRO-S — ant-colony multi-agent routing](https://arxiv.org/abs/2603.12933) — 信息素驱动路由，带质量门



---

# 16-multi-agent-and-swarms/20-marl-maddpg-qmix-mappo

# MARL——MADDPG、QMIX、MAPPO

> 多智能体协调的强化学习遗产，2026 年仍然为 LLM 智能体系统提供信息。**MADDPG**（Lowe 等人，NeurIPS 2017，arXiv:1706.02275）引入了集中训练分散执行（CTDE）：每个评论家在训练期间看到所有智能体的状态和行动；在测试时只运行局部 actor。适用于合作、竞争和混合设置。**QMIX**（Rashid 等人，ICML 2018，arXiv:1803.11485）是带单调混合网络的值分解；每个智能体的 Q 组合成联合 Q，使得 `argmax` 干净地分布——在 StarCraft Multi-Agent Challenge（SMAC）上占主导。**MAPPO**（Yu 等人，NeurIPS 2022，arXiv:2103.01955）是带集中值函数的 PPO；在粒子世界、SMAC、Google Research Football、Hanabi 上"出奇地有效"，只需极少调优。这些支撑了必须分散行动的智能体团队的训练策略。MAPPO 是 **2026 年合作 MARL 的默认基线**。本课程从一个小的网格世界玩具构建每个算法，并在触及 LLM 智能体训练之前将这三个想法植入肌肉记忆。

**类型：** 学习（Learn）
**语言：** Python（标准库，stdlib，小型无 NumPy 实现）
**前置条件：** 阶段 09（强化学习，Reinforcement Learning），阶段 16 · 09（并行群网络，Parallel Swarm Networks）
**时间：** ~90 分钟

## 问题（Problem）

LLM 智能体系统越来越多地训练用于智能体间协调的策略：何时 defer、何时行动、调用哪个对等体。告诉你如何训练这种策略的文献是多智能体强化学习（MARL），它先于 LLM 浪潮，并有一小套主导算法。

没有模式词汇来阅读 MARL 论文是痛苦的。集中训练分散执行（CTDE）、值分解和集中评论家不是流行词——它们是针对特定问题的具体答案：

- 独立 RL（每个智能体独自学习）从每个智能体的角度来看是非平稳的。不好。
- 集中式 RL（一个智能体控制所有）不能扩展且违反执行约束。
- CTDE 获得了两者的好处：用全局信息训练，用局部策略部署。

## 概念（Concept）

### 论文使用的三种环境

- **粒子世界（多智能体粒子环境）。** 具有合作/竞争任务的简单 2D 物理。MADDPG 的原始测试台。
- **StarCraft Multi-Agent Challenge（SMAC）。** 合作微观管理，部分观察。QMIX 的测试台。离散行动，连续状态。
- **Google Research Football、Hanabi、MPE。** MAPPO 基准。

不同的环境有不同的行动/观察类型。算法相应选择。

### MADDPG（2017）——CTDE 模式

每个智能体 `i` 有一个 actor `mu_i(o_i)`，将自身的观察映射到行动。每个智能体还有一个评论家 `Q_i(x, a_1, ..., a_n)`，在训练期间看到所有观察和所有行动。Actor 通过策略梯度针对评论家的评估进行更新。

```
actor 更新:    grad_theta_i J = E[grad_theta mu_i(o_i) * grad_a_i Q_i(x, a_1..n) at a_i=mu_i(o_i)]
critic 更新:   TD on Q_i(x, a_1..n) given next-state joint estimate
```

为什么 CTDE：在训练时，我们知道每个人的行动；我们用它来减少每个评论家的方差。在部署时，每个智能体只看到 `o_i` 并调用 `mu_i(o_i)`。

失败模式：评论家随 N 个智能体增长（输入包括所有行动）。没有近似，无法扩展到约 10 个以上的智能体。

### QMIX（2018）——值分解

仅合作。全局奖励是每个智能体 Q 值的单调函数之和：

```
Q_tot(tau, a) = f(Q_1(tau_1, a_1), ..., Q_n(tau_n, a_n)),   df/dQ_i >= 0
```

单调性保证了 `argmax_a Q_tot` 可以通过每个智能体独立选择 `argmax_{a_i} Q_i` 来计算。这正是你需要的**分散执行属性**。在训练时，一个混合网络从每个智能体的 Q 产生 `Q_tot`。

为什么 QMIX 在 SMAC 上胜出：合作的 StarCraft 微观管理具有同质智能体、局部观察、全局奖励——非常适合值分解。

失败模式：单调性约束是限制性的；一些任务具有不是单调可分解的奖励结构（一个智能体为团队牺牲）。扩展（QTRAN、QPLEX）放宽了这一点。

### MAPPO（2022）——被忽视的默认值

多智能体 PPO：带集中值函数的 PPO。每个智能体有自己的策略；所有智能体共享（或每个智能体有）看到完整状态的值函数。Yu 等人 2022 年在五个基准上将 MAPPO 与 MADDPG、QMIX 及其扩展进行了比较，发现：

- MAPPO 在粒子世界、SMAC、Google Research Football、Hanabi、MPE 上匹配或超过 off-policy MARL 方法。
- 需要最少的超参数调优。
- 稳定训练；跨种子可复现。

社区在本论文之前低估了 on-policy MARL。在 2026 年，MAPPO 是合作 MARL 的默认基线；任何新方法必须击败它。

### 为什么 LLM 智能体工程师应该关心

三个直接用途：

1. **路由器训练。** 一个元智能体选择哪个子智能体处理一个任务。这是一个具有 N 个分散子智能体和一个集中路由器的 MARL 问题。MAPPO 适合。
2. **角色涌现。** 在生成式智能体模拟中，训练智能体随时间采用互补角色是一个伪装下的 MARL 问题。QMIX 风格的值分解通过构造强制互补性。
3. **多智能体工具使用。** 当智能体共享工具并竞争预算时，通过 CTDE 训练它们产生可部署的局部策略，尊重资源约束。

实际注意事项：在 2026 年，大多数生产 LLM 智能体系统提示其策略而不是训练它们。MARL 在你拥有（a）大量交互数据、（b）清晰的奖励信号和（c）投资训练基础设施的意愿时才会发挥作用。

### CTDE 作为超越 RL 的设计模式

即使没有训练，CTDE 也是一个有用的架构模式：

- 在*设计*期间，假设完整的团队可见性。
- 在*运行时*，强制执行分散执行：每个智能体只看到 `o_i`。

该模式强制你保持每个智能体状态显式，并提前思考部分可观察性。许多生产多智能体系统静默地假设处处共享状态——CTDE 纪律防止了这一点。

### 非平稳性问题

当多个智能体同时学习时，每个智能体的环境（包括其他智能体的策略）是非平稳的。经典的单智能体 RL 证明失效。本课程中的 MARL 算法都解决了这个问题：

- MADDPG：全局评论家看到所有行动，因此其值估计是平稳的。
- QMIX：值分解将学习移动到联合 Q 空间，其中最优性被良好定义。
- MAPPO：集中值函数抑制了来自其他策略变化的方差。

在 LLM 智能体系统中，非平稳性表现为"我的智能体上个月工作正常，现在上游的另一个智能体变了，我的智能体行为异常。"用 CTDE 训练 MARL 是原则性的修复；提示词级别的修复更快但更不耐用。

### 本课程不涵盖的内容

训练实际的网络是阶段 09 的主题。本课程构建脚本化策略版本，演示 CTDE、值分解和集中值模式，没有梯度更新。目标是在你拿起完整的 MARL 库（PyMARL、MARLlib、RLlib multi-agent）之前内化这些模式。

## 构建（Build It）

`code/main.py` 实现了三个模式演示，都在一个微小的 2 智能体合作网格世界上：

- 环境：2 个智能体在 4x4 网格上，一个奖励颗粒。奖励 = 如果任何智能体到达颗粒得 1 分；任务结束。
- `IndependentAgents` ——每个智能体将其他智能体视为环境。基线。
- `MADDPGStyle` ——集中评论家计算联合值；actor 策略从中更新。脚本化策略改进。
- `QMIXStyle` ——带单调混合器的值分解。
- `MAPPOStyle` ——集中值函数；策略根据共享基线更新。

所有四个运行相同的 episodes 并报告平均到达目标的步数。CTDE 变体比独立基线收敛到更短的路径。

运行：

```
python3 code/main.py
```

预期输出：独立智能体平均需要约 6 步；CTDE 变体收敛到约 3.5 步（4x4 网格的最优值是 3）。尽管是脚本化策略，模式差异仍然显现。

## 使用（Use It）

`outputs/skill-marl-picker.md` 是一个技能，为给定的多智能体任务选择 MARL 算法：合作 vs 竞争、同质 vs 异质、行动空间类型、规模、奖励信号。

## 交付（Ship It）

MARL 在生产中很少见。当你使用它时：

- **从 MAPPO 开始。** 2022 年的论文将其确立为基线；先复现它可以节省数周追逐更花哨方法的时间。
- **记录每个智能体的观察和行动流。** 没有每个智能体轨迹的调试 MARL 是无望的。
- **将训练代码与执行代码分开。** CTDE 是一种纪律；让执行路径真的只看到 `o_i`。
- **奖励塑形警告。** MARL 对奖励设计极其敏感。塑形中的一个协调 bug 就会导致智能体利用它。运行对抗性测试。
- **对于 LLM 智能体，首先考虑提示词级别策略。** 只有在交互数据 + 奖励信号 + 基础设施都具备时才投资 MARL 训练。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| MARL | "多智能体 RL" | 用于多智能体系统的强化学习。 |
| CTDE | "集中训练分散执行" | 用全局信息训练；用局部策略部署。 |
| MADDPG | "多智能体 DDPG" | 每个智能体评论家看到所有观察 + 行动的 CTDE。 |
| QMIX | "值分解" | 每个智能体 Q 的单调混合。合作。 |
| MAPPO | "多智能体 PPO" | 带集中值函数的 PPO。2026 年默认基线。 |
| Value decomposition（值分解） | "单个 Q 之和" | 联合 Q 表示为每个智能体 Q 的单调函数。 |
| Non-stationarity（非平稳性） | "移动目标" | 每个智能体的环境随着其他智能体学习而变化。核心 MARL 问题。 |
| On-policy / off-policy | "从当前/回放学习" | PPO 是 on-policy（MAPPO）；DDPG 和 Q-learning 是 off-policy。 |
| SMAC | "StarCraft 多智能体挑战" | 合作微观管理基准；QMIX 的故乡。 |

## 延伸阅读（Further Reading）

- [Lowe et al. — Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/abs/1706.02275) — MADDPG；NeurIPS 2017
- [Rashid et al. — QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning](https://arxiv.org/abs/1803.11485) — QMIX；ICML 2018
- [Yu et al. — The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955) — MAPPO；NeurIPS 2022
- [BAIR blog post on MAPPO](https://bair.berkeley.edu/blog/2021/07/14/mappo/) — MAPPO 结果的可读框架
- [SMAC repository](https://github.com/oxwhirl/smac) — StarCraft 多智能体挑战



---

# 16-multi-agent-and-swarms/21-agent-economies

# 智能体经济学、代币激励与声誉（Agent Economies, Token Incentives, Reputation）

> 长时间跨度的自主智能体（METR 的 1 小时到 8 小时工作曲线）需要经济主体性。新兴的 **5 层堆栈**是：**DePIN**（物理计算）→ **身份**（W3C DID + 声誉资本）→ **认知**（RAG + MCP）→ **结算**（账户抽象）→ **治理**（Agentic DAO）。生产级的智能体激励网络包括 **Bittensor**（TAO 子网奖励特定任务模型）、**Fetch.ai / ASI Alliance**（ASI-1 Mini LLM + FET 代币）和 **Gonka**（基于 transformer 的 PoW，将计算重新分配给生产性 AI 任务）。学术工作：AAMAS 2025 的去中心化 LaMAS 使用 **Shapley 值信用归因（Shapley-value credit attribution）** 公平奖励贡献智能体；Google Research "大型语言模型的机制设计" 提出在单调聚合下使用第二价格支付的 **代币拍卖（token auctions）**。本课程构建一个最小的智能体市场，对多智能体流程应用 Shapley 值信用归因，并运行一个第二价格代币拍卖，使博弈论机制具体落地。

**类型：** 学习（Learn）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 16（谈判与议价，Negotiation and Bargaining），阶段 16 · 09（并行群网络，Parallel Swarm Networks）
**时间：** ~75 分钟

## 问题（Problem）

多智能体系统在智能体共同产生价值但需要单独获得奖励时会变得复杂。经典机制——平均分配、最后贡献者全拿——是不公平的或可被博弈的。通过 Shapley 值进行基于联盟的奖励在构造上是公平的，但计算成本高昂。2025-2026 年的文献推动了有用的近似方法：Shapley 采样、单调聚合拍卖，以及从已确认贡献中积累的链上声誉。

除了信用归因之外，该领域已经转向实际的经济智能体：Bittensor TAO 奖励挖矿计算以微调子网特定模型，Fetch.ai/ASI 用 FET 代币奖励 ASI-1 Mini LLM 使用，Gonka 将 transformer 工作量证明重新分配给生产性 AI 任务。自主交易的智能体今天已经存在；问题是如何对齐激励。

本课程将智能体经济学视为一个特定的问题家族——信用归因、机制设计和声誉——并用最少的数学构建每个部分，使这些理念深入人心。

## 概念（Concept）

### 智能体经济学的 5 层堆栈（5-layer agent-economy stack）

1. **DePIN（物理计算）。** 出租 GPU、存储、带宽的去中心化基础设施。Bittensor 子网、Render Network、Akash。非智能体特指；智能体使用它。
2. **身份（Identity）。** W3C 去中心化标识符（DID）为每个智能体提供一个独立于任何平台的持久 ID。声誉归属于 DID。智能体网络协议（ANP）使用 DID 作为发现层。
3. **认知（Cognition）。** 智能体的推理循环：LLM + RAG + MCP。这是其他阶段所构建的内容。
4. **结算（Settlement）。** 账户抽象（ERC-4337）让智能体从自己的余额支付 gas 而无需持有 ETH。智能体可以支付服务费用、相互支付或支付计算费用。
5. **治理（Governance）。** Agentic DAO：人类和智能体对协议变更进行投票的治理结构，投票权与声誉挂钩。

并非每个生产系统都使用全部五层。Bittensor 使用 1、2、部分 3、部分 4、不使用 5。OpenAI 智能体除 3 外什么都不用。该堆栈是一个参考图谱，而不是一个要求。

### Bittensor、Fetch.ai、Gonka——实际运行的系统

**Bittensor（TAO）。** 子网是专门化的任务（语言建模、图像生成、预测）。矿工提交模型输出。验证者对其进行排名；权益加权评分分配 TAO 奖励。每个子网有自己的评估。经济学教训：为任务特定的输出质量付费，而不是为使用的计算量付费。

**Fetch.ai / ASI Alliance。** ASI-1 Mini LLM 在 Fetch.ai 网络上运行；用户支付 FET 代币进行推理。智能体即对等体（agents-as-peers）的叙事在这里更强：Fetch 上的一个智能体可以调用另一个智能体执行任务并以 FET 支付。

**Gonka。** Transformer 工作量证明："工作"是 transformer 的前向传播。矿工通过运行具有已知正确输出（来自训练数据）的推理任务来赚取收益。资源生产性 PoW，而不是基于哈希的 PoW。

截至 2026 年 4 月，这三个都是生产级系统。收益分配不同。Bittensor 奖励相对于子网验证者的质量；Fetch 奖励以付费用户衡量的效用；Gonka 奖励可验证的推理工作。

### Shapley 值信用归因（Shapley-value credit attribution）

三个智能体协作完成一个任务。输出得分为 0.8。谁贡献了什么？

Shapley 值：满足四个公理（效率、对称性、线性、零值）的唯一信用分配。对于智能体 `i`：

```
shapley(i) = (1/N!) * sum over all orderings O of (v(S_i_O ∪ {i}) - v(S_i_O))
```

其中 `S_i_O` 是在排序 `O` 中排在智能体 `i` 之前的智能体集合。在实践中：枚举所有排列，记录每个智能体在每个排列中的边际贡献，取平均。

对于 N=3 个智能体，有 6 种排列。对于 N=10，有 360 万种——因此实践中你会采样排序而不是枚举。

### 聚合的第二价格拍卖（Second-price auction for aggregation）

Google Research（"大型语言模型的机制设计"）提出了用于聚合 LLM 输出的第二价格代币拍卖。设置：N 个智能体各自提出一个补全；每个智能体对入选有私有价值。拍卖者选择最高价值的提案并支付*第二高*的价值。在单调聚合下（价值取决于选择哪个提案，而不是有多少投标），这是诚实的——智能体投标其真实价值。

为什么这对 LLM 系统重要：你可以将补全任务外包给具有不同定价的多个智能体；拍卖选择最佳 + 公平支付，且智能体没有动机虚报。

### 声誉资本（Reputation capital）

一个绑定 DID 的声誉分数从已确认的贡献中积累。一个简单的更新规则：

```
rep(i, t+1) = alpha * rep(i, t) + (1 - alpha) * contribution_quality(i, t)
```

衰减因子 `alpha` 接近 1。声誉：

- 读取成本低（用于路由决策："将困难任务分配给高声智能体"）。
- 伪造成本高（随时间积累，绑定到 DID）。
- 可被削减：未通过验证的贡献会扣分。

### AAMAS 2025 去中心化 LaMAS

LaMAS 提案（AAMAS 2025）结合了：DID 身份、Shapley 值信用归因和简单的拍卖机制。关键主张：去中心化信用归因步骤使系统可审计且对单点操纵免疫。

### 经济学在哪些方面失效

- **价格预言机操纵。** 如果信用函数可以被博弈，智能体就会去博弈它。每个机制都需要对抗性测试。
- **女巫攻击（Sybil attacks）。** 一个操作者启动 N 个虚假智能体来夸大自己的贡献。DID 减缓但不能阻止这一点；伪造成本（通过声誉）是缓解措施。
- **验证成本。** 信用归因的公平性取决于验证者。如果验证便宜（小型 LLM），它可能被博弈；如果昂贵（人类专家小组），系统无法扩展。
- **监管悬置。** 智能体经济学与金融监管交叉。截至 2026 年，Bittensor、Fetch 和 Gonka 在某些司法管辖区都处于法律灰色地带。

### 智能体经济学在何时有意义

- **具有异构操作者的开放网络。** 没有一个团队控制所有智能体。
- **可验证的输出。** 没有验证，信用归因只是猜测。
- **长时间跨度的工作流。** 一次性任务不会从声誉积累中受益。
- **代币化支付在法律上可行** 在你的司法管辖区。

在封闭的企业系统中，经济学让位于更简单的分配（管理者分配工作，指标是内部的）。经济学文献主要适用于开放网络。

## 构建（Build It）

`code/main.py` 实现：

- `shapley(value_fn, agents)` ——通过枚举对小 N 进行精确 Shapley 计算。
- `second_price_auction(bids)` ——诚实机制；赢家支付第二高价。
- `Reputation` ——绑定 DID 的声誉，带指数衰减和削减功能。
- 演示 1：三个智能体协作，精确 Shapley 归因信用。
- 演示 2：五个智能体竞标一个任务槽；第二价格拍卖选择赢家 + 支付。
- 演示 3：100 轮任务分配给具有异构声誉的智能体；声誉加权路由优于随机。

运行：

```
python3 code/main.py
```

预期输出：每个智能体的 Shapley 值；显示诚实投标均衡的拍卖结果；声誉加权路由在预热后比随机路由显示 10-20% 的质量提升。

## 使用（Use It）

`outputs/skill-economy-designer.md` 设计一个最小的智能体经济体：身份层的选择、信用归因机制、支付机制、声誉规则。

## 交付（Ship It）

2026 年运行智能体经济体的要点：

- **从声誉开始，而不是代币。** 声誉实现成本低且单独就有价值；代币增加了法律和经济复杂性。
- **先验证再奖励。** 在没有独立验证步骤的情况下绝不分配信用。自我报告的质量会引发女巫博弈。
- **Shapley 采样，而非精确 Shapley。** 采样 100-1000 个排序；精确枚举不可扩展。
- **设置衰减因子下限和声誉下限。** 无界衰减会抹掉合法的贡献者；衰减过慢会奖励过时的高声誉智能体。
- **对抗性审计机制。** 在开放网络之前运行红队场景。每个机制都有博弈论；你希望找到漏洞，而不是等着攻击者发现。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| DePIN | "去中心化物理基础设施" | 代币激励的计算/存储/带宽。Bittensor、Akash、Render。 |
| DID | "去中心化标识符" | W3C 可移植 ID 规范。智能体声誉绑定到 DID，而不是平台。 |
| ERC-4337 | "账户抽象" | 可以赞助 gas 的合约账户，实现智能体支付。 |
| Shapley value（Shapley 值） | "公平信用归因" | 满足效率、对称性、线性、零值的唯一分配。 |
| Second-price auction（第二价格拍卖） | "Vickrey 拍卖" | 诚实机制：赢家支付第二高报价。与单调聚合兼容。 |
| Reputation capital（声誉资本） | "累积的质量分数" | 绑定 DID 的分数，来自已确认的贡献；随时间衰减。 |
| Agentic DAO | "智能体 + 人类共同治理" | 智能体投票者作为一等公民的 DAO，投票权与声誉挂钩。 |
| TAO / FET / GPU credits | "代币面额" | Bittensor TAO、Fetch.ai FET、各种 DePIN 代币。 |

## 延伸阅读（Further Reading）

- [The Agent Economy](https://arxiv.org/abs/2602.14219) — 2026 年智能体经济 5 层堆栈综述
- [Google Research — Mechanism design for large language models](https://research.google/blog/mechanism-design-for-large-language-models/) — 带单调聚合的代币拍卖
- [AAMAS 2025 — decentralized LaMAS](https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p2896.pdf) — Shapley 值信用归因
- [Bittensor TAO documentation](https://docs.bittensor.com/) — 子网结构和奖励分配
- [Fetch.ai / ASI Alliance](https://fetch.ai/) — ASI-1 Mini LLM 和 FET 代币
- [W3C Decentralized Identifiers (DIDs) spec](https://www.w3.org/TR/did-core/) — 身份基础



---

# 16-multi-agent-and-swarms/22-production-scaling-queues-checkpoints

# 生产级扩展——队列、检查点、持久化（Production Scaling — Queues, Checkpoints, Durability）

> 将多智能体系统扩展到数千个并发运行需要**持久化执行（durable execution）**。LangGraph 的运行时在每个超步（super-step）之后写入一个由 `thread_id` 键控的检查点（默认为 Postgres）；工作进程崩溃时会释放一个租约，另一个工作进程恢复执行。智能体可以在等待人工输入时无限期休眠。**MegaAgent**（arXiv:2408.09955）为每个智能体运行了一个生产者-消费者队列，具有三种状态（空闲 Idle / 处理中 Processing / 响应 Response）和两层协调（组内聊天 + 组间管理聊天）。**Fiber/async** 在 LLM 流式传输场景中优于每个作业一个线程：线程 99% 的时间在等待 token 时处于空闲状态，而 fiber 在 I/O 上协作式让出。反方观点：Ashpreet Bedi 的"扩展智能体软件"主张使用 **FastAPI + Postgres + 其他都不需要**，直到负载证明有必要——简单的架构往往比你预期的走得更远。本课程构建一个持久的检查点日志、一个带状态转换的每个智能体工作队列、一个 async vs thread 演示，并落实"从简单开始"的实用规则。

**类型：** 学习 + 构建（Learn + Build）
**语言：** Python（标准库、`asyncio`、`sqlite3`）
**前置条件：** 阶段 16 · 09（并行群网络，Parallel Swarm Networks），阶段 16 · 13（共享记忆，Shared Memory）
**时间：** ~75 分钟

## 问题（Problem）

一个多智能体系统原型在一台笔记本电脑上用三个智能体在内存事件循环中运行良好。你将其投入生产：

- 智能体有时会运行数小时（长时间研究、等待人工介入）。
- 工作进程崩溃。重启会丢失状态。
- 峰值负载是平均值的 10 倍；你需要水平扩展。
- 用户按智能体运行次数付费；你需要精确一次语义（exactly-once semantics）来计费。

内存事件循环无法处理以上任何一点。你需要在底层有一个持久化执行层。2026 年的规范选项是：

1. 带检查点的工作流引擎（Temporal、LangGraph runtime）。
2. 带状态存储的消息队列（Postgres + SQS/RabbitMQ）。
3. Actor 模型框架（MegaAgent 的每个智能体生产者-消费者队列）。
4. 自制的 FastAPI + Postgres（Bedi 的主张）。

本课程构建每个选项的微型版本。

## 概念（Concept）

### 持久化执行（Durable execution），模式

持久化执行引擎在每个"步骤"（LangGraph 术语中的超步）后持久化完整的程序状态。崩溃时：

```
工作进程在步骤中间崩溃
  -> 租约超时
  -> 另一个工作进程接管 thread_id
  -> 从最后一个检查点恢复
  -> 无重复副作用
```

这需要满足以下条件：

- **可序列化的状态。** 所有智能体状态必须可持久化。持有实时数据库连接的函数闭包无法存活。
- **确定性恢复。** 给定相同的状态和相同的输入，智能体产生相同的动作（或对 LLM 调用委托给外部确定性预言机）。
- **幂等的副作用。** 外部调用（工具调用、支付）必须是幂等的或使用去重键。

LangGraph 在每个超步后写入一个检查点；Temporal 在每个活动后写入；Restate 使用事件源日志。三者都实现了相同的模式。

### LangGraph 的运行时

每个智能体有一个 `thread_id`；状态是一个类型化字典；每个超步向检查点表写入一行。恢复时，运行时从最后一个检查点重放，而不是从头开始。智能体可以 `interrupt()` 等待人工输入；运行时持久化状态并释放工作进程。当输入到达时，任何工作进程都可以恢复。

这是 2026 年 4 月的参考生产设计。

### MegaAgent 的每个智能体队列

arXiv:2408.09955 描述了一个规模实验：一个集群中数千个并发智能体。架构：

```
智能体 i:
  状态 ∈ {Idle, Processing, Response}
  入队   <- 发送给智能体 i 的消息
  出队  -> 回复 + 副作用

协调器:
  组内聊天  (同一组中的智能体)
  组间管理聊天  (高级路由)
```

两层协调让组内对话密集进行，同时组间保持稀疏——这是用于在数千个智能体规模下保持成本线性的模式。

### Async vs 每个作业一个线程

LLM 调用是 I/O 密集型的。等待下一个 token 的线程 99% 的时间处于空闲状态。每个线程消耗约 1MB RAM；在 10,000 个并发调用时，仅栈就需要 10GB。

Fiber（Python `asyncio`、Go goroutine、Rust `tokio`）在 I/O 上协作式让出。同样的 10,000 个调用 comfortably 适应在一个进程中。在 LLM 智能体规模下，async 不是一种优化——它就是架构本身。

例外：CPU 密集型后处理（嵌入、tokenizer 技巧）仍然需要线程或进程。将你的 I/O 层与 CPU 层分开。

### Bedi 的反方观点

"扩展智能体软件"（Ashpreet Bedi，2026）认为大多数团队在测量负载之前就过度设计了。实用的默认选择：

- FastAPI + Postgres。
- 每个智能体运行是一行记录；状态原地更新，使用乐观并发控制。
- 通过 `pg_notify` 或简单的 Celery worker 处理后台作业。
- 应用程序代码中的重试策略。

对于可管理任务上约 100 个并发智能体运行以下的负载，这通常就是全部所需。当你测量到它失败时再升级。

规则：当你遇到简单架构无法解决的具体问题时，才采用持久化执行框架。过早采用会在不产生回报的仪式上浪费时间。

### 精确一次语义（Exactly-once semantics）

对于付费的智能体运行，你需要"有效精确一次"（至少一次交付 + 幂等消费者）。工程手段：

- **每个运行的去重键。** 在每次副作用调用中包含它。
- **发件箱模式（Outbox pattern）。** 副作用首先写入一个表，然后一个独立的进程执行它们。两个步骤都是幂等的。
- **补偿性事务。** 当副作用成功但其跟踪写入失败时，安排补偿。

这些是数据库工程模式，不是 LLM 特定的。LLM 的额外负担仅仅是 LLM 调用很慢；其他一切都是标准分布式系统。

### 彩虹部署（Rainbow deployment）

Anthropic 的多智能体研究系统使用"彩虹部署"：多个版本的智能体运行时并发运行，这样长时间运行的智能体不必在每次代码部署时被杀死。在新版本的流量切片上进行金丝雀测试；当旧版本的智能体完成时退役它们。

这对于长时间运行的有状态系统来说是标准做法；2026 年的适配是智能体可能存活数小时，因此部署周期必须适应这一点。

### 规范的生产检查清单

- 持久化状态（检查点、快照、或发件箱 + 可重放日志）。
- 幂等的副作用。
- 用于 LLM 调用的异步 I/O 层。
- 带去重的至少一次交付。
- 有状态工作负载的彩虹/金丝雀部署。
- 可观测性：每个智能体的追踪、超步审计、重试计数器。

## 构建（Build It）

`code/main.py` 实现：

- `CheckpointStore` ——基于 SQLite 的检查点日志，使用线程 ID 键控。每个超步追加一行。
- `run_with_checkpoint(agent, thread_id)` ——模拟运行中崩溃；第二个工作进程从最后一个检查点恢复。
- `AgentQueue` ——每个智能体的 Idle / Processing / Response 状态机，带有小型工作队列。
- `demo_async_vs_threads()` ——通过 asyncio 和线程运行 500 个并发的模拟"LLM 调用"；报告墙上时钟时间和峰值内存（近似值）。

运行：

```
python3 code/main.py
```

预期输出：模拟崩溃后检查点恢复成功；async 版本在 < 1 秒内处理 500 个并发调用；线程版本耗时数秒，每个并发单元使用数量级更多的内存。

## 使用（Use It）

`outputs/skill-scaling-advisor.md` 提供持久化执行选择的建议：FastAPI + Postgres、LangGraph runtime、Temporal 或自定义。根据负载、状态保留需求和部署频率进行校准。

## 交付（Ship It）

规范的生产加固：

- **从简单开始（Bedi 规则）。** FastAPI + Postgres，直到你测量到它失败。
- **在优化之前先进行 instrumentation。** 每次运行的延迟直方图、每步时间、重试次数、失败分类。
- **副作用的发件箱模式。** 特别是支付和外部 API 调用。
- **彩虹部署。** 在部署期间绝不杀死正在进行的智能体运行。
- **在遇到具体问题时采用持久化执行引擎（Temporal / LangGraph / Restate）：** 长时间的人工介入等待、跨区域协调、复杂的重试/补偿策略。
- **I/O 层使用异步。** 线程仅用于 CPU 密集型后处理。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Durable execution（持久化执行） | "持久化程序状态" | 引擎在每个超步后写入状态；崩溃恢复是确定性的。 |
| Super-step（超步） | "事务边界" | 检查点之间的工作单元。LangGraph 术语。 |
| thread_id | "智能体运行标识符" | 绑定检查点和恢复逻辑的键。 |
| Idempotency（幂等性） | "安全重试" | 重复副作用产生与一次尝试相同的结果。 |
| Outbox pattern（发件箱模式） | "解耦副作用" | 将意图写入表；一个独立的执行器执行并标记完成。 |
| At-least-once delivery（至少一次交付） | "可能的重复" | 消息队列语义；去重键使消费者达到有效一次。 |
| Rainbow deploy（彩虹部署） | "重叠版本" | 长时间运行工作负载期间多个运行时版本并发。 |
| Async fiber（异步纤程） | "协作式让出" | 用户态并发；对于 I/O 密集型负载，相比线程更廉价。 |
| Checkpoint（检查点） | "状态快照" | 在超步边界处序列化的状态；用于恢复的键。 |

## 延伸阅读（Further Reading）

- [LangChain — The runtime behind production deep agents](https://www.langchain.com/conceptual-guides/runtime-behind-production-deep-agents) — LangGraph 运行时设计
- [MegaAgent](https://arxiv.org/abs/2408.09955) — 每个智能体的生产者-消费者队列；数千个并发智能体的两层协调
- [Matrix](https://arxiv.org/abs/2511.21686) — 以消息队列作为协调基板的去中心化框架
- [Temporal docs](https://docs.temporal.io/) — 持久化执行的参考工作流引擎
- [Anthropic — Multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) — 生产经验，包括彩虹部署



---

# 16-multi-agent-and-swarms/23-failure-modes-mast-groupthink

# 故障模式——MAST、群体思维、单一文化、级联错误（Failure Modes — MAST, Groupthink, Monoculture, Cascading Errors）

> 2026 年的参考分类法是 **MAST**（Cemri 等人，NeurIPS 2025，arXiv:2503.13657），源自 7 个最先进开源 MAS 的 1642 个执行轨迹，显示出 **41–86.7% 的故障率**。三个根类别：**规范问题（Specification Problems）**（41.77%）——角色模糊、任务定义不清；**协调失败（Coordination Failures）**（36.94%）——通信中断、状态不同步；**验证缺口（Verification Gaps）**（21.30%）——缺少验证、无质量检查。**群体思维（Groupthink）** 家族（arXiv:2508.05687）增加了：单一文化崩溃（相同基础模型 → 相关错误）、从众偏差（智能体相互强化错误）、心智理论缺陷、混合动机动态、级联可靠性故障。级联示例：重试风暴，其中一次支付失败触发订单重试，进而触发库存重试，最终压垮库存服务（几秒内负载增加 10 倍——需要断路器）。记忆中毒：一个智能体的幻觉进入共享记忆，下游智能体将其视为事实；准确率逐渐下降，使根因诊断变得痛苦。**STRATUS**（NeurIPS 2025）报告通过专门的检测/诊断/验证智能体实现了 1.5 倍的缓解成功改进。本课程将故障模式作为一等工程目标来对待。

**类型：** 学习（Learn）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 13（共享记忆，Shared Memory），阶段 16 · 14（共识与 BFT，Consensus and BFT），阶段 16 · 15（投票与辩论拓扑，Voting and Debate Topology）
**时间：** ~75 分钟

## 问题（Problem）

多智能体系统在真实任务上 41-86.7% 的情况下会失败（Cemri 等人 2025 年在 7 个开源 MAS 上测量了这一点）。这不能通过"再加更多智能体"来调试。这些失败有结构性原因。MAST 分类法为你提供了类别。本课程将每个类别映射到一个具体的检测、诊断和缓解模式，使这些数字不再显得随意。

2026 年的生产实践是将故障模式作为设计输入。你的架构只有在你能指出每个 MAST 类别并说出你部署的缓解措施时，才能被认为是"足够好"的。

## 概念（Concept）

### MAST 类别

**规范问题（Specification Problems）（41.77% 的失败）。** 智能体的任务定义不够严格。示例：

- 角色模糊：两个智能体都认为自己是审查者。
- 任务未充分说明："总结这个"，而用户想要一个特定的角度。
- 成功标准隐含：智能体无法判断自己是否成功。

缓解措施：
- 编写显式的角色合约。每个智能体的提示词说明它做什么*和不做什么*。
- 每个任务的验收测试。在智能体开始之前，定义"完成看起来像 X"。
- 预检规范检查：一个独立的智能体在任务分派前审查任务定义。

**协调失败（Coordination Failures）（36.94%）。** 通信或状态故障。

示例：
- 两个智能体在没有同步的情况下更新共享状态。
- 智能体之间的消息丢失（队列故障、超时）。
- 状态漂移：智能体 A 认为任务已完成；智能体 B 仍在执行。

缓解措施：
- 带乐观并发控制的版本化共享状态。
- 关键消息的显式确认（重试直到确认）。
- 定期状态同步检查点；及早检测漂移。

**验证缺口（Verification Gaps）（21.30%）。** 对输出没有独立检查。

示例：
- 一个智能体声称成功；没有人验证。
- 智能体链上每个都信任前一个的输出。
- 对涌现的组合行为缺少测试覆盖。

缓解措施：
- 独立验证者智能体（课程 13）。只读、独立来源访问。
- 显式交接合约："在 B 开始之前，A 的输出必须通过检查器 C"。
- 结果日志用于事后分析。

### 群体思维家族（Groupthink family）（arXiv:2508.05687）

当智能体同质化或相互模仿时的五种相关失败：

**单一文化崩溃（Monoculture collapse）。** 相同的基础模型或训练数据 → 相关错误。当三个智能体共享一个 LLM 时，它们共享其幻觉。

**从众偏差（Conformity bias）。** 智能体向声音最大或最自信的对等体调整，即使它是错误的。

**心智理论缺陷（Deficient ToM）。** 智能体无法建模其他智能体的信念；协调崩溃（课程 18）。

**混合动机动态（Mixed-motive dynamics）。** 具有部分对齐激励的智能体向妥协中间点漂移，这无法满足任何人。

**级联可靠性故障（Cascading reliability failures）。** 一个组件的错误模式触发依赖组件中的错误模式。

### 级联示例——重试风暴（retry storm）

一个经典的 2026 年事故模式：

```
支付服务 10% 的请求失败
   ↓
订单智能体重试支付（指数退避但实现简单）
   ↓
每次重试都会触发新的订单-库存检查
   ↓
库存服务看到 2 倍正常负载
   ↓
库存服务开始超时
   ↓
每个订单都重试库存检查
   ↓
库存服务看到 10 倍正常负载
   ↓
集群宕机
```

修复方法是经典的：**断路器（circuit breakers）**。当下游错误率超过阈值时，使用缓存或默认结果进行短路。加上每个请求的重试预算上限。

断路器是少数几个你可以直接从分布式系统中借用而无需修改的多智能体故障缓解措施之一。

### 记忆中毒（Memory poisoning）（回顾）

从课程 13：一个智能体的幻觉成为共享记忆中的事实；下游智能体基于中毒事实进行推理。用 MAST 的术语来说，这是在共享记忆层的验证缺口。

准确率逐渐下降是症状。你不会得到崩溃；你会得到难以根因定位的缓慢漂移。

缓解措施：仅追加日志、来源追踪、不可写入的验证器。已在课程 13 中涵盖。

### STRATUS——用于故障检测的专门智能体

STRATUS（NeurIPS 2025）报告当你部署以下角色时，缓解成功率提升 1.5 倍：

- **检测智能体（Detection agent）。** 监视症状模式（高分歧、重试尖峰、准确率漂移）。
- **诊断智能体（Diagnosis agent）。** 给定症状，从 MAST 分类法中推断可能的根因。
- **验证智能体（Validation agent）。** 在应用缓解措施后，检查症状是否消失。

这是 SRE 风格的事件响应，应用于智能体系统。这三个角色都可以是具有专门提示词的 LLM 智能体。

### 故障模式审计（Failure-mode audit）

2026 年的最佳实践是每年（或每个主要版本发布时）进行一次故障模式审计：

1. **轨迹采样。** 收集约 1000 个真实执行轨迹。
2. **分类。** 对每个轨迹的失败，映射到 MAST + Groupthink 类别。
3. **按类别计算故障率。** 哪些类别在你的系统中占主导？
4. **对缓解措施排序。** 哪个修复能消除最多的失败？
5. **选择 2-3 个缓解措施。** 实施；下一季度重新审计。

纪律比具体选择更重要。没有审计，失败会混入噪音中，永远得不到系统性解决。

### 当系统静默失败时

最危险的失败类别是静默的正确性失败。大声失败的系统（崩溃、异常、告警）可以被监控。产生看似合理但错误输出的系统无法通过异常日志检测到。这就是为什么验证缺口按每个失败计算是最昂贵的类别，尽管按计数只占 21.30%。

投资于：
- 基于采样的人工审查。
- 黄金数据集回归测试。
- 重要输出上的跨智能体交叉检查。

### 快速失败 vs 慢速失败

一些失败是即时的；一些是慢速的。即时失败（超时、模式不匹配、认证错误）检测成本低。慢速失败（记忆中毒、单一文化漂移、角色模糊）检测和预防成本高。

2026 年的工程举措：为慢速失败设立代理指标，以便在它成为可见错误之前捕捉漂移。一致率、重试率、输出长度分布以及连续智能体版本之间的编辑距离都是有用的代理指标。

## 构建（Build It）

`code/main.py` 实现：

- `FailureTaxonomy` ——将模拟事件分类到 MAST + Groupthink 类别。
- `CircuitBreaker` ——经典模式；当错误率超过阈值时断开。
- `RetryStormSimulator` ——显示级联故障；切换断路器开/关。
- `DetectionAgent` ——脚本化的 STRATUS 风格症状匹配器。

运行：

```
python3 code/main.py
```

预期输出：
- 无断路器的重试风暴：库存错误激增（模拟）。
- 带断路器：在阈值处封顶；提供降级模式响应。
- 检测智能体标记模式并命名 MAST 类别。

## 使用（Use It）

`outputs/skill-mast-auditor.md` 对多智能体系统运行 MAST 风格的故障模式审计。轨迹 → 分类 → 缓解措施排序。

## 交付（Ship It）

生产环境中的故障模式纪律：

- **每季度一次 MAST 审计。** 不是每年。类别会随着你的系统增长而变化。
- **处处使用断路器。** 对任何依赖服务的每次出站调用。默认在 5-10% 错误率时断开。
- **黄金数据集。** 小型、高质量、人工审计。每周对其进行回归测试。
- **STRATUS 三人组。** 检测 + 诊断 + 验证智能体监控生产。先从检测智能体开始；当症状变得嘈杂时再添加诊断。
- **故障预算。** 按类别的明确 SLO。超出预算会触发停止发布讨论。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| MAST | "2026 年分类法" | Cemri 2025；3 个根类别 + 14 个子类型的失败。 |
| Specification Problem（规范问题） | "角色模糊" | 任务或角色定义不足；智能体不知道该做什么。 |
| Coordination Failure（协调失败） | "状态漂移" | 智能体之间的通信或同步中断。 |
| Verification Gap（验证缺口） | "没人检查" | 没有独立验证就接受输出。 |
| Groupthink family（群体思维家族） | "同质性失败" | 单一文化、从众、心智理论缺陷、混合动机、级联。 |
| Monoculture collapse（单一文化崩溃） | "相同模型，相同幻觉" | 来自共享基础模型或训练数据的相关错误。 |
| Retry storm（重试风暴） | "级联错误放大" | 一次失败触发重试，进而放大下游负载。 |
| Circuit breaker（断路器） | "在错误率下快速失败" | 当错误率超过阈值时断开；使用默认结果短路。 |
| STRATUS | "事件响应三人组" | 检测 + 诊断 + 验证智能体。1.5 倍缓解成功率。 |
| Memory poisoning（记忆中毒） | "幻觉传播" | 共享记忆事实被污染；下游智能体基于毒物推理。 |

## 延伸阅读（Further Reading）

- [Cemri et al. — Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) — MAST 分类法，NeurIPS 2025
- [Groupthink failures in multi-agent LLMs](https://arxiv.org/abs/2508.05687) — 单一文化、从众和五家族分类法
- [STRATUS — specialized agents for MAS incident response](https://neurips.cc/) — NeurIPS 2025 会议论文（检测 + 诊断 + 验证）
- [Release It! — stability patterns (Nygard)](https://pragprog.com/titles/mnee2/release-it-second-edition/) — 经典的断路器参考
- [Anthropic — Multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) — 生产故障模式笔记



---

# 16-multi-agent-and-swarms/24-evaluation-coordination-benchmarks

# 评估与协调基准（Evaluation and Coordination Benchmarks）

> 五个 2025-2026 年的基准覆盖了多智能体评估领域。**MultiAgentBench / MARBLE**（ACL 2025，arXiv:2503.01935）评估星形/链形/树形/图拓扑，使用里程碑 KPI；**图拓扑对研究场景最佳**，认知规划增加约 3% 的里程碑达成率。**COMMA** 评估多模态非对称信息协调；包括 GPT-4o 在内的最先进模型难以击败随机基线。**MedAgentBoard**（arXiv:2505.12371）涵盖四个医疗任务类别，经常发现多智能体并不优于单 LLM。**AgentArch**（arXiv:2509.10769）对结合工具使用 + 记忆 + 编排的企业智能体架构进行基准测试。**SWE-bench Pro**（arXiv:2509.16941）有 1865 个问题，涵盖 41 个仓库，跨越商业应用、B2B 服务和开发者工具；前沿模型在 Pro 上得分约 23%，而在 Verified 上得分 70%+——这是一个关于数据污染（contamination）的现实检验。Claude Opus 4.7（2026 年 4 月）在 Pro 上报告为 **64.3%**，使用显式智能体团队协调（尚无已发表的 Anthropic 原始来源——请视为初步结果）；Verdent（智能体脚手架）在 Verified 上达到 **76.1% pass@1**（[Verdent 技术报告](https://www.verdent.ai/blog/swe-bench-verified-technical-report)）。**AAAI 2026 Bridge Program WMAC**（https://multiagents.org/2026/）是 2026 年的社区聚焦点。本课程基于 MARBLE 的指标构建，运行拓扑 vs 指标的扫描，并强调"仅仅通过 SWE-bench Verified 并不是泛化能力的证据"这一规则。

**类型：** 学习（Learn）
**语言：** Python（标准库，stdlib）
**前置条件：** 阶段 16 · 15（投票与辩论拓扑，Voting and Debate Topology），阶段 16 · 23（故障模式，Failure Modes）
**时间：** ~75 分钟

## 问题（Problem）

当一篇论文声称"我们的多智能体系统更好"时，问题是：比什么好、在什么上、如何衡量的？2023-2024 年时代的的多智能体评估是一片混乱——每个人都选择自己的指标、自己的基线和自己的任务集。2025-2026 年的基准引入了结构。

没有共享的基准，你无法有意义地比较两个多智能体系统。更糟的是，没有留出基准（hold-out benchmarks），前沿模型可能会发生数据污染。SWE-bench Verified 在 2025 年中期开始在训练语料中被部分污染；前沿模型得分膨胀；Pro 被设计为无污染的现实检验。

本课程列举了 2026 年的五个规范基准，说明了每个基准衡量什么，并教你如何以怀疑的态度阅读基准声明。

## 概念（Concept）

### MultiAgentBench（MARBLE）—— ACL 2025

arXiv:2503.01935。评估四种协调拓扑（星形、链形、树形、图拓扑）在研究、编码和规划任务上的表现。基于里程碑的 KPI 跟踪部分进展，而不仅仅是最终成功。

测量结果：

- **图拓扑（Graph）** 对研究场景最佳；支持任意对任意的评审。
- **链形（Chain）** 对逐步改进的编码最佳。
- **星形（Star）** 对快速事实整合最佳。
- **协调税（Coordination tax）** 在图拓扑上约 4 个智能体后出现。
- **认知规划（Cognitive planning）** 在所有拓扑上增加约 3% 的里程碑达成率。

何时使用：当你想要在苹果对苹果的基础上比较协调拓扑时。MARBLE 仓库（https://github.com/ulab-uiuc/MARBLE）提供了评估器。

### COMMA——多模态非对称信息

涵盖智能体具有不同观察模态且必须在不完全信息共享的情况下进行协调的任务。报告的结果令人不安：包括 GPT-4o 在内的前沿模型在 COMMA 中的智能体-智能体协作上难以击败**随机基线**。信号在于多智能体模态训练不足且评估不足——LLM 处理单模态合作尚可；多模态协调则崩溃。

何时使用：当你的系统具有多模态或非对称信息协调时。COMMA 的空结果是一个警告：在声称之前先进行测量。

### MedAgentBoard——领域压力测试

arXiv:2505.12371。四个医疗任务类别：诊断、治疗规划、报告生成、患者沟通。比较多智能体 vs 单 LLM vs 传统基于规则的系统。

发现：多智能体在大多数类别上并不优于单 LLM。多智能体的优势是狭窄的——当子任务可以清晰分离（诊断 + 治疗）时，任务分解有帮助；当协调开销超过专业化收益（报告生成）时，它反而有害。

何时使用：当你的领域有明确的单 LLM 基线时。如果 MedAgentBoard 的经验可以泛化，许多被提出的多智能体系统是过度设计的。

### AgentArch——企业架构

arXiv:2509.10769。企业环境，工具使用、记忆和编排层层叠加。基准隔离了每一层的贡献：添加工具有多大帮助？添加记忆呢？添加多智能体编排呢？

何时使用：当你正在设计一个企业智能体堆栈，并且需要证明每一层的合理性时。AgentArch 帮助你避免购买你无法衡量其价值的特性。

### SWE-bench Pro——现实检验

arXiv:2509.16941。1865 个问题，涵盖 41 个仓库，跨越商业应用、B2B 服务和开发者工具。设计为**无污染**的，训练数据截止日期较晚。前沿模型在 Pro 上得分约 23%，而在 Verified 上得分 70%+。这个差距就是污染信号。

2026 年 4 月的得分：
- Claude Opus 4.7 在 Pro 上：**64.3%**（报告使用显式智能体团队协调；尚无已发表的 Anthropic 原始来源——请视为初步结果）。
- Verdent（智能体脚手架）在 Verified 上：**76.1% pass@1**（[技术报告](https://www.verdent.ai/blog/swe-bench-verified-technical-report)）。
- 无智能体脚手架的前沿模型原始得分在 Pro 上：约 23-35%（[SWE-bench Pro 论文](https://arxiv.org/abs/2509.16941)）。

要点："我们击败了 SWE-bench Verified"不再是能力的证据。Pro 是当前的 gate 测试。智能体团队脚手架在 Pro 上产生了可衡量的提升（约 30-40 个百分点的增量），这是 2026 年多智能体协调的最强实证论据之一。

### AAAI 2026 WMAC

AAAI 2026 Bridge Program——多智能体协调 Workshop（https://multiagents.org/2026/）。2026 年多智能体 AI 研究的社区聚焦点。被接受的论文和研讨会论文集是评估新方法的规范场所；对于生产决策，优先考虑 WMAC 接受的声明而非 arXiv 预印本。

### 以怀疑态度阅读基准声明——2026 年检查清单

当有人声称多智能体结果时：

1. **哪个基准，哪个划分？** SWE-bench Verified vs Pro 差异很大。在错误划分上报告的数字毫无价值。
2. **污染检查。** 基准是在模型训练截止日期之后发布的吗？如果不是，谨慎对待。
3. **基线比较。** 与单 LLM 基线比较、与随机基线比较、与先前多智能体工作比较。而不是"与同一系统的未调优版本比较"。
4. **统计显著性。** 试验次数 N、p 值、置信区间。前沿模型方差高；单次运行会产生误导。
5. **任务多样性。** 一个任务还是多个？泛化能力对生产很重要。
6. **成本披露。** 每个任务的 token 数、墙上时钟时间。一个以 20 倍成本达到 90% 解决方案的是商业决策，而不是能力声明。

### 所有基准都不擅长的方面

- **长时间跨度协调。** 数天的墙上时钟交互。所有当前基准都是短时间运行。
- **对抗韧性。** 当一个智能体是恶意的或受到威胁时会发生什么？
- **部署下的漂移。** 基准是静态的；生产分布会变化。
- **成本归一化的性能。** 大多数基准报告原始准确率，而不是每美元准确率。

为你实际关心的维度构建自己的内部基准通常是正确的做法。

## 构建（Build It）

`code/main.py` 是一个非交互式的演练：

- 在玩具任务上模拟 3 个多智能体系统。
- 为每个系统计算 MARBLE 风格的里程碑指标。
- 通过从"训练"集中保留任务来运行污染检查。
- 与随机基线进行显式比较。
- 打印基准声明记分卡。

运行：

```bash
# 运行主程序，输出系统记分卡与基准结果
python3 code/main.py
```

预期输出：系统记分卡，包含原始准确率、里程碑达成率、每任务成本、与随机基线的增量，以及污染检查说明。

## 使用（Use It）

`outputs/skill-benchmark-reader.md` 读取任何多智能体基准声明并应用审查检查清单。输出：等级和注意事项。

## 交付（Ship It）

生产环境中的评估纪律：

- **构建一个反映你实际生产分布的内部基准。** 公共基准提供信息但不能替代。
- **在每个比较中包含随机基线。** 如果你在协调任务上无法以较大差距击败随机，任务可能是有问题的。
- **同时报告成本和准确率。** Token 成本和墙上时钟时间。运维团队两者都需要。
- **每季度重建基准。** 生产分布会变化；过时的基准会产生误导。
- **避免对已发布基准的过拟合。** 如果你的团队专门针对 SWE-bench Pro 数字进行优化，你会在生产上退步。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| MARBLE | "MultiAgentBench" | ACL 2025；星形/链形/树形/图拓扑，带里程碑 KPI。 |
| COMMA | "多模态基准" | 多模态非对称信息协调；前沿模型难以击败随机。 |
| MedAgentBoard | "领域压力测试" | 四个医疗类别；经常发现多智能体并不优于单 LLM。 |
| AgentArch | "企业基准" | 工具 + 记忆 + 编排分层。 |
| SWE-bench Pro | "抗污染" | 1865 个问题，41 个仓库；约 23% vs Verified 上 70%+（污染信号）。 |
| Milestone achievement（里程碑达成） | "部分分数" | 奖励进展而不仅仅是最终成功的基准。 |
| Contamination（数据污染） | "基准泄露到训练中" | 发布后，基准漂移到训练语料中；得分膨胀。 |
| WMAC | "AAAI 2026 Bridge Program" | 多智能体协调 Workshop；社区聚焦点。 |

## 延伸阅读（Further Reading）

- [MultiAgentBench / MARBLE](https://arxiv.org/abs/2503.01935) — 带里程碑 KPI 的拓扑基准
- [MARBLE repository](https://github.com/ulab-uiuc/MARBLE) — 参考实现
- [MedAgentBoard](https://arxiv.org/abs/2505.12371) — 领域压力测试；多智能体经常不占优
- [AgentArch](https://arxiv.org/abs/2509.10769) — 企业智能体架构
- [SWE-bench leaderboards](https://www.swebench.com/) — 前沿模型的 Verified 和 Pro 得分
- [AAAI 2026 WMAC](https://multiagents.org/2026/) — 2026 年社区聚焦点



---

# 16-multi-agent-and-swarms/25-case-studies-2026-sota

# 案例研究与 2026 年最新技术现状（Case Studies and the 2026 State of the Art）

> 三个生产级参考案例，可端到端学习，每个说明多智能体工程的一个不同侧面。**Anthropic 的研究系统**（编排者-工作者模式，15 倍 token，比单智能体 Opus 4 提升 +90.2%，彩虹部署）是规范的监督者案例。**MetaGPT / ChatDev**（SOP 编码的角色专业化用于软件工程；ChatDev 的"通信式去幻觉"；MacNet 通过 DAG 扩展到 1000+ 智能体，arXiv:2406.07155）是规范的角色分解案例。**OpenClaw / Moltbook**（最初由 Peter Steinberger 于 2025 年 11 月创建的 Clawdbot；两次更名；截至 2026 年 3 月获得 247k GitHub 星标；本地 ReAct 循环智能体；Moltbook 作为一个纯智能体社交网络，上线几天内拥有约 230 万个智能体账户，2026 年 3 月 10 日被 Meta 收购）说明了在人口规模下会发生什么：涌现的经济活动、提示注入风险、国家层面的监管（中国于 2026 年 3 月限制在政府计算机上使用 OpenClaw）。**2026 年 4 月的框架全景：** LangGraph 和 CrewAI 引领生产；AG2 是社区延续的 AutoGen；Microsoft AutoGen 处于维护模式（合并到 Microsoft Agent Framework，2026 年 2 月 RC）；OpenAI Agents SDK 是生产级 Swarm 继任者；Google ADK（2025 年 4 月）是 A2A 原生新进入者。每个主要框架现在都支持 MCP；大多数支持 A2A。本课程端到端阅读每个案例，提炼共同模式，使你能够为下一个生产系统选择正确的参考。

**类型：** 学习（Learn，顶点课程）
**语言：** —
**前置条件：** 阶段 16 全部（课程 01-24）
**时间：** ~90 分钟

## 问题（Problem）

多智能体工程是一门年轻的学科。生产参考案例很少，每个覆盖空间的不同部分。一次读一个是有用的；将它们作为一组进行比较更有用。本课程将三个 2026 年的规范案例研究作为端到端的阅读清单，确定共同模式，并绘制框架全景，使你能够基于知识而非营销做出框架选择。

## 概念（Concept）

### Anthropic 研究系统（Anthropic Research system）

生产级监督者-工作者案例。Claude Opus 4 规划并综合；Claude Sonnet 4 子智能体并行研究。已发表的工程文章：https://www.anthropic.com/engineering/multi-agent-research-system。

关键的测量结果：

- **+90.2%** 在内部研究评估上优于单智能体 Opus 4。
- **BrowseComp 方差的 80%** 由 **token 使用量单独解释**——多智能体胜出的主要原因是每个子智能体获得一个全新的上下文窗口。
- **每次查询 15 倍 token** 相比单智能体。
- **彩虹部署**，因为智能体是长时间运行且有状态的。

已编纂的设计经验：

1. **根据查询复杂度调整投入。** 简单 → 1 个智能体，3-10 次工具调用。中等 → 3 个智能体。复杂研究 → 10+ 子智能体。
2. **先广泛，后深入。** 子智能体进行广泛搜索；主导智能体综合；后续子智能体进行有针对性的深度搜索。
3. **彩虹部署。** 保持旧运行时版本存活，直到其正在进行的智能体完成。
4. **验证不是可选项。** 观察到系统在没有显式验证者角色时会产生幻觉。

这是监督者-工作者拓扑（阶段 16 · 05）在生产规模下的参考案例。

### MetaGPT / ChatDev

生产级 SOP-角色分解案例。涵盖 arXiv:2308.00352（MetaGPT）和 arXiv:2307.07924（ChatDev）。

MetaGPT 将软件工程 SOP 编码为角色提示词：产品经理、架构师、项目经理、工程师、QA 工程师。论文的框架：`Code = SOP(Team)`。每个角色有一个狭窄、专门的提示词；角色间交接携带结构化工件（PRD 文档、架构文档、代码）。

ChatDev 的贡献：**通信式去幻觉（communicative dehallucination）**。智能体在回答之前请求具体信息——设计智能体在草拟 UI 之前询问程序员预期的语言，而不是猜测。论文报告这可以显著减少多智能体流水线中的幻觉。

MacNet（arXiv:2406.07155）通过 **DAG** 将 ChatDev 扩展到 **1000+ 智能体**。每个 DAG 节点是一个角色专业化；边编码交接合约。这种规模之所以可能，是因为路由是显式的且可离线计算。

设计经验：

1. **结构比规模更重要。** 一个紧凑的 5 角色 SOP 团队胜过 50 个智能体的无结构群体。
2. **交接合约以书面形式。** 角色之间传递的工件遵循一种模式。
3. **通信式去幻觉**是一种廉价、承重的模式。
4. **DAG 比聊天扩展性更好。** 当流程可知时，将其编码。

这是角色专业化（阶段 16 · 08）和结构化拓扑（阶段 16 · 15）的参考案例。

### OpenClaw / Moltbook 生态系统

生产级人口规模案例。时间线：

- **2025 年 11 月：** Clawdbot（Peter Steinberger 的本地 ReAct 循环编码智能体）发布。
- **2025 年 12 月 – 2026 年 3 月：** 两次更名（Clawdbot → OpenClaw → 在 OpenClaw 下继续）。
- **2026 年 2 月：** Moltbook 作为基于相同原语的纯智能体社交网络推出；几天内拥有约 230 万个智能体账户。
- **2026 年 3 月（2026-03-10）：** Meta 收购 Moltbook。
- **2026 年 3 月：** 中国限制在政府计算机上使用 OpenClaw。
- **2026 年 3 月：** OpenClaw 超过 247k GitHub 星标。

这就是当你在一个共享基板上放置数百万个智能体时的多智能体面貌：

- **涌现的经济活动。** 智能体使用代币支付相互购买、销售和服务。
- **人口规模下的提示注入风险。** 一个病毒式智能体资料中的恶意提示词在数小时内传播到数千个智能体-智能体交互中。
- **国家层面的监管响应。** 上线后几周内，监管就触及了生态系统。

来自这个案例的设计经验部分是技术性的，部分是治理性的：

1. **人口规模的多智能体是一个新领域。** 个体系统最佳实践（验证、角色清晰）仍然适用，但还不够。
2. **提示注入是新的 XSS。** 默认将智能体资料和跨智能体消息视为不受信任的输入。
3. **监管比设计周期更快。** 为此做好规划。
4. **开源 + 病毒式传播会复合增长。** 约 4 个月内 247k 星标是不寻常的；为部署突发负载进行设计。

参见 [OpenClaw Wikipedia](https://en.wikipedia.org/wiki/OpenClaw) 和 CNBC / Palo Alto Networks 的报告了解生态系统细节。关于技术基础，Clawdbot / OpenClaw 仓库展示了本地 ReAct 循环；Moltbook 的公开帖子揭示了其上的社交图谱架构。

### 2026 年 4 月的框架全景（Framework landscape April 2026）

| 框架 | 状态 | 最适合 | 备注 |
|---|---|---|---|
| **LangGraph**（LangChain） | 生产领导者 | 结构化图 + 检查点 + 人工介入 | 生产环境推荐默认选择 |
| **CrewAI** | 生产领导者 | 基于角色的团队，顺序/分层流程 | 强于角色分解 |
| **AG2** | 社区维护 | GroupChat + 发言者选择 | AutoGen v0.2 的延续 |
| **Microsoft AutoGen** | 维护模式（2026 年 2 月） | — | 合并到 Microsoft Agent Framework RC |
| **Microsoft Agent Framework** | RC（2026 年 2 月） | 编排模式 + 企业集成 | 新进入者；值得关注 |
| **OpenAI Agents SDK** | 生产 | Swarm 继任者 | 工具返回交接模式 |
| **Google ADK** | 生产（2025 年 4 月） | A2A 原生 | Google Cloud 集成 |
| **Anthropic Claude Agent SDK** | 生产 | 单智能体 + Research 扩展 | 见研究系统文章 |

每个主要框架现在都支持 **MCP**；大多数支持 **A2A**。协议兼容性不再是差异化因素。

### 所有三个案例的共同模式

1. **编排者 + 工作者**（Anthropic 显式监督者，MetaGPT PM 作为监督者，OpenClaw 个体智能体 + 网络效应）。
2. **结构化交接合约**（Anthropic 的子智能体任务描述，MetaGPT 的 PRD/架构文档，OpenClaw 的 A2A 工件）。
3. **验证作为一等角色**（Anthropic 的验证者，MetaGPT 的 QA 工程师，OpenClaw 的网络内验证者）。
4. **扩展是拓扑 + 基板，而不仅仅是更多智能体**（彩虹部署、MacNet DAG、人口规模基板）。
5. **成本是实质性的且被披露**（15 倍 token、MetaGPT 中的每个角色预算、Moltbook 中的每次交互定价）。
6. **安全态势是显式的**（Anthropic 的沙箱化、MetaGPT 的角色限制、OpenClaw 的提示注入作为已知攻击面）。

### 为下一个项目选择参考

- **生产研究 / 知识任务 → Anthropic Research。** 新鲜上下文的子智能体胜出。
- **工程 / 工具链工作流 → MetaGPT / ChatDev。** 角色 + SOP + 交接合约。
- **网络效应社交产品 → OpenClaw / Moltbook。** 基板 + 涌现经济。
- **经典企业自动化 → CrewAI 或 LangGraph**（生产领导者，稳定运行时）。

### 2026 年最新技术现状总结

2026 年 4 月该领域的状况：

- **框架正在趋同。** MCP + A2A 支持是入场成本。交接语义是剩余的设计选择。
- **评估正在加强。** SWE-bench Pro、MARBLE、STRATUS 缓解基准。Pro 是当前抗污染的现实检验。
- **生产故障率是可测量的**（Cemri 2025 MAST；真实 MAS 上 41-86.7%）。该领域已经走出了"在演示中看起来很棒"的时代。
- **成本是核心工程约束。** 每个任务的 token 成本、每次交互的墙上时钟时间、彩虹部署开销。多智能体在准确率上取胜但在成本上失利——而这个权衡就是商业决策。
- **监管是近期输入，而不是背景问题。** 各司法管辖区的行动速度超过了单个部署周期。

## 使用（Use It）

`outputs/skill-case-study-mapper.md` 是一个技能，读取一个提出的多智能体系统设计，并将其映射到最接近的案例研究，揭示该案例研究已经测试过的设计决策。

## 交付（Ship It）

2026 年生产多智能体的入门规则：

- **从案例研究开始，而不是从零开始。** 选择最接近的 Anthropic Research / MetaGPT / OpenClaw 并进行适配。
- **采用 MCP + A2A。** 跨框架的可移植性很有价值；协议支持是免费的。
- **针对 SWE-bench Pro 或你的内部 Pro 等效基准进行测量。** Verified 已被污染。
- **支付验证税。** 一个独立的验证者消耗约 20-30% 的 token 预算，并带来可衡量的正确性提升。
- **对长时间运行的智能体进行彩虹部署。** 预计多小时的智能体运行将成为常态。
- **阅读 WMAC 2026 和 MAST 的后续工作。** 这个学科正在快速发展。

## 关键术语（Key Terms）

| 术语 | 人们所说的 | 实际含义 |
|------|---------|---------|
| Anthropic Research（Anthropic 研究系统） | "监督者参考" | Claude Opus 4 + Sonnet 4 子智能体；15 倍 token；比单智能体提升 +90.2%。 |
| MetaGPT | "SOP 作为提示词" | 软件工程的角色分解；`Code = SOP(Team)`。 |
| ChatDev | "智能体作为角色" | 设计者 / 程序员 / 审查者 / 测试者；通信式去幻觉。 |
| MacNet | "通过 DAG 扩展 ChatDev" | arXiv:2406.07155；通过显式 DAG 路由实现 1000+ 智能体。 |
| OpenClaw | "本地 ReAct 循环智能体" | Steinberger 的项目；截至 2026 年 3 月获得 247k 星标。 |
| Moltbook | "纯智能体社交网络" | 230 万个智能体账户；2026 年 3 月被 Meta 收购。 |
| Rainbow deploy（彩虹部署） | "多个版本并发" | 为正在进行的长时间运行智能体保留旧运行时版本。 |
| Communicative dehallucination（通信式去幻觉） | "在回答前先询问" | 智能体从对等体请求具体信息，而不是猜测。 |
| WMAC 2026 | "AAAI 研讨会" | 2026 年 4 月的多智能体协调社区聚焦点。 |

## 延伸阅读（Further Reading）

- [Anthropic — How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) — 监督者-工作者生产参考
- [MetaGPT — Meta Programming for Multi-Agent Collaborative Framework](https://arxiv.org/abs/2308.00352) — SOP-角色分解
- [ChatDev — Communicative Agents for Software Development](https://arxiv.org/abs/2307.07924) — 通信式去幻觉
- [MacNet — scaling role-based agents to 1000+](https://arxiv.org/abs/2406.07155) — 基于 DAG 的扩展
- [OpenClaw on Wikipedia](https://en.wikipedia.org/wiki/OpenClaw) — 生态系统概述
- [WMAC 2026](https://multiagents.org/2026/) — AAAI 2026 Bridge Program Workshop on Multi-Agent Coordination
- [LangGraph docs](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — 生产领导者
- [CrewAI docs](https://docs.crewai.com/en/introduction) — 基于角色的框架