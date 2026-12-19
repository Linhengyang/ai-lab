# ai-lab 目录依赖关系图

> 约定：`A → B` 表示 **A 依赖 B**（箭头指向被依赖方）。
> 本表只列**显式依赖**（同层单向依赖 + 对直接下层的依赖 + 外部依赖）。**跨层（跳层）依赖是隐式的、不言自证的**：
> 只要保证了对直接下层的依赖，向下任意层的直接使用即自然成立，无需列出，也不视为违规。
> 例：`implementations` 只列 `→ integrations`，但它可以直接使用 `datakit` / `aiml` / `native` / `common`。

## 分层总览

| 层 | 目录 | 定位 |
|---|---|---|
| 层6 | benchmarks、experiments、docs、tests | 顶层报告 / 结论（性能报告、实现报告、文档、测试） |
| 层5 | applications、services | 完整应用与对外服务 |
| 层4 | implementations、tools、scripts | 端到端参考实现 + 工程辅助 / 独立脚本（同完成度） |
| 层3 | integrations | 与外部代码 / 标准的兼容适配 |
| 层2 | datakit、aiml、inference、training | 核心能力（两两互不依赖） |
| 层1 | common、native/ext/build | 通用基础（可被所有其他目录引用） |
| 外部 | third_party、外部环境包 | 复制源码 / import 式环境 |

层链：层6 → 层5 → 层4 → 层3 → 层2 → 层1。

## 依赖邻接表

| 目录 | 层 | 直接依赖（显式） | 可选 / 辅助依赖 | 备注 |
|---|---|---|---|---|
| benchmarks | 层6 | applications、services | tools、scripts | 性能报告；其余各层隐式可达 |
| experiments | 层6 | applications、services | tools、scripts | 实现报告；其余各层隐式可达 |
| docs | 层6 | applications、services | tools、scripts | 文档；其余各层隐式可达 |
| tests | 层6 | applications、services | tools、scripts | 所有代码的测试；其余各层隐式可达 |
| services | 层5 | applications、implementations | — | 实现 applications 对外服务；`services → applications` 单向 |
| applications | 层5 | implementations | — | 解决实际问题的完整应用（rag、harness plugin 等） |
| implementations | 层4 | integrations | — | 论文/模型/算法端到端参考实现；核心层 / 层1 隐式可达 |
| tools | 层4 | implementations | — | 工程辅助（profiling 等）；与 scripts 互不依赖 |
| scripts | 层4 | implementations | — | 独立脚本；与 tools 互不依赖 |
| integrations | 层3 | datakit、aiml、inference、training、third_party | — | 本库与外部代码/标准的兼容适配 |
| datakit | 层2 | common、native/ext/build | — | 无环境依赖 |
| aiml | 层2 | common、native/ext/build | 外部环境包 | 与 datakit/inference/training 互不依赖 |
| inference | 层2 | common、native/ext/build | 外部环境包 | 与 datakit/aiml/training 互不依赖 |
| training | 层2 | common、native/ext/build | 外部环境包 | 与 datakit/aiml/inference 互不依赖 |
| common | 层1 | native/ext/build | — | 通用计算基础设施；外部仅 stdlib + numpy |
| native/ext/build | 层1 | （无） | — | 基础；native(C++/Rust 源码)→build(.so)→ext(py 提示/包管理) 绑定深、合并表示 |
| third_party | 外部 | （无，外部源码） | — | 直接复制进库的外部源码；仅 integrations 引入 |
| 外部环境包 | 外部 | （无，外部环境） | — | torch/vllm/transformers/sglang/megatron/deepspeed；import 式；仅 aiml/inference/training 可选 |

## 依赖图（Mermaid）

```mermaid
graph TD
  subgraph L6["层6 顶层报告 / 结论"]
    BENCH["benchmarks<br/>(性能报告)"]
    EXP["experiments<br/>(实现报告)"]
    DOCS["docs<br/>(文档)"]
    TESTS["tests<br/>(所有代码的测试)"]
  end

  subgraph L5["层5 完整应用与服务"]
    APPS["applications<br/>(解决实际问题的完整应用)"]
    SVCS["services<br/>(applications 对外提供的服务)"]
  end

  subgraph L4["层4 参考实现与辅助（同完成度）"]
    IMPL["implementations<br/>(论文/模型/算法端到端参考实现)"]
    TOOLS["tools<br/>(工程辅助, 如 profiling)"]
    SCRIPTS["scripts<br/>(独立脚本)"]
  end

  subgraph L3["层3 集成适配"]
    INTEG["integrations<br/>(与外部代码/标准的兼容适配)"]
  end

  subgraph L2["层2 核心能力（两两互不依赖）"]
    DATAKIT["datakit"]
    AIML["aiml"]
    INFER["inference"]
    TRAIN["training"]
  end

  subgraph L1["层1 基础（可被所有其他目录引用）"]
    COMMON["common<br/>(通用计算基础设施;<br/>外部仅 stdlib + numpy)"]
    NEB["native / ext / build<br/>(C++/Rust 源码 + .so 产物<br/>+ py 类型提示/包管理)"]
  end

  subgraph EXT["外部"]
    TP["third_party<br/>(复制进库的外部源码)"]
    ENV["外部环境包 (import 式)<br/>torch / vllm / transformers<br/>sglang / megatron / deepspeed"]
  end

  %% 层6 -> 层5
  BENCH --> APPS
  BENCH --> SVCS
  EXP --> APPS
  EXP --> SVCS
  DOCS --> APPS
  DOCS --> SVCS
  TESTS --> APPS
  TESTS --> SVCS
  %% 层6 可调用辅助工具（跨层, 辅助性）
  BENCH -.-> TOOLS
  BENCH -.-> SCRIPTS
  EXP -.-> TOOLS
  EXP -.-> SCRIPTS
  DOCS -.-> TOOLS
  DOCS -.-> SCRIPTS
  TESTS -.-> TOOLS
  TESTS -.-> SCRIPTS

  %% 层5 内部 + 层5 -> 层4
  SVCS --> APPS
  APPS --> IMPL
  SVCS --> IMPL

  %% 层4 内部 + 层4 -> 层3
  TOOLS --> IMPL
  SCRIPTS --> IMPL
  IMPL --> INTEG

  %% 层3 -> 层2 + 外部源码
  INTEG --> DATAKIT
  INTEG --> AIML
  INTEG --> INFER
  INTEG --> TRAIN
  INTEG --> TP

  %% 层2 -> 层1
  DATAKIT --> COMMON
  DATAKIT --> NEB
  AIML --> COMMON
  AIML --> NEB
  INFER --> COMMON
  INFER --> NEB
  TRAIN --> COMMON
  TRAIN --> NEB
  %% 层2 可选环境依赖
  AIML -.-> ENV
  INFER -.-> ENV
  TRAIN -.-> ENV

  %% 层1 内部
  COMMON --> NEB
```

## 约束（防循环依赖 / 支持独立打包）

1. **单向分层**：依赖只允许向下（或同层内指定的单向边），禁止向上 / 反向边，保证 DAG、无循环。
2. **层1 通用基础**：`common` 与 `native/ext/build` 组成层1，可被所有其他目录引用；`common → native/ext/build`。
3. **层2 互不依赖**：`datakit`、`aiml`、`inference`、`training` 两两之间无依赖，只依赖层1（及可选环境包）。
4. **层4 辅助互不依赖**：`tools` 与 `scripts` 互不依赖，均只依赖 `implementations`。
5. **层5 单向**：`services → applications`，反向禁止。
6. **跨层隐式**：跳层的直接使用（如 implementations→datakit/aiml/native/common）无需列出，由对直接下层的依赖传递保证。
7. **两类外部依赖严格区分**：`third_party` 为复制进库的外部**源码**（仅 integrations 引入）；外部环境包为 pip/import 式**环境**（仅 aiml/inference/training 可选）。
8. **独立打包**：任一目录 / 层可沿其依赖闭包独立发布；层1 最先可独立，向上逐层叠加，互不反向牵连。