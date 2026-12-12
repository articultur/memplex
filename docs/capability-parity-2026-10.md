# 能力合同对照表（2026-10）

本文回答两个问题：**(A)** 稳定版 v3.3.2 与当前未发布代码之间，能力合同变了什么；
**(B)** 同一份当前代码里，Lite 与 PostgreSQL 两个后端各自兑现了哪些能力。
每一条状态都直接取自代码 / 配置默认值 / 提交，依据列给出锚点（文件、环境开关、
提交号）。

## 口径

- **v3.3.2** = git tag `v3.3.2`（2026-09-05 发布）。
- **当前代码基线** = v3.4.1+（`main` `d1beae7` 演进工作树）：已完成 P0–P3、SOTA Wave 1–4 与 4 大硬差距收口——本地 ONNX 引导（`onnx_bootstrap.py`、`memplex embedding status|setup`、`manifest.json` 自动继承、`MEMPLEX_EMBEDDING_AUTO_BOOTSTRAP=1` 与预缓存 `fastembed` 自动发现）、Entity Hubs 跨会话分组修复与确定性回退、会话证据稠密 RRF 与 reranker hub 加权（Gap 1 / Wave 1）；长轨迹全树无损分块蒸馏（`distill_observation_chunks` 消除 25KB+ 页面 `LME2_A11Y_CAP=6000` 截断）、原生截图头/OCR/Vision 写时索引与 `SearchResult.visual_refs` 多模态附件解析（`multimodal.py`）、AgentRunbook 跨轨迹失败-成功复盘与动态环境漂移对账（`runbook_reflection.py`，`MEMPLEX_RUNBOOK_REFLECTION=1`）（Gap 2 / Wave 2）；OpenIE 实体关系三元组抽取与多跳实体桥接图构建（`openie.py`，配合 3-hop 有界 PPR）与全局优先队列 + 批量 LLM 槽位归一化 + 替换槽位继承的 B1 残余 OOV 收口（Gap 3 / Wave 3）；PostgreSQL Migrations `0009`/`0010`（三表落盘 `search_tsv` GIN、可选 `pg_trgm` GIN、全三表低维 `D<=2000` HNSW 与 pgvector >= 0.7 `halfvec` 高维 HNSW、CI `pgvector:0.8.6-pg16` + `pg_trgm` 强制契约测试）及 Lite SQLite `rw` 并发/延迟遥测、WAL 软水位自动被动 checkpoint 与 `scripts/lite_rw_soak.py` 压测工具（Gap 4 / Wave 4）。
- 状态词：**在**（代码存在且默认路径可达）/ **默认开** / **默认关**（需显式开关）/
  **实验**（有代码与测试，无产品接线）/ **不在**。
- `pyproject.toml` 的 `version` 为 `3.4.0`。

## 表 A：stable v3.3.2 vs 当前未发布

| 能力 | v3.3.2（2026-09-05） | 当前未发布 | 依据 |
|---|---|---|---|
| 热记忆 tier（working memory） | 在，默认关（`working_memory.enabled=False`）。已有 V3 按 principal scope 分区；条目**没有**可见性字段 | 在，默认关。写侧继承写入可见性 + 召回侧 `recall_context(acl=...)` 逐条复查（HEAD）；租户相等性、session/agent 绑定与 `hot_entry_visible` 判定为**工作树未提交** | `memplex/config.py`（`WorkingMemoryConfig.enabled`）；`memplex/working_memory.py`；`memplex/adapters/agent_runtime.py::hot_entry_visible`（未提交） |
| 热记忆可见性词表 | 不在（无词表概念，条目无 visibility） | 在，默认路径生效。HEAD 词表 `{tenant, workspace, private}`，未知值**静默放宽为 tenant**（提权面）；工作树统一为 `{user, workspace, session, tenant}`（与宿主节点模型 `MEMORY_VISIBILITIES` 对齐），legacy `private` 仅作 `user` 别名，未知值 `ValueError` fail-closed（未提交） | HEAD `working_memory.py`（`else "tenant"` 强制转换）；工作树 `normalise_working_memory_visibility` + `WORKING_MEMORY_VISIBILITIES` |
| local-process 热条目 scope | 不适用（无此修复） | 在（**工作树未提交**）：`hot_tier_tenant()` 把 `local-process-*` 适配租户映射到 `local` 开发租户，写/召回解析到同一分区；真实租户仍按自身分区 | `memplex/auth.py::hot_tier_tenant`、`memplex/service.py`（capture 侧 scope 映射），均未提交 |
| raw paragraph 原文层（ADR-013 Stage 2） | 不在（无 `memplex_paragraphs`、无段落检索） | 在，默认开（写路径持久化段落 + 检索融合）。`MEMPLEX_PARAGRAPH_FUSION` 默认 `fallback`（Lite 与 PG 在主检索命中为空时均回落 `search_paragraphs`，`primary`/`mixed` 时融合）。Lite 与 PG 均支持 `search_paragraphs` 与维护接口（`list_paragraphs` / `mark_paragraphs_consolidated` / `evict_paragraphs`） | 提交 `62b3a67`、`b8e4235` + Migration `0008`；`memplex/retrieval/trust_policy.py::paragraph_fusion_mode`、`memplex/storage/{lite/store.py,postgres.py}` |
| provenance trust tiers（ADR-013 Stage 1） | 不在 | 在，默认开。节点携带 `trust_tier`（user_direct=4 > session_derived=3 > external_web=2 > agent_inferred=1）；检索惩罚 `MEMPLEX_TRUST_PENALTY` 默认 0.5（tier<=2 乘 0.5）、配额 `MEMPLEX_TRUST_QUOTA` 及写侧 `MEMPLEX_TRUST_TIER2_CAP` 已在 Lite 与 PG 双端生效 | `memplex/retrieval/trust_policy.py`；`memplex/storage/lite/store.py`；`memplex/storage/postgres.py`（`_enforce_tier2_paragraph_cap` / `_rrf_merge`） |
| orchestrated query | 不在（`retrieval.orchestrated` 配置键不存在） | 在，默认自适应（`retrieval.adaptive_orchestrated=True`，`orchestrated=False`）。显式 `orchestrated=True` 无条件触发；默认调用仅在真实增强 LLM 可用且命中高收益意图（counting/preference/multi_session）或首轮置信度 `< adaptive_confidence_threshold`（0.25）时触发，显式 `orchestrated=False` 完全关闭；PAR 腿 `MEMPLEX_ORCHESTRATED_PAR` 默认 1 | `memplex/config.py`；`memplex/intent.py::classify_orchestration_trigger`；`memplex/query_pipeline.py::_maybe_adaptive_fanout`；`memplex/service.py::_prepare_query_orchestration` |
| premise resolution（ADR-013 B1） | 不在 | 在，可接入维护通道。`resolve_premises()` 支持驼峰词展开、规范化 `env_slot` 状态槽匹配、无状态向量近邻召回（接入 `EmbeddingService`）、排序优先级（slot > vector > topic > transition cue）与严格 YES 判定；经 `replace_function`/`add_fact`/`add_preference` 写回并调用 `mark_paragraphs_superseded()`；`SleepTimeAgent` 提供 `MEMPLEX_PREMISE_RESOLUTION=1` 选项 | `memplex/premise_resolution.py`；`memplex/sleep_time.py::_resolve_premises`；`memplex/storage/{lite/store.py,postgres.py}` |
| 长轨迹三模态抽取（Trajectory Extractor） | 不在 | 在，默认路径按结构自动路由。`is_trajectory_text()` 识别多步 Agent/浏览器轨迹，自动清除 DOM/a11y 噪音并按步骤切片，结构化抽取 `Procedure`（`domain="procedure"`）、`Error-Gotcha`（含下一步恢复前瞻）与 `Env State`（规范 `env_slot` Fact），同时保留原文段落供精确召回 | `memplex/processing/trajectory_extractor.py`；`memplex/core/engine.py` |
| consolidation（ADR-013 F3，episodic→sustained） | 不在 | 在，默认关（`MEMPLEX_CONSOLIDATION=1`）。挂在 sleep-time 回路（sleep-time 本身默认关）；规则式离线晋级 + 遗忘，不碰查询路径；Lite 与 PG 双端可用 | 提交 `cf50cae`、`d1bc02e`、`c043e0e` 后续 parity；`memplex/consolidation.py`（`_resolve_paragraphs` + `_commit_consolidation`） |
| sleep-time 计算通道 | 在，默认关（`sleep_time.enabled=False`）：improve + 推理预计算 | 在，默认关。同一回路包含 improve、推理预计算、consolidation（F3，可选）、premise resolution（B1，可选）与 entity hubs（`MEMPLEX_ENTITY_HUBS=1`，可选）维护通道 | `memplex/config.py`（`SleepTimeConfig.enabled`）；`memplex/sleep_time.py::run_once` |
| entity hubs（v13 配方产品移植） | 不在 | 在，默认关（`MEMPLEX_ENTITY_HUBS=1`）并暴露 `MemplexService.build_entity_hubs()` 入口。从段落层推断会话，为跨会话实体物化可检索枚举 Function；Lite 与 PG 双端可用 | `memplex/entity_hubs.py`；`memplex/service.py::build_entity_hubs`；`memplex/sleep_time.py::_build_entity_hubs` |
| SQLite authority rw 模式（ADR-012） | 不在（JSON pair 是唯一权威持久化；无 `sqlite_v2.py`） | 在，默认关。`MEMPLEX_LITE_SQLITE_SHADOW=1`（Phase A）、`MEMPLEX_LITE_SQLITE_AUTHORITY=read|rw`（Phase B/C）：兄弟库隔离（`sqlite_v2_path_for`）、全提交语义/NaN 校验、30s busy_timeout、双模式耐久测试参数化，以及真实 `SIGKILL` 崩溃矩阵 + 4 进程并发争抢 soak 测试在库 | `memplex/storage/lite/sqlite_v2.py`；`memplex/storage/lite/{store.py,durability.py}`；`tests/test_rw_crash_matrix.py`；`tests/test_sqlite_authority_safety.py` |
| peer-mesh 对等协调 | 不在 | 在，实验。Phase 1 纯协议核（版本向量/Merkle 反熵/reconcile）、Phase 2 HTTP gossip transport、Phase 3 窄交换（按 id 清单）；仅 contract tests（`tests/test_peer_mesh*.py`），无任何产品接线（包内零 import） | 提交 `be6619d`/`27af8d4`/`5b7e1d2`；`memplex/peer_mesh.py`、`memplex/peer_mesh_transport.py` |
| gap_forensics 归因工具 | 不在 | 在。2026-10-02 首跑（`e95787c`，证据 manifest 归因为 context 11/17）；2026-10-23 测量修订（**工作树未提交**）修复两处缺陷后重跑：归因反转为 **retrieval 15/17**（counting 题按全覆盖判定）、context 1、answerer 1；旧 stage_counts 与 0.8796 上界**冻结**（manifest 标注不得用于决策） | `scripts/gap_forensics.py`；`docs/evidence/product-gap-forensics/manifest.json`（`measurement_revision` 段）+ `summary-rev1.json`（未提交） |
| raw paragraph ACL 身份绑定 | 不适用（v3.3.2 无段落层） | 在（**工作树未提交，2026-10-24**）：段落行携带写方 tenant/subject/workspace/visibility（扁平字段 + `memplex_*` namespace 副本，首写绑定）；检索/`service.get`/runtime namespace 过滤三层均按该身份判定——认证 runtime 召回自己的段落，跨租户/跨主体隔离，legacy 无身份行 fail-closed 退 local-development；段落视图 `to_dict` 进入读侧注入扫描 | `storage/lite/store.py::persist_paragraphs`、`authorization.py::_RawParagraphView`、`retrieval/multi_path.py::filter_by_namespace`（均未提交）；`tests/test_raw_paragraph_identity.py` |
| 检索级基线矩阵 + Raw-RAG 对照 | 不在 | 在（**工作树未提交，2026-10-24**）：`scripts/product_retrieval_baseline.py` 本地无 API，同库对比 default/orchestrated/parity/Raw-RAG 四组合的会话级 any/full 覆盖（计数题分层） | `scripts/product_retrieval_baseline.py`；`benchmarks/results/product-retrieval-baseline/`（本地，gitignored） |

| MCP progressive disclosure（`memory_search` + `memory_get`） | 仅支持 `memory_search` 全文返回与单 ID `memory_get` | 在，默认开：`memory_search(detail="index")` 支持 Layer-1 轻量目录索引（省略正文、`est_tokens` 预算可见），`ContextAssembly.outline()` 暴露安全预算裁剪条目，`memory_get(memory_ids, max_tokens)` 批量按预算解析（跨租户/过期统一归入 `missing`） | `memplex/context.py::ContextAssembly.outline`；`memplex/adapters/mcp_server.py`（`_tool_memory_search` / `_tool_memory_get_batch`） |

## 表 B：Lite vs PostgreSQL parity（当前工作树）

| 能力 | Lite | PostgreSQL | 判定 |
|---|---|---|---|
| sync 仓储操作集 | 实现 `AbstractSyncRepository` 全部 17 个抽象方法 | 同左，逐方法签名锁步 | **parity**（`tests/test_sync_repository_contract.py` 钉死 17 方法集合与两实现） |
| 行级安全（RLS） | 无数据库层 RLS；租户/主体/工作区/会话隔离由应用层执行（AuthorizationGate + scope 前缀 + 热记忆 ACL） | `ENABLE/FORCE ROW LEVEL SECURITY` + 逐表 `<table>_scope` policy（含 0007 段落表的 user/workspace/session 四要素合同） | **PG-only**（Lite 语义等价、执行点在进程内） |
| paragraph 持久化与读取 | 在（写路径权威层，`_paragraphs`；支持单事务/批量读取） | 在（`memplex_paragraphs` 表，migration 0007；`persist_paragraphs` + `read_context_nodes` 单事务多表批量读取） | **parity**（读写与 batched context read 一致） |
| paragraph 检索 | 在：BM25 段落腿 + 四档融合（`MEMPLEX_PARAGRAPH_FUSION` 默认 fallback、primary 为基准配方）+ 会话证据检索 | 在：`search_session_evidence` 通过作用域 SQL + `rank_session_passages` 检索原文段落；`search_paragraphs` 支持 BM25 段落检索，`MEMPLEX_PARAGRAPH_FUSION` 默认 `fallback`（空命中回落段落）并支持 `primary`/`mixed`/`off` | **parity**（四档融合与会话证据检索全对齐） |
| paragraph 同步 | 在：写/更新/删除本地捕获发射 + 快照物化 + 入站 apply | 在（Migration `0008` Phase-B）：`memplex_sync_paragraphs_before/after` 触发器本地捕获发射、`memplex_paragraphs` 快照 `UNION ALL`、便携 payload（`id` + `provenance.source_document_id`）与入站 `memplex_sync_apply_inbound` 全链路打通 | **parity**（PG↔Lite 双向段落同步与快照 wire 对齐） |
| trust 惩罚 / 配额 / cap | 读侧 `MEMPLEX_TRUST_PENALTY`（默认 0.5）+ `MEMPLEX_TRUST_QUOTA`；写侧 `MEMPLEX_TRUST_TIER2_CAP` | 读侧经 `memplex/retrieval/trust_policy.py` 与 Lite 一致；写侧 `MEMPLEX_TRUST_TIER2_CAP` 通过 `_enforce_tier2_paragraph_cap` 在事务内淘汰超限旧段落 | **parity**（读写双侧对齐） |
| vector_search 覆盖节点类型 | Function（FTS5 BM25+trigram 与向量腿融合）+ Fact/Preference（BM25 + 向量腿）+ Paragraph；可选 `MEMPLEX_SPARSE_LEG=1`；支持 `memplex embedding setup`、`fastembed` 预缓存及 `~/.cache/memplex/onnx`（含 `manifest.json`）自动稠密发现 | 词法腿覆盖 Function + Fact + 默认开启的 Preference（`MEMPLEX_PG_PREFERENCE_FUSION=1`，支持 `=0` 关闭），三表均走落盘 `search_tsv` GIN 索引（Migrations `0001`/`0009`），具备多关键词 OR 放宽与对齐可选 `pg_trgm` GIN 的 ACL 作用域 CJK 二元分词回退；Migrations `0008`/`0009`/`0010` 为三表提供 `embedding vector(D)`、全三表 HNSW（`D<=2000`）及 pgvector >= 0.7 `halfvec` HNSW（`2000<D<=4000`），并支持入站同步 `embedding IS NULL` 后台无回声补齐 | **parity**（Function/Fact/Preference 词法 GIN、CJK/OR 回退、全三表原生/高维向量索引与默认融合全对齐） |
| compaction（5 阶段管线） | 在（经 `MemoryStore` ABC，作用于抽取节点） | 在（同左，后端无关） | **parity**；语义注记：raw paragraph 不参与 prune（治理衰减审计：约束经 compaction 后在库与检索面均存活） |
| consolidation（F3 晋级/遗忘） | 在（默认关；需要 `store._paragraphs`） | 在（默认关；通过 `list_paragraphs` / `mark_paragraphs_consolidated` / `evict_paragraphs` 持久落盘） | **parity** |
| entity hubs 维护通道 | 在（默认关；需要段落层推断会话） | 在（默认关；通过 `list_paragraphs` + `store.get()` 幂等物化） | **parity** |
| premise 段落戳与过滤 | `resolve_premises` + `mark_paragraphs_superseded` + 检索腿过滤 `premise_superseded` | 同上：`Fact`/`Preference` 类型化持久化、`mark_paragraphs_superseded` JSONB 更新，以及 `_rrf_merge` / `search_session_evidence` 过滤 | **parity** |

### 已知差异的语义影响

1. **RLS 执行点不同**：PG 在数据库层强制（绕过应用的直连读也被拦），Lite 在进程内（AuthorizationGate）。可见性四要素（tenant/user/workspace/session + source_agent）的语义合同两端一致（0007/0008 policy 与 `hot_entry_visible` 对齐），但“谁执行”不同决定了威胁模型不同。
2. **PG 大规模语料压测待补**：Migration `0009` 已将 `memplex_facts`/`memplex_preferences` 的词法腿从查询期 `LATERAL to_tsvector` 升级为落盘生成列 `search_tsv` + GIN 索引，并在 `pg_trgm` 可用时挂载 trigram GIN、在 pgvector >= 0.7 且 `2000 < D <= 4000` 时挂载 `halfvec` HNSW；十万级以上大规模多租户语料上的 P95/P99 延迟仍需独立性能压测验证。
