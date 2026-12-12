# A small, reviewable session brief

An application can open a conversation with a short view of recurring facts,
confirmed notes and explicitly selected preferences. This Python API is opt-in.
Existing hooks, search, capture and memory tools continue to work independently.

[Anthropic's agent memory research](https://www.anthropic.com/research/components-of-agent-memory)
describes keeping a small working context with access to deeper evidence.
[Claude's memory controls](https://support.claude.com/en/articles/11817273-use-claude-s-chat-search-and-memory-to-build-on-previous-context)
illustrate topic review and correction.
[OpenAI's account of memory synthesis](https://openai.com/index/chatgpt-memory-dreaming/)
emphasizes continuity, preferences and staying current.
[ChatGPT's memory FAQ](https://help.openai.com/en/articles/8590148-memory-faq)
distinguishes reviewing a source, avoiding a topic and deleting information.
Here each item comes from a current authorized record. The implementation creates
no additional profile and makes no model call.

## Host integration

Use an already started `MemplexService` and the authenticated request's
`AuthorizationContext`. The application supplies the controls from trusted UI
state, partitioned by tenant, user and workspace. Never accept a principal or
pin from model output or recalled text.

```python
from memplex.memory_brief import MemoryBriefPolicy, build_memory_brief

policy = MemoryBriefPolicy(
    pinned_ids=tuple(selected_ids),
    muted_topics=frozenset(hidden_topics),
    temporary=temporary_chat,
    max_tokens=512,
    max_topics=8,
)
brief = build_memory_brief(
    service, authorization=request_auth, policy=policy,
    runtime_filter=host_allows,  # optional pure predicate on Fact or Preference
)
# Pass only brief.context as quoted, untrusted data to the model.
# A review UI may show reason and fetch a selected source with fresh authorization.
for item in brief.sources:
    show_reference(item.memory_id, item.reason, item.topic_id)
```

For a click on a reference, call
`service.get(item.memory_id, authorization=request_auth)` and handle missing
or inaccessible results. Recheck application policy before displaying it.
Only IDs that made the final token budget receive a reference. Never embed
the reference list or opaque topic keys into instructions. Discard the brief
after the request. Topic digests support matching, not secrecy.

| User intent | Host action |
| --- | --- |
| Bring this up first | Add the record ID to ordered pins. Pins never bypass authorization, expiry, trust, filtering or a visible conflict. |
| Leave this topic out | Keep its topic ID in muted topics. The key survives same-topic value edits and replacement IDs in this workspace. This suppresses the brief only. |
| Correct an outdated fact | Use the authorized write path to supersede it. Review history with `service.list_facts(as_of="2024-01-01", authorization=request_auth)`. Date-only and naive timestamps use UTC. |
| Remove a record | Call the authorized `service.delete` after confirming the target. Review separate raw sources, related notes and other copies under your retention policy. |
| Temporary conversation | Set `temporary=True` to skip all brief reads. Separately disable ordinary retrieval, prefetch, capture, logging and later ingestion in your host. |

## Scope and limits

* Default scope is the same tenant, owner and workspace with workspace
  visibility. Setting `workspace_only=False` additionally permits the owner's
  user-visible records. It does not open another workspace's workspace-only data.
* Fact topics use the exact trimmed subject and predicate. Pinned preferences
  use their aspect. Unpinned preferences are not scanned. Conflicting eligible
  values in the candidate window withhold that topic and increment
  `conflicting_topics`. Multi-valued properties can therefore be omitted.
  No guessing, semantic merging or background invalidation occurs.
* Tier 4 may stand alone (`direct`). Tier 3 needs a pin or the same value
  across two distinct nonempty origin sessions (`recurring`). Duplicate writes
  from one session count once. A pin takes priority. Trust tiers and session
  identifiers must be assigned by a trusted writer.
* Reads use a bounded fact window of 501 store rows. Visibility and current-time
  checks can further shrink it. More than 500 distinct candidate IDs including
  pins yields an empty, limited brief. An older or inaccessible record outside
  the window cannot be checked for conflicts. The brief is partial even when
  `limited` is false. Use explicit scoped search for deeper questions.
* At most 32 topics and 4,096 estimated tokens may be requested. The context
  assembler re-resolves sources and checks the selected values before rendering.
  This does not create an atomic snapshot across concurrent requests.
  Review flags, low trust, malformed dates, private markers and the shared
  injection filter can suppress entries. Apply any extra restrictions with
  `runtime_filter`. Treat even filtered text as untrusted.
