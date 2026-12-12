"""Session topics, first-hand statements, and semantic budget fairness."""
import pytest

from memplex.retrieval.session_evidence import rank_session_passages


def _row(pid, body, session="capture"):
    return {"id": str(pid), "origin_session": session, "raw_text": body}


@pytest.mark.parametrize(("query", "report", "other"), [
    ("How many nurseries did I visit?", "User: We visited a nursery.", "Assistant: Try these nurseries."),
    ("List all my bookings.", "Human: I made one booking.", "Agent: Here are ideas for bookings."),
    ("What migrations did I finish?", "User: I finished a migration.", "Assistant: Migrations can take weeks."),
])
def test_first_hand_inflections_beat_a_repeated_assistant_suggestion(query, report, other):
    rows = [_row("hint", other * 3, "hint"), _row("actual", report, "actual")]
    hits = rank_session_passages(query, rows, 2, conversations_only=False)
    assert hits[0].func_id == "actual" and hits[0].summary == report


@pytest.mark.parametrize(("query", "report", "hint"), [
    ("How much did I pay for pottery?", "See you!\nUser: I paid $64 for pottery.",
     "User: Hi.\nAssistant: A pottery kit costs $19. Pottery clay costs $6."),
    ("我买陶器花了多少钱？", "[周五] 用户：买陶器花了45元。", "用户：你好\n助手：买陶器约需80元。陶器约需80元。"),
])
def test_embedded_user_turn_preferred_without_rewriting_source(query, report, hint):
    hits = rank_session_passages(query, [_row("tip", hint), _row("record", report)], 1, conversations_only=True)
    assert [(h.func_id, h.summary) for h in hits] == [("record", report)]


def test_explicit_assistant_recall_does_not_receive_user_boost():
    rows = [_row("question", "User: I need help with my camera."),
            _row("reply", "Assistant: I recommended the silver camera. That camera works outside.")]
    hits = rank_session_passages("Which camera did you recommend to me?", rows, 1, conversations_only=True)
    assert hits[0].func_id == "reply"


def test_long_first_capture_cannot_starve_short_semantic_match():
    class Embed:
        is_dense = True

        def embed_query(self, _):
            return [1.0, 0.0]

        def embed_documents(self, texts):
            assert len(texts) <= 256
            return [[1.0, 0.0] if "woodwind" in text else [0.0, 1.0] for text in texts]

    rows = [_row(i, f"User: piano scales on day {i}.", "long") for i in range(285)]
    rows.append(_row("flute", "User: I chose a woodwind.", "short"))
    hits = rank_session_passages("List all piano and flute lessons.", rows, 2,
                                 conversations_only=False, embedder=Embed())
    assert {h.origin for h in hits} == {"long", "short"}


def test_budget_preserves_multiple_first_hand_turns_and_original_ids_without_mutation():
    from memplex.models import SearchResult
    from memplex.query_pipeline import QueryPipeline

    reports = ["User: I repaired 2 kayaks.", "Human: I repaired 6 kayaks."]
    bodies = [f"Assistant: {'suggestions ' * 54}\n{r}\nAssistant: Great!" for r in reports]
    rows = [SearchResult(str(i), "", "", 0.8, s) for i, s in enumerate(bodies)]
    kept, used, truncated = QueryPipeline._apply_token_budget(
        rows, 35, None, query="How many kayaks did I repair?", session_ids={"0", "1"},
    )
    assert truncated and used <= 35
    assert [r.func_id for r in kept] == ["0", "1"]
    assert [r.summary for r in kept] == reports
    assert [r.summary for r in rows] == bodies
    assert sum(r.token_estimate for r in kept) == used


def test_budget_keeps_report_context_when_it_fits_or_the_answer_is_from_assistant():
    from memplex.models import SearchResult
    from memplex.query_pipeline import QueryPipeline

    rows = [SearchResult(str(i), "", "", 0.8, f"User: Kayaks?\nAssistant: {i} kayaks.") for i in range(3)]
    kept, _, truncated = QueryPipeline._apply_token_budget(
        rows, 100, None, query="How many kayaks did I repair?", session_ids={"0", "1", "2"},
    )
    assert not truncated and [r.summary for r in kept] == [r.summary for r in rows]
    kept, _, _ = QueryPipeline._apply_token_budget(
        rows, 12, None, query="How many kayaks did you recommend?", session_ids={"0", "1", "2"},
    )
    assert [r.summary for r in kept] == [rows[0].summary]


@pytest.mark.parametrize(("question", "left", "right"), [
    ("How many children do I have?", "I have one daughter.", "My son started school yesterday."),
    ("Who are my grandparents?", "My grandfather is Karl.", "My grandmother is Lin."),
    ("How many siblings do I have?", "I have a brother.", "My two sisters live nearby."),
    ("我有几个孩子？", "我儿子住在大连。", "我女儿在学跳舞。"),
    ("How old was I when Jo retired?", "I'm 45.", "Jo retired in July 2022."),
    ("What is the age difference between my cousins?", "Zoe turned 21.", "Last week was Eli's 30th birthday."),
])
def test_related_personal_reports_surface_without_inventing_evidence(question, left, right):
    rows = [_row("left", "User: " + left, "l"), _row("right", "User: " + right, "r")]
    hits = rank_session_passages(question, rows, 2, conversations_only=False)
    assert {r.summary for r in hits} == {row["raw_text"] for row in rows}


def test_facet_hints_do_not_turn_software_or_measurements_into_family_or_age():
    rows = [_row("work", "User: I maintain the process tree's child nodes.", "code"),
            _row("personal", "User: My daughter visits every summer.", "home")]
    hits = rank_session_passages("Are the children of this directory sorted?", rows, 2, conversations_only=False)
    assert not any(hit.func_id == "personal" for hit in hits)
    rows = [_row("width", "User: I'm 30 inches from the camera.", "width"),
            _row("party", "User: My last birthday party was great.", "birthday")]
    hits = rank_session_passages("What is my age?", rows, 2, conversations_only=False)
    assert not any(hit.func_id == "width" for hit in hits)


def test_followup_about_a_previous_answer_can_reach_a_later_section_with_its_own_id():
    rows = [
        _row("ask", "User: Please recommend a light travel telescope for the atlas project."),
        _row("early", "Assistant: For the atlas project I recommended a compact telescope."),
        _row("later", "Assistant: The travel telescope for the atlas project weighed just 510 grams."),
        _row("other", "User: Compare the telescope cases.\nAssistant: A case is useful.", "other"),
    ]
    hits = rank_session_passages(
        "Can you remind me what you recommended for the travel telescope in our previous chat?",
        rows, 3, conversations_only=True,
    )
    assert len(hits) <= 3
    assert {"early", "later", "other"} == {hit.func_id for hit in hits}
    assert all(any(r["id"] == h.func_id and r["raw_text"] == h.summary for r in rows) for h in hits)
    personal = rank_session_passages("Which telescope did I choose?", rows, 4, conversations_only=True)
    assert len(personal) == 2


def test_previous_answer_is_not_trimmed_to_the_request_by_a_first_person_preface():
    from memplex.models import SearchResult
    from memplex.retrieval.session_evidence import fit_session_reports

    items = [
        SearchResult(func_id=str(i), name="", domain="", relevance_score=1.0,
                     summary="User: Tell me about Kayak.\nAssistant: Paddle. " + "Details. " * 30)
        for i in range(2)
    ]
    fitted, _ = fit_session_reports(items, {"0", "1"}, "I recall you mentioned Kayak. What was your answer?", 85)
    assert fitted == items
