"""CoreEngine -- pure computation layer for SourceDocument -> ExtractedData.

Zero-dependency on Agent platforms.  Input and output are data structures only.
All I/O (storage, network) is handled by callers (MemplexService).

Usage::

    from memplex.core import CoreEngine

    engine = CoreEngine()
    extracted = engine.extract(source)
    for func in extracted.functions:
        print(func.name)
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import UTC, datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from memplex.core.associator.domain_classifier import DomainClassifier
from memplex.core.associator.entity_aligner import EntityAligner
from memplex.core.associator.ref_linker import RefLinker
from memplex.core.associator.term_mapper import TermMapper
from memplex.core.extractors.docx import DOCXExtractor
from memplex.core.extractors.image import ImageExtractor
from memplex.core.extractors.markdown import MarkdownExtractor
from memplex.core.extractors.pdf import PDFExtractor
from memplex.core.extractors.vision_mapper import VisionMapper
from memplex.core.handlers.clipboard import ClipboardHandler
from memplex.core.handlers.file_handler import FileHandler
from memplex.core.handlers.url_handler import URLHandler
from memplex.intent import detect_memory_type
from memplex.models import (
    ExtractedData,
    Fact,
    Function,
    GraphData,
    Preference,
    SourceDocument,
)
from memplex.models.paragraph import (
    Paragraph,
    ParagraphCollection,
    persisted_paragraph_id,
)
from memplex.processing.function_builder import (
    build_functions_from_paragraphs as _build_functions_from_paragraphs,
)
from memplex.processing.function_builder import normalize_name
from memplex.processing.graph_builder import GraphBuilder, build_edges_rule_based
from memplex.processing.merger.confidence_calculator import ConfidenceCalculator
from memplex.processing.merger.conflict_resolver import ConflictResolver
from memplex.processing.trajectory_extractor import (
    extract_trajectory_memories,
    is_trajectory_text,
)
from memplex.temporal import extract_canonical_state_slot

if TYPE_CHECKING:
    from memplex.storage.base import MemoryStore

logger = logging.getLogger(__name__)

_normalize_name = normalize_name


# ── Helpers ──────────────────────────────────────────────────────────
# ``_detect_memory_type`` previously lived here but had zero callers; the
# live classifier is ``memplex.intent.detect_memory_type``.
# ``_normalize_name`` and ``_build_functions_from_paragraphs`` are now
# imported from ``memplex.processing.function_builder`` (see imports above)
# and re-bound here under underscored names so existing callers
# (``tests/test_core_engine.py`` imports ``_normalize_name``) keep working.


# ── CoreEngine ───────────────────────────────────────────────────────


class CoreEngine:
    """Pure computation engine: ``SourceDocument`` -> ``ExtractedData``.

    Orchestrates the full extraction pipeline:

    1. **Handler** -- acquire raw content from source type
    2. **Extractor** -- content -> L1 Paragraphs
    3. **Vision/image** -- map pre-extracted vision data to Functions
    4. **Paragraph -> Function** -- with multi-value ``FieldValue`` fields
    5. **DomainClassifier** -- assign domain
    6. **RefLinker** -- resolve cross-references
    7. **ConflictResolver** -- detect conflicts (before dedup so that
       same-name Functions with differing conditions are flagged with
       ``needs_review`` instead of being silently merged)
    8. **EntityAligner** -- deduplicate/merge (conflicted Functions are
       kept separate)
    9. **ConfidenceCalculator** -- compute confidence
    10. **GraphBuilder** -- build relationship edges

    Parameters
    ----------
    store:
        Optional :class:`MemoryStore`.  Required only when
        :meth:`extract` needs to look up existing Functions for
        graph-edge detection.  Pass ``None`` for stateless usage
        (graph edges will be built from the batch only).
    """

    def __init__(self, store: MemoryStore | None = None) -> None:
        # ── Extractors ──────────────────────────────────────────────
        self.markdown_extractor = MarkdownExtractor()
        self.image_extractor = ImageExtractor()
        self.pdf_extractor = PDFExtractor()
        self.docx_extractor = DOCXExtractor()
        self.vision_mapper = VisionMapper()

        # ── Handlers ────────────────────────────────────────────────
        self.file_handler = FileHandler()
        self.url_handler = URLHandler()
        self.clipboard_handler = ClipboardHandler()

        # ── Associators ─────────────────────────────────────────────
        self.term_mapper = TermMapper()
        self.ref_linker = RefLinker()
        self.entity_aligner = EntityAligner()
        self.domain_classifier = DomainClassifier()

        # ── Merge layer ─────────────────────────────────────────────
        self.conflict_resolver = ConflictResolver()
        self.confidence_calculator = ConfidenceCalculator()

        # ── Graph builder (optional store) ──────────────────────────
        self._store = store
        # Reused across builds: the builder's corpus caches are guarded by
        # the store's pair fingerprint, so a published new pair refreshes
        # them while unchanged corpora cost one list fetch per process.
        self._graph_builder: GraphBuilder | None = None

    # ════════════════════════════════════════════════════════════════
    #  Public API
    # ════════════════════════════════════════════════════════════════

    def extract(self, source: SourceDocument) -> ExtractedData:
        """Main extraction pipeline.

        Parameters
        ----------
        source:
            The source document to process.

        Returns
        -------
        ExtractedData
            Extracted Functions and graph edges.
        """
        # Step 1: Acquire content via handler
        text, extracted_images, source_hint = self._acquire_content(source)

        # Step 2: Extract L1 Paragraphs
        paragraphs = self._extract_paragraphs(text, source_hint)

        # Step 3: Handle vision / image extracted data
        vision_functions = []
        if source.vision:
            vision_functions = self.vision_mapper.vision_to_functions(
                source.vision,
                source_id=source.type,
            )

        # Also process extracted images (direct image sources or PDF images)
        image_functions = self._extract_image_functions(extracted_images, source)

        # Step 4: Paragraphs -> memory nodes.  Structured agent trajectories
        # route through the tri-modal trajectory extractor (Procedure /
        # Error-Gotcha / Env State) while preserving raw paragraphs for
        # verbatim recall.  Regular prose routes by paragraph intent.
        facts: list[Fact] = []
        preferences: list[Preference] = []
        functions: list[Function] = []
        if is_trajectory_text(text):
            for para in paragraphs.paragraphs:
                para.is_trajectory = True
            traj_extracted = extract_trajectory_memories(
                text,
                source,
                paragraphs.paragraphs,
                vision=source.vision,
                image_extractor=self.image_extractor,
            )
            functions.extend(traj_extracted.functions)
            facts.extend(traj_extracted.facts)
        if not functions and not facts:
            func_paragraphs = ParagraphCollection()
            for para in paragraphs.paragraphs:
                intent = detect_memory_type(para.raw_text or "")
                if intent == "fact":
                    facts.append(self._build_fact_from_paragraph(para, source))
                elif intent == "preference":
                    preferences.append(self._build_preference_from_paragraph(para, source))
                else:
                    func_paragraphs.add(para)
            functions = _build_functions_from_paragraphs(func_paragraphs, source)

        # Step 4b: Stamp write-time canonical state_slot on non-trajectory prose nodes
        # so implicit state evolution (Stale B1) pairs updates deterministically.
        if not is_trajectory_text(text):
            self._stamp_state_slots(functions, facts, preferences)

        # Merge vision/image functions
        if source_hint == "image" and source.source_path:
            for fn in (*vision_functions, *image_functions, *functions):
                if not fn.namespace.get("screenshot_refs"):
                    fn.namespace["screenshot_refs"] = str(source.source_path)
        functions.extend(vision_functions)
        functions.extend(image_functions)

        if not functions and not facts and not preferences:
            return ExtractedData(
                functions=[],
                graph=GraphData(nodes=[], edges=[]),
                delta=False,
                paragraphs=paragraphs.paragraphs,
            )

        # Step 5: DomainClassifier (preserve explicit structured domains such as
        # trajectory procedure / error-gotcha nodes).
        for func in functions:
            if not func.domain:
                func.domain = self.domain_classifier.classify(func)

        # Step 6: RefLinker -- extract cross-references from raw text
        if text:
            refs = self.ref_linker.extract_references(text)
            for func in functions:
                # Each Function gets its own copy -- assigning the same list
                # object would make later per-function mutations leak across
                # all Functions.
                func.cross_references = list(refs)

        # Step 7: ConflictResolver -- detect conflicts BEFORE dedup so that
        # same-name Functions with differing conditions are flagged instead
        # of being silently merged by the EntityAligner (v3.2 §1.6: all
        # conflicting values are preserved and marked needs_review).
        conflicted_ids = self._flag_conflicts(functions)

        # Step 8: EntityAligner -- deduplicate/merge (conflicted Functions
        # are excluded from merging so both values survive for review).
        functions = self._deduplicate_functions(functions, skip_ids=conflicted_ids)

        # Step 9: ConfidenceCalculator -- compute confidence for each function
        for func in functions:
            if func.confidence == 1.0:
                func.confidence = self._calculate_function_confidence(func, paragraphs, source_hint)

        # Step 10: GraphBuilder -- build edges
        graph = self._build_graph(functions)

        return ExtractedData(
            functions=functions,
            graph=graph,
            delta=False,
            facts=facts,
            preferences=preferences,
            paragraphs=paragraphs.paragraphs,
        )

    def extract_batch(self, sources: list[SourceDocument]) -> ExtractedData:
        """Batch extraction: process multiple sources and merge results.

        Parameters
        ----------
        sources:
            List of source documents to process.

        Returns
        -------
        ExtractedData
            Merged extraction results from all sources.
        """
        all_functions: list[Function] = []
        all_facts: list[Fact] = []
        all_preferences: list[Preference] = []

        for source in sources:
            extracted = self.extract(source)
            all_functions.extend(extracted.functions)
            all_facts.extend(extracted.facts)
            all_preferences.extend(extracted.preferences)

        # Detect cross-source conflicts before the batch-level dedup,
        # otherwise same-name Functions from different sources would be
        # silently merged (same reasoning as in ``extract``).
        conflicted_ids = self._flag_conflicts(all_functions)

        # Deduplicate across batch
        all_functions = self._deduplicate_functions(all_functions, skip_ids=conflicted_ids)

        # Rebuild graph with deduped functions
        graph = self._build_graph(all_functions)

        return ExtractedData(
            functions=all_functions,
            graph=graph,
            delta=False,
            facts=all_facts,
            preferences=all_preferences,
        )

    # ════════════════════════════════════════════════════════════════
    #  Internal: content acquisition
    # ════════════════════════════════════════════════════════════════

    @staticmethod
    def _stamp_state_slots(
        functions: list[Function],
        facts: list[Fact],
        preferences: list[Preference],
    ) -> None:
        """Annotate prose nodes with a canonical single-valued ``state_slot`` when clear."""
        for fn in functions:
            if fn.namespace.get("state_slot") or fn.namespace.get("env_slot"):
                continue
            body = " ".join(
                p
                for p in (
                    fn.name,
                    *(fv.desc for fv in fn.trigger if fv.status == "active"),
                    *(fv.desc for fv in fn.action if fv.status == "active"),
                )
                if p
            )
            slot = extract_canonical_state_slot(body)
            if slot:
                fn.namespace["state_slot"] = slot
        for fact in facts:
            if fact.namespace.get("state_slot") or fact.namespace.get("env_slot"):
                continue
            body = " ".join(p for p in (fact.name, fact.subject, fact.predicate, fact.object_) if p)
            slot = extract_canonical_state_slot(body, subject=fact.subject, predicate=fact.predicate)
            if slot:
                fact.namespace["state_slot"] = slot
        for pref in preferences:
            if pref.namespace.get("state_slot") or pref.namespace.get("env_slot"):
                continue
            body = " ".join(p for p in (pref.name, pref.aspect, pref.preference) if p)
            slot = extract_canonical_state_slot(body, aspect=pref.aspect)
            if slot:
                pref.namespace["state_slot"] = slot

    def _extract_image_functions(
        self, extracted_images: list[Any], source: SourceDocument
    ) -> list[Function]:
        """Map pre-extracted vision dicts or PDF image paths into Functions."""
        image_functions: list[Function] = []
        for img_info in extracted_images:
            pre_vision = img_info.get("vision")
            if isinstance(pre_vision, dict) and pre_vision:
                image_functions.extend(
                    self.vision_mapper.vision_to_functions(
                        pre_vision,
                        source_id=str(img_info.get("source_id") or source.type or "image"),
                    )
                )
                continue
            img_path = img_info.get("path")
            if not img_path:
                continue
            full = self.image_extractor.extract_full(img_path)
            if full and full.get("vision"):
                image_functions.extend(
                    self.vision_mapper.vision_to_functions(
                        full["vision"],
                        source_id=f"pdf_img_{img_info.get('page', 0)}_{img_info.get('index', 0)}",
                    )
                )
            if img_info.get("_tmp"):
                try:
                    import os

                    os.unlink(img_path)
                except OSError:
                    pass
        return image_functions

    def _extract_pdf_content(
        self, content: str, extracted_images: list[Any]
    ) -> str:
        pdf_full = self.pdf_extractor.extract_full(content)
        if pdf_full is None:
            return ""
        text = "\n\n".join(pdf_full.get("pages", []))
        for page_images in pdf_full.get("images", []):
            for img in page_images:
                if img.get("path"):
                    img["_tmp"] = True
                    extracted_images.append(img)
        return text

    def _acquire_content(self, source: SourceDocument) -> tuple[str, list[Any], str]:
        """Route source to the correct handler and return normalized content.

        Returns
        -------
        tuple of (text, extracted_images, source_hint)
            text: str -- the textual content to process
            extracted_images: list -- image dicts extracted from PDF etc.
            source_hint: str -- hint for confidence calculation
        """
        source_type = source.type
        extracted_images: list[Any] = []

        # Text / clipboard content
        if source_type in ("text", "clipboard"):
            text = source.content or ""
            # Use ClipboardHandler to detect subtype
            if source_type == "clipboard":
                parsed = self.clipboard_handler.parse(text)
                if parsed:
                    source_hint = parsed[0][0]  # "markdown" or "text"
                else:
                    source_hint = "text"
            else:
                source_hint = "text"
            return text, extracted_images, source_hint

        # File content
        if source_type == "file" and source.source_path:
            result = self.file_handler.read(source.source_path)
            if result is None:
                return "", extracted_images, "text"

            content_type, content = result

            if content_type == "image":
                # Process image: OCR + vision
                full = self.image_extractor.extract_full(content, vision_result=source.vision)
                if full.get("vision") and not source.vision:
                    extracted_images.append(
                        {"vision": full["vision"], "source_id": "file_image"}
                    )
                combined_text = full.get("combined_text", "")
                return combined_text, extracted_images, "image"

            if content_type == "pdf":
                text = self._extract_pdf_content(content, extracted_images)
                return text, extracted_images, "pdf"

            if content_type == "docx":
                docx_text = self.docx_extractor.extract(content)
                return docx_text or "", extracted_images, "docx"

            # markdown / text
            return content, extracted_images, content_type

        # URL content
        if source_type == "url" and source.url:
            result = self.url_handler.fetch(source.url)
            if result is None:
                return "", extracted_images, "url"

            content_type, content = result

            if content_type == "image":
                full = self.image_extractor.extract_full(content, vision_result=source.vision)
                if full.get("vision") and not source.vision:
                    extracted_images.append(
                        {"vision": full["vision"], "source_id": "url_image"}
                    )
                combined_text = full.get("combined_text", "")
                # Cleanup temp file
                self.url_handler.cleanup_temp_file(content)
                return combined_text, extracted_images, "image"

            if content_type == "pdf":
                text = self._extract_pdf_content(content, extracted_images)
                self.url_handler.cleanup_temp_file(content)
                return text, extracted_images, "pdf"

            # text / markdown / html
            return content, extracted_images, content_type

        # Fallback: use source.content directly
        return source.content or "", extracted_images, "text"

    # ════════════════════════════════════════════════════════════════
    #  Internal: extraction pipeline steps
    # ════════════════════════════════════════════════════════════════

    def _extract_paragraphs(self, text: str, source_hint: str) -> ParagraphCollection:
        """Route content to the correct extractor and return L1 Paragraphs."""
        if not text or not text.strip():
            return ParagraphCollection()

        # All text goes through MarkdownExtractor (handles plain text too)
        return self.markdown_extractor.extract(text, source=source_hint)

    # ── Fact / Preference builders (intent-routed paragraphs) ──────

    @staticmethod
    def _build_fact_from_paragraph(para: Paragraph, source: SourceDocument) -> Fact:
        """Build a Fact node from a fact-intent paragraph.

        Subject/predicate/object are split on the first copula
        (``" is "`` / ``" are "`` / ``"是"`` etc.).  When no copula is
        present the paragraph text becomes the object under the generic
        predicate ``"states"``.
        """
        raw = (para.raw_text or "").strip()
        first_sentence = re.split(r"[。.!?！？\n]", raw, maxsplit=1)[0].strip() or raw
        remainder = raw[len(first_sentence) :].lstrip("。.!?！？ \n\t")
        subject, predicate, obj = "", "states", first_sentence
        for copula in (" is ", " are ", " means ", "是", "指的是", "定义为", "意味着"):
            if copula in first_sentence:
                head, _, tail = first_sentence.partition(copula)
                subject, predicate, obj = head.strip(), copula.strip(), tail.strip()
                break
        if remainder:
            obj = f"{obj}. {remainder}" if obj else remainder
        content_hash = hashlib.sha256(raw.encode()).hexdigest()
        name = para.section if para.section else raw[:50]
        now = datetime.now(UTC).isoformat()
        return Fact(
            id=f"fact_{content_hash[:16]}",
            name=name,
            subject=subject or name,
            predicate=predicate,
            object_=obj,
            source_paragraphs=[
                persisted_paragraph_id(source.type, para.id, para.raw_text or "")
            ],
            source_type=source.source_type,
            content_hash=content_hash,
            created_at=now,
            updated_at=now,
        )

    @staticmethod
    def _build_preference_from_paragraph(para: Paragraph, source: SourceDocument) -> Preference:
        """Build a Preference node from a preference-intent paragraph."""
        raw = (para.raw_text or "").strip()
        content_hash = hashlib.sha256(raw.encode()).hexdigest()
        name = para.section if para.section else raw[:50]
        now = datetime.now(UTC).isoformat()
        return Preference(
            id=f"pref_{content_hash[:16]}",
            name=name,
            aspect=name,
            preference=raw,
            source_paragraphs=[
                persisted_paragraph_id(source.type, para.id, para.raw_text or "")
            ],
            source_type=source.source_type,
            content_hash=content_hash,
            created_at=now,
            updated_at=now,
        )

    def _flag_conflicts(self, functions: list[Function]) -> set:
        """Detect conflicts and mark involved Functions ``needs_review``.

        Returns the set of Function ids involved in a human-reviewable
        conflict so the dedup step can keep them separate.
        """
        conflicted_ids: set = set()
        conflicts = self.conflict_resolver.detect_conflicts(functions)
        for conflict in conflicts:
            if conflict.needs_human:
                for val in conflict.values:
                    target_id = val.get("source", "")
                    for func in functions:
                        if (
                            func.id == target_id
                            or func.source_paragraphs
                            and target_id in func.source_paragraphs
                        ):
                            func.needs_review = True
                            conflicted_ids.add(func.id)
        return conflicted_ids

    def _deduplicate_functions(
        self, functions: list[Function], skip_ids: set | None = None
    ) -> list[Function]:
        """Coalesce repeated content before aligning distinct Function IDs.

        A reviewable conflict keeps distinct IDs separate. Repeated
        occurrences of either conflicting value still share one graph node.
        """
        by_id: dict[str, list[Function]] = {}
        for func in functions:
            by_id.setdefault(func.id, []).append(func)
        functions = [self._coalesce_function_id(group) for group in by_id.values()]
        skip_ids = skip_ids or set()
        candidates = [f for f in functions if f.id not in skip_ids]
        if len(candidates) <= 1:
            return functions

        # Build entity dicts for EntityAligner
        entity_dicts = [
            {"id": f.id, "name": f.name, "name_normalized": f.name_normalized}
            for f in candidates
        ]

        merge_groups = self.entity_aligner.find_merge_candidates(entity_dicts, threshold=0.9)

        if not merge_groups:
            return functions

        # Build merge map
        merge_map: dict = {}  # canonical_id -> list of Function
        func_by_id: dict = {f.id: f for f in candidates}
        merged_ids: set = set()

        for group in merge_groups:
            # Use first entity as canonical
            canonical_id = group[0]["id"]
            for member in group:
                member_id = member["id"]
                merge_map.setdefault(canonical_id, []).append(func_by_id[member_id])
                if member_id != canonical_id:
                    merged_ids.add(member_id)

        # Merge fields for grouped functions
        result: list[Function] = []
        for func in functions:
            if func.id in merged_ids:
                continue
            if func.id in merge_map:
                merged = self._merge_function_fields(merge_map[func.id])
                result.append(merged)
            else:
                result.append(func)

        return result

    def _coalesce_function_id(self, group: list[Function]) -> Function:
        first = group[0]
        if len(group) == 1:
            return first
        # The physical ID uses a short digest. Only the full content hash
        # can establish that these are occurrences of the same text.
        if not first.content_hash or any(node.content_hash != first.content_hash for node in group):
            raise ValueError(f"Duplicate Function ID with unverified content: {first.id}")
        return self._merge_function_fields(group)

    def _merge_function_fields(self, functions: list[Function]) -> Function:
        """Merge FieldValues from multiple Functions into one."""
        if not functions:
            raise ValueError("Cannot merge empty function list")
        canonical = functions[0]

        for role in ("trigger", "condition", "action", "benefit"):
            values = getattr(canonical, role)
            by_desc = {value.desc: value for value in values}
            for other in functions[1:]:
                for fv in getattr(other, role):
                    if fv.desc in by_desc:
                        existing = by_desc[fv.desc]
                        existing.sources = list(dict.fromkeys([*existing.sources, *fv.sources]))
                    else:
                        values.append(fv)
                        by_desc[fv.desc] = fv

        canonical.source_paragraphs = list(dict.fromkeys(
            paragraph for member in functions for paragraph in member.source_paragraphs
        ))
        canonical.needs_review = any(member.needs_review for member in functions)
        return canonical

    def _calculate_function_confidence(
        self,
        func: Function,
        paragraphs: ParagraphCollection,
        source_hint: str,
    ) -> float:
        """Calculate confidence for a Function using ConfidenceCalculator."""
        # Find matching paragraph
        matching_para = None
        for para in paragraphs.paragraphs:
            if para.id in func.source_paragraphs:
                matching_para = para
                break

        if matching_para:
            return self.confidence_calculator.calculate_paragraph_confidence(
                matching_para, source_hint
            )

        # Fallback: use source-based base confidence
        return self.confidence_calculator._get_base_confidence(source_hint)

    def _build_graph(self, functions: list[Function]) -> GraphData:
        """Build relationship edges between Functions using GraphBuilder."""
        edges = []

        if self._store is not None:
            # Use store-aware GraphBuilder; reused across builds because its
            # corpus caches self-invalidate on the store's pair fingerprint.
            try:
                if self._graph_builder is None or self._graph_builder._store is not self._store:
                    self._graph_builder = GraphBuilder(store=self._store)
                edges = self._graph_builder.build_from_batch(functions)
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.warning("GraphBuilder failed: %s", exc)
                edges = build_edges_rule_based(functions)
        else:
            # Stateless: use rule-based edge detection
            edges = build_edges_rule_based(functions)

        return GraphData(nodes=functions, edges=edges)
