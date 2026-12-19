"""Strict Zero-Shot (K_prompt_shots = 0) guideline schema and JSON projection for LegalNER-Zero v2."""

from __future__ import annotations

import json
import re

FORBIDDEN_DEMO_MARKERS = (
    "Example:",
    "Examples:",
    "Ví dụ",
    "Chẳng hạn",
    "→",
    "SEG_",
    "So_huu_tri_tue",
    "Bat_dong_san",
    "Thu_tuc_to_tung",
)
# Character offsets such as "[7,33)" only appear in annotated demonstrations.
_OFFSET_ANNOTATION_RE = re.compile(r"\[\d+\s*,\s*\d+\)")
# Document blocks carry the text to annotate, which may legitimately contain any of the markers above.
_DATA_BLOCK_RE = re.compile(r"<(HEADING|PREV_SENTENCE|TARGET_TEXT|NEXT_SENTENCE)>\n.*?\n</\1>", re.DOTALL)

# Pure rule specification distilled from Quy-tac-gan-nhan-v9.md with ZERO labeled sentence examples.
# Bare names/phrases below are the guideline's own term lists (Sections 1, 3, 4), not annotated sentences.
ZERO_SHOT_GUIDELINE_SPEC = {
    "CO_QUAN": {
        "definition": (
            "Tên riêng hoặc viết tắt xác định được của cơ quan nhà nước, tổ chức chính trị – xã hội – "
            "nghề nghiệp, tổ chức quốc tế, đơn vị sự nghiệp/trực thuộc cơ quan nhà nước có tên riêng, "
            "ngân hàng chính sách của Nhà nước, hoặc tên cấp cơ quan có từ loại kèm tên ngành viết hoa."
        ),
        "boundaries": (
            "Lấy cả cụm tên từ từ loại đến hết tên, kể cả dấu phẩy và 'và' thuộc cùng một tên; giữ cấp và địa danh. "
            "Tên đơn vị trực thuộc là MỘT span, không gán thêm cấp trên nằm trong tên. "
            "Chức danh đứng trước tên cơ quan (Bộ trưởng, Thứ trưởng, Thủ tướng, Phó Thủ tướng, Tổng cục trưởng, "
            "Cục trưởng, Vụ trưởng, Chánh Thanh tra, Chánh Văn phòng, Chánh án, Viện trưởng, Chủ tịch, Giám đốc, "
            "Người đứng đầu) KHÔNG làm mất thực thể: bỏ chữ chức danh nhưng VẪN GÁN tên cơ quan ngay sau nó; "
            "bỏ 'Các/những' đứng đầu và phần mô tả chức năng đi sau tên. "
            "BỎ 'Liên' trong 'Liên Bộ', bỏ quốc hiệu/khóa/kỳ họp đi sau tên (giữ 'Việt Nam' nếu thuộc tên chính thức). "
            "Nếu có 'X thuộc Y' mà X là tên riêng thì tách 2 span X và Y; nếu X là cụm chung thì chỉ lấy Y. "
            "Liệt kê có từ loại mới thì tách từng span; không có từ loại mới thì vẫn là một tên. "
            "Viết tắt dùng như tên tổ chức thì gán; tên đầy đủ kèm viết tắt là 2 span, bỏ dấu ngoặc và "
            "'sau đây gọi là'; mã trong số hiệu văn bản không gán. "
            "Cơ quan ban hành đứng sau 'của' là span riêng. "
            "Tên hệ thống cơ quan đứng riêng (Tòa án nhân dân, Viện kiểm sát nhân dân, Công đoàn) vẫn gán."
        ),
        "do_not_tag": (
            "KHÔNG gán doanh nghiệp, công ty, ngân hàng thương mại, tên người, chức danh đứng riêng không kèm "
            "tên cơ quan; "
            "KHÔNG gán cụm chung chỉ chức năng/loại không có tên riêng (cơ quan, cơ quan có thẩm quyền, "
            "Tòa án có thẩm quyền, cơ quan nhà nước, cơ quan thuế, cơ quan Thuế, tổ chức khác, Nhà nước, ủy ban, "
            "Trung ương, địa phương, Hải quan); "
            "KHÔNG gán từ loại đứng trơ trọi (Bộ, các bộ, cơ quan ngang Bộ, các cấp, các ngành, Tòa án, "
            "Tòa án nước ngoài); "
            "KHÔNG gán hội đồng lập theo vụ việc (Hội đồng Trọng tài) hay bộ phận nội bộ chương trình/dự án "
            "(Ban Chỉ đạo, Ban Thư ký, Chánh Văn phòng); "
            "KHÔNG gán 'Thanh tra Sở' đứng riêng không có chữ 'Chánh'; "
            "tên bị đứt do lỗi trích xuất (quốc hiệu, khẩu hiệu chen giữa tên) thì KHÔNG gán mảnh nào."
        ),
    },
    "VAN_BAN": {
        "definition": (
            "Dẫn chiếu tới MỘT văn bản xác định được ngay trong đoạn qua tên riêng hoặc số hiệu: Hiến pháp, "
            "Bộ luật, Luật, Pháp lệnh, Lệnh công bố, Nghị định, Nghị quyết, Quyết định, Chỉ thị, Thông tư, "
            "Thông tư liên tịch, Điều lệ có tên riêng, điều ước có tên riêng, hoặc dự thảo có tên/số hiệu xác định."
        ),
        "boundaries": (
            "Đi từ tên loại hoặc tên riêng đến hết số hiệu (bao gồm chữ 'số'/'số:' và toàn bộ mã ký hiệu). "
            "Nếu ĐÃ CÓ số hiệu thì BỎ ngày/tháng/năm đứng sau số hiệu. "
            "Nếu KHÔNG CÓ số hiệu thì GIỮ ngày hoặc năm ban hành viết liền ngay sau tên; bỏ ngày hiệu lực, "
            "ngày họp, năm chỉ giai đoạn và năm bị tách khỏi tên bởi cụm khác. "
            "Văn bản sửa đổi, bổ sung không có số hiệu riêng, kể cả sửa nhiều luật, là MỘT span liên tục, "
            "không tách từng luật con; nếu văn bản sửa đổi và văn bản được sửa đều có số hiệu thì là 2 span. "
            "BỎ chỉ mục 'Điều', 'khoản', 'điểm', 'Phụ lục' và bỏ chữ 'dự thảo' đứng trước. "
            "DỪNG trước 'của + cơ quan ban hành' và trước trích yếu ('về việc', 'quy định chi tiết', "
            "'hướng dẫn thi hành') trừ khi thuộc tên chính thức. "
            "Cơ quan nằm trong tên văn bản không tách thành CO_QUAN. "
            "Tên ngắn hoặc viết tắt chỉ đúng một văn bản thì gán; tên đầy đủ kèm viết tắt là 2 span, bỏ ngoặc; "
            "tên hoặc số hiệu được nhắc lại trong ngoặc sau 'sau đây viết tắt là' thì gán riêng phần nhắc lại. "
            "Số hiệu đứng một mình thì gán riêng mã."
        ),
        "do_not_tag": (
            "KHÔNG gán công văn, công điện (kể cả có số hiệu), báo cáo, thông báo, tờ trình, văn bằng bảo hộ, "
            "bản án, hồ sơ, mã vụ việc; "
            "KHÔNG gán dẫn chiếu chung hoặc hồi chỉ (Luật này, Nghị định này, Quy chế này, luật đó, "
            "Nghị định hướng dẫn, luật khác, pháp luật về đất đai, văn bản quy phạm pháp luật, "
            "Điều ước quốc tế, 'Điều 5' đứng riêng); "
            "KHÔNG gán tên loại không có số hiệu hay tên riêng (kể cả loại văn bản 'của' một chức danh) và "
            "danh mục không số hiệu, không tên riêng; "
            "KHÔNG gán tên của chính văn bản đang đọc: tiêu đề tự ghi danh, câu ban hành ở phần mở đầu "
            "(cơ quan trong câu vẫn gán), dòng 'Số: ...' ở đầu văn bản; vẫn gán văn bản KHÁC được dẫn "
            "trong tiêu đề đó."
        ),
    },
}

GOLLIE_SCHEMA_TEMPLATE = '''class CO_QUAN(Entity):
    """{co_quan_def}
    Boundary rules: {co_quan_bounds}
    DO_NOT_TAG: {co_quan_neg}
    """
    span: str

class VAN_BAN(Entity):
    """{van_ban_def}
    Boundary rules: {van_ban_bounds}
    DO_NOT_TAG: {van_ban_neg}
    """
    span: str'''

# Strict 1-to-1 literal English translation of ZERO_SHOT_GUIDELINE_SPEC (same rules, same scope,
# zero added concepts or label expansions) for controlled 2x2 factorial disentanglement in T58(4b).
ZERO_SHOT_GUIDELINE_SPEC_EN_LITERAL = {
    "CO_QUAN": {
        "definition": (
            "Proper name or identifiable abbreviation of a state agency, socio-political-professional "
            "organization, international organization, public service unit/subordinate unit of a state "
            "agency with a proper name, state policy bank, or agency-level name with a type noun plus "
            "capitalized sector name."
        ),
        "boundaries": (
            "Take the entire name phrase from the type noun to the end of the name, including commas and "
            "'and' belonging to the same name; keep administrative level and geographic place. "
            "A subordinate unit name is ONE span; do not separately tag a parent agency embedded inside the name. "
            "An official title preceding an agency name (Minister, Deputy Minister, Prime Minister, Deputy Prime Minister, "
            "Director General, Director, Department Head, Chief Inspector, Chief of Office, Chief Justice, Chief Prosecutor, "
            "Chairperson, Head) does NOT cancel the entity: drop the title words but STILL TAG the agency name immediately "
            "following it; drop leading 'The/all' plural quantifiers and trailing functional descriptions. "
            "DROP 'Joint' in 'Joint Ministry', drop trailing national motto/term/session numbers (keep country name if "
            "part of the official name). "
            "If 'X under Y' has X as a proper name, split into 2 spans X and Y; if X is a generic phrase, take only Y. "
            "In a list, split into separate spans when a new agency type noun appears; without a new type noun, keep as one name. "
            "Tag abbreviations used as organization names; full name with abbreviation are 2 spans, dropping parentheses and "
            "'hereinafter referred to as'; do not tag codes inside document numbers. "
            "An issuing agency after 'of' is a separate span. "
            "Standalone agency-system names (People's Court, People's Procuracy, Trade Union) are still tagged."
        ),
        "do_not_tag": (
            "DO NOT tag enterprises, companies, commercial banks, personal names, or standalone official titles "
            "without an agency name; "
            "DO NOT tag generic functional/type phrases without a proper name (agency, competent agency, "
            "competent court, state agency, tax agency, other organization, the State, committee, "
            "central level, local level, customs); "
            "DO NOT tag bare type nouns (Ministry, ministries, ministerial-level agencies, levels, sectors, Court, "
            "foreign court); "
            "DO NOT tag ad-hoc case councils (Arbitration Council) or internal program/project units "
            "(Steering Committee, Secretariat, Chief of Office); "
            "DO NOT tag standalone 'Department Inspectorate' without 'Chief'; "
            "if a name is broken by extraction errors (national header or motto inserted mid-name), tag NO fragment."
        ),
    },
    "VAN_BAN": {
        "definition": (
            "Reference to ONE document identifiable directly in the segment by proper name or document code: "
            "Constitution, Code, Law, Ordinance, Promulgation Order, Decree, Resolution, Decision, Directive, "
            "Circular, Joint Circular, named Charter/Statute, named treaty, or draft with a specific name/code."
        ),
        "boundaries": (
            "Span from the document type or proper name to the end of the document code (including 'No.'/'No.:' "
            "and the full code). "
            "If a document code IS PRESENT, DROP any date/month/year after the code. "
            "If NO document code is present, KEEP the enactment date or year written immediately after the name; "
            "drop effective dates, meeting dates, period years, and years separated from the name by another phrase. "
            "An amending/supplementing document without its own code, even amending multiple laws, is ONE continuous span, "
            "without splitting sub-laws; if both the amending document and amended document have codes, tag as 2 spans. "
            "DROP clause indices ('Article', 'clause', 'point', 'Appendix') and drop leading 'draft'. "
            "STOP before 'of + issuing agency' and before subject summaries ('on', 'detailing', 'guiding implementation') "
            "unless part of the official title. "
            "Do not split an agency embedded inside a document title into CO_QUAN. "
            "Tag short names or abbreviations referring to one specific document; full name with abbreviation are 2 spans, "
            "dropping parentheses; if a name or code is repeated in parentheses after 'hereinafter abbreviated as', tag "
            "the repeated part separately. "
            "Tag a standalone document code as its code."
        ),
        "do_not_tag": (
            "DO NOT tag official letters, official dispatches (even with codes), reports, notices, submissions, "
            "protection certificates, court judgments, dossiers, or case numbers; "
            "DO NOT tag generic or anaphoric references (this Law, this Decree, this Regulation, that law, "
            "guiding Decree, other laws, land law in general, legal normative documents, international treaties in general, "
            "standalone 'Article 5'); "
            "DO NOT tag bare document types without a code or proper name (including a document type 'of' an official title) "
            "or unnumbered unnamed lists; "
            "DO NOT tag the self-name of the document currently being read: self-identifying title, promulgation clause in "
            "the preamble (still tag the agency in that clause), or 'No.: ...' header line; still tag OTHER documents cited "
            "inside that title."
        ),
    },
}


def verify_zero_shot_purity(messages: list[dict[str, str]]) -> None:
    """Ensure prompts contain ZERO labeled sentence demonstrations (strict K_prompt_shots = 0).

    Demonstrations would be extra turns or example text in the instructions, so only those are
    scanned; the document blocks holding the text to annotate are skipped.
    """
    roles = [msg.get("role") for msg in messages]
    if "assistant" in roles or roles.count("user") > 1:
        raise ValueError(f"Zero-shot purity violation: demonstration turns in prompt (roles {roles})")
    joined = "\n".join(
        _DATA_BLOCK_RE.sub("", msg.get("content", "")) if msg.get("role") == "user" else msg.get("content", "")
        for msg in messages
    )
    for marker in FORBIDDEN_DEMO_MARKERS:
        if marker in joined:
            raise ValueError(f"Zero-shot purity violation: forbidden demonstration marker {marker!r} in prompt")
    if _OFFSET_ANNOTATION_RE.search(joined):
        raise ValueError("Zero-shot purity violation: offset annotation in prompt")


def build_teacher_zero_shot_messages(vi_text: str, heading: str = "") -> list[dict[str, str]]:
    """Build strict 0-shot messages for View 1 Teacher (Qwen2.5-7B-Instruct)."""
    system_prompt = (
        "Bạn là chuyên gia trích xuất thực thể pháp lý tiếng Việt theo đúng quy tắc chuẩn.\n"
        "NHIỆM VỤ: Chỉ trích xuất các thực thể xuất hiện NGUYÊN VĂN bên trong <TARGET_TEXT> thuộc 2 nhãn:\n"
        f"1) CO_QUAN: {ZERO_SHOT_GUIDELINE_SPEC['CO_QUAN']['definition']}\n"
        f"   - Ranh giới: {ZERO_SHOT_GUIDELINE_SPEC['CO_QUAN']['boundaries']}\n"
        f"   - Loại trừ: {ZERO_SHOT_GUIDELINE_SPEC['CO_QUAN']['do_not_tag']}\n"
        f"2) VAN_BAN: {ZERO_SHOT_GUIDELINE_SPEC['VAN_BAN']['definition']}\n"
        f"   - Ranh giới: {ZERO_SHOT_GUIDELINE_SPEC['VAN_BAN']['boundaries']}\n"
        f"   - Loại trừ: {ZERO_SHOT_GUIDELINE_SPEC['VAN_BAN']['do_not_tag']}\n\n"
        "CÁCH LÀM: Đọc toàn bộ <TARGET_TEXT> từ đầu đến cuối và liệt kê MỌI thực thể, kể cả tên xuất hiện "
        "nhiều lần, tên nằm trong câu giao trách nhiệm, câu căn cứ hoặc danh sách dài. Các mục Loại trừ chỉ "
        "áp dụng đúng những trường hợp đã nêu; không bỏ sót tên cơ quan hay văn bản xác định được.\n\n"
        "RÀNG BUỘC ĐẦU RA:\n"
        "- Trả về DUY NHẤT một đối tượng JSON hợp lệ dạng:\n"
        '  {"entities": [{"text": "<cụm nguyên văn trong TARGET_TEXT>", "label": "CO_QUAN|VAN_BAN", "en_gloss": "<tên tiếng Anh tương ứng ngắn gọn>"}]}\n'
        "- Không giải thích thêm. Nếu không có thực thể hợp lệ, trả về {\"entities\": []}.\n"
        "- Không trích xuất thực thể chỉ nằm trong <HEADING>."
    )
    heading_block = f"<HEADING>\n{heading.strip()}\n</HEADING>\n\n" if heading.strip() else ""
    user_prompt = f"{heading_block}<TARGET_TEXT>\n{vi_text}\n</TARGET_TEXT>"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    verify_zero_shot_purity(messages)
    return messages


def build_gollie_zero_shot_messages(
    vi_text: str,
    heading: str = "",
    before: str = "",
    after: str = "",
    *,
    prompt_lang: str = "vi",
) -> list[dict[str, str]]:
    """Build strict 0-shot GoLLIE-style guideline-conditioned messages for LegalGoLLIE-Zero.

    `prompt_lang="vi"` uses the locked Vietnamese guideline spec; `prompt_lang="en_literal"` uses
    the exact same GoLLIE Python schema, system wrapper, and XML tags with a strict 1-to-1 literal
    English translation of the guideline spec (for controlled factorial analysis in T58).
    """
    if prompt_lang == "vi":
        spec = ZERO_SHOT_GUIDELINE_SPEC
    elif prompt_lang == "en_literal":
        spec = ZERO_SHOT_GUIDELINE_SPEC_EN_LITERAL
    else:
        raise ValueError(f"Unsupported prompt_lang {prompt_lang!r}; expected 'vi' or 'en_literal'")
    schema_block = GOLLIE_SCHEMA_TEMPLATE.format(
        co_quan_def=spec["CO_QUAN"]["definition"],
        co_quan_bounds=spec["CO_QUAN"]["boundaries"],
        co_quan_neg=spec["CO_QUAN"]["do_not_tag"],
        van_ban_def=spec["VAN_BAN"]["definition"],
        van_ban_bounds=spec["VAN_BAN"]["boundaries"],
        van_ban_neg=spec["VAN_BAN"]["do_not_tag"],
    )
    system_prompt = (
        "Follow the Python annotation guideline schema strictly in zero-shot mode. "
        "Extract ONLY verbatim spans from <TARGET_TEXT> (never from context blocks) "
        'and output valid JSON: {"entities": [{"text": "...", "label": "CO_QUAN|VAN_BAN"}]}.\n\n'
        f"```python\n{schema_block}\n```"
    )
    parts: list[str] = []
    if heading.strip():
        parts.append(f"<HEADING>\n{heading.strip()}\n</HEADING>")
    if before.strip():
        parts.append(f"<PREV_SENTENCE>\n{before.strip()}\n</PREV_SENTENCE>")
    parts.append(f"<TARGET_TEXT>\n{vi_text}\n</TARGET_TEXT>")
    if after.strip():
        parts.append(f"<NEXT_SENTENCE>\n{after.strip()}\n</NEXT_SENTENCE>")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
    verify_zero_shot_purity(messages)
    return messages


def build_gollie_zero_shot_messages_en_literal(
    text: str,
    heading: str = "",
    before: str = "",
    after: str = "",
) -> list[dict[str, str]]:
    """Strict 1-to-1 literal English GoLLIE prompt (same template, tags, and label scope as VI)."""
    return build_gollie_zero_shot_messages(
        text, heading=heading, before=before, after=after, prompt_lang="en_literal"
    )


def _extract_json_payload(raw_output: str) -> dict | list | None:
    cleaned = raw_output.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    for candidate in (cleaned,):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    start_obj = cleaned.find("{")
    end_obj = cleaned.rfind("}")
    if 0 <= start_obj < end_obj:
        try:
            return json.loads(cleaned[start_obj : end_obj + 1])
        except json.JSONDecodeError:
            pass
    start_arr = cleaned.find("[")
    end_arr = cleaned.rfind("]")
    if 0 <= start_arr < end_arr:
        try:
            return json.loads(cleaned[start_arr : end_arr + 1])
        except json.JSONDecodeError:
            pass
    return None


# A repeated name inside the title of a law ("Luật Tổ chức Chính phủ") is not a separate mention.
_DOC_TITLE_LEAD_RE = re.compile(
    r"(?:^|[^\w])(?:bộ\s+luật|luật|pháp\s+lệnh|nghị\s+định|nghị\s+quyết|thông\s+tư|quyết\s+định|chỉ\s+thị|hiến\s+pháp)"
    r"(?![^\W\d_])(?:(?!\b(?:của|do)\b)[^,;.:()\n])*$",
    re.IGNORECASE,
)


def _span_occurrences(source_text: str, span_text: str) -> list[tuple[int, int]]:
    """Occurrences of `span_text` in `source_text`, tolerant to runs of whitespace (PDF extraction spacing)."""
    pattern = r"\s+".join(re.escape(token) for token in span_text.split())
    return [(m.start(), m.end()) for m in re.finditer(pattern, source_text)]


# The next word continues a longer name: a capitalised word or an administrative level/place word.
# Capitals are tested with str.isupper(): a character range such as "À-Ỹ" also holds lowercase
# Vietnamese letters (đ, ở, ấ …), which made "Bộ luật X đã …" look like part of a longer name.
_NEXT_LETTER_RE = re.compile(r"\s+([^\W\d_])")
_LEVEL_WORD_RE = re.compile(
    r"\s+(?:cấp|tỉnh|huyện|xã|quận|phường|thị\s+xã|thành\s+phố|trung\s+ương)(?![^\W\d_])"
)


def _name_continues(source_text: str, end: int) -> bool:
    letter = _NEXT_LETTER_RE.match(source_text, end)
    return bool(letter and letter.group(1).isupper()) or bool(_LEVEL_WORD_RE.match(source_text, end))


def _is_standalone_mention(source_text: str, start: int, end: int, label: str) -> bool:
    """True if a repeated mention is a whole name on its own, not part of a longer name or a law title."""
    before = source_text[start - 1] if start > 0 else " "
    after = source_text[end] if end < len(source_text) else " "
    if before.isalnum() or after.isalnum() or _name_continues(source_text, end):
        return False
    return not (label == "CO_QUAN" and _DOC_TITLE_LEAD_RE.search(source_text[:start]))


def parse_json_entity_response(raw_output: str, source_text: str) -> list[dict]:
    """Parse JSON entity predictions and align verbatim spans left-to-right onto `source_text`.

    Every further mention of a returned name is tagged too: the teacher tends to list a name once
    even when the guideline asks for each mention.
    """
    payload = _extract_json_payload(raw_output)
    if payload is None:
        return []
    items = payload.get("entities", []) if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return []

    cursor = 0
    results: list[dict] = []
    occupied: list[tuple[int, int]] = []

    def free(start: int, end: int) -> bool:
        return not any(min(end, b) > max(start, a) for a, b in occupied)

    def add(start: int, end: int, label: str, en_gloss: object) -> None:
        occupied.append((start, end))
        entry = {"start": start, "end": end, "text": source_text[start:end], "label": label}
        if isinstance(en_gloss, str) and en_gloss.strip():
            entry["en_gloss"] = en_gloss.strip()
        results.append(entry)

    returned: list[tuple[str, str, object]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        span_text = item.get("text") or item.get("span")
        label = item.get("label")
        if not isinstance(span_text, str) or label not in ("CO_QUAN", "VAN_BAN"):
            continue
        span_text = span_text.strip()
        if not span_text:
            continue
        found = [(a, b) for a, b in _span_occurrences(source_text, span_text) if free(a, b)]
        if not found:
            continue
        # Prefer the first free standalone mention at or after the cursor to keep left-to-right order.
        preferred = [(a, b) for a, b in found if _is_standalone_mention(source_text, a, b, label)] or found
        start, end = next(((a, b) for a, b in preferred if a >= cursor), preferred[0])
        add(start, end, label, item.get("en_gloss"))
        cursor = max(cursor, end)
        returned.append((span_text, label, item.get("en_gloss")))

    for span_text, label, en_gloss in returned:
        for start, end in _span_occurrences(source_text, span_text):
            if free(start, end) and _is_standalone_mention(source_text, start, end, label):
                add(start, end, label, en_gloss)

    results.sort(key=lambda r: (r["start"], r["end"], r["label"]))
    return results
