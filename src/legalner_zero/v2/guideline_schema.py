"""Strict Zero-Shot (K_prompt_shots = 0) guideline schema and JSON projection for LegalNER-Zero v2."""

from __future__ import annotations

import json
import re

FORBIDDEN_DEMO_MARKERS = (
    "Example:",
    "Examples:",
    "Ví dụ:",
    "Ví dụ 1",
    "SEG_",
    "So_huu_tri_tue",
    "Bat_dong_san",
    "Thu_tuc_to_tung",
)

# Pure rule specification distilled from Quy-tac-gan-nhan-v9.md with ZERO labeled sentence examples.
ZERO_SHOT_GUIDELINE_SPEC = {
    "CO_QUAN": {
        "definition": (
            "Tên riêng hoặc viết tắt xác định được của cơ quan nhà nước, tổ chức chính trị – xã hội – "
            "nghề nghiệp, tổ chức quốc tế, đơn vị sự nghiệp/trực thuộc cơ quan nhà nước có tên riêng, "
            "ngân hàng chính sách của Nhà nước, hoặc tên cấp cơ quan có từ loại kèm tên ngành viết hoa."
        ),
        "boundaries": (
            "Lấy cả cụm tên từ từ loại đến hết tên, giữ cấp và địa danh. "
            "BỎ chức danh đứng trước tên (Bộ trưởng, Thứ trưởng, Thủ tướng, Phó Thủ tướng, Tổng cục trưởng, "
            "Cục trưởng, Vụ trưởng, Chánh Thanh tra, Chánh án, Viện trưởng, Chủ tịch, Giám đốc, Người đứng đầu). "
            "BỎ 'Liên' trong 'Liên Bộ', bỏ quốc hiệu/khóa/kỳ họp đi sau tên (giữ 'Việt Nam' nếu thuộc tên chính thức). "
            "Nếu có 'X thuộc Y' mà X là tên riêng thì tách 2 span X và Y; nếu X là cụm chung thì chỉ lấy Y. "
            "Danh sách liệt kê có từ loại mới thì tách từng span; viết tắt đứng riêng hoặc đi kèm tên đầy đủ được tách riêng, bỏ dấu ngoặc."
        ),
        "do_not_tag": (
            "KHÔNG gán doanh nghiệp, công ty, ngân hàng thương mại, tên người; "
            "KHÔNG gán cụm chung chỉ chức năng/loại không có tên riêng (cơ quan có thẩm quyền, cơ quan thuế, "
            "cơ quan nhà nước, Nhà nước, Trung ương, địa phương, Hải quan); "
            "KHÔNG gán từ loại đứng trơ trọi (Bộ, các bộ, Tòa án, Tòa án nước ngoài); "
            "KHÔNG gán hội đồng lập theo vụ việc (Hội đồng Trọng tài) hay bộ phận nội bộ chương trình/dự án (Ban Chỉ đạo, Ban Thư ký)."
        ),
    },
    "VAN_BAN": {
        "definition": (
            "Dẫn chiếu tới MỘT văn bản quy phạm pháp luật hoặc điều ước xác định được ngay trong đoạn "
            "qua tên riêng hoặc số hiệu (Hiến pháp, Bộ luật, Luật, Pháp lệnh, Nghị định, Nghị quyết, "
            "Quyết định, Chỉ thị, Thông tư, Thông tư liên tịch, Điều lệ có tên riêng, Điều ước quốc tế, "
            "hoặc dự thảo có tên/số hiệu xác định)."
        ),
        "boundaries": (
            "Đi từ tên loại hoặc tên riêng đến hết số hiệu (bao gồm chữ 'số'/'số:' và toàn bộ mã ký hiệu). "
            "Nếu ĐÃ CÓ số hiệu thì BỎ ngày/tháng/năm đứng sau số hiệu. "
            "Nếu KHÔNG CÓ số hiệu thì GIỮ ngày hoặc năm ban hành viết liền ngay sau tên; bỏ ngày hiệu lực ở mệnh đề sau. "
            "Văn bản sửa đổi, bổ sung nhiều luật là MỘT span liên tục duy nhất, KHÔNG tách nhỏ từng luật con bên trong. "
            "BỎ chỉ mục 'Điều', 'khoản', 'điểm', 'Phụ lục' đứng trước và bỏ chữ 'dự thảo' đứng trước. "
            "DỪNG trước 'của + cơ quan ban hành' và trước trích yếu ('về việc', 'quy định chi tiết', 'hướng dẫn thi hành') trừ khi thuộc tên chính thức."
        ),
        "do_not_tag": (
            "KHÔNG gán công văn, công điện (kể cả có số hiệu), báo cáo, thông báo, tờ trình, bản án, hồ sơ, mã vụ việc; "
            "KHÔNG gán dẫn chiếu chung hoặc đại từ hồi chỉ ('Luật này', 'Nghị định này', 'Quy chế này', 'văn bản quy phạm pháp luật', 'Điều ước quốc tế'); "
            "KHÔNG gán tiêu đề tự ghi danh của chính văn bản đang đọc hoặc dòng 'Số: ...' ở phần đầu văn bản."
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


def verify_zero_shot_purity(messages: list[dict[str, str]]) -> None:
    """Ensure prompts contain ZERO labeled sentence demonstrations (strict K_prompt_shots = 0)."""
    joined = "\n".join(msg.get("content", "") for msg in messages)
    for marker in FORBIDDEN_DEMO_MARKERS:
        if marker in joined:
            raise ValueError(f"Zero-shot purity violation: forbidden demonstration marker {marker!r} in prompt")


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
) -> list[dict[str, str]]:
    """Build strict 0-shot GoLLIE-style guideline-conditioned messages for LegalGoLLIE-Zero."""
    schema_block = GOLLIE_SCHEMA_TEMPLATE.format(
        co_quan_def=ZERO_SHOT_GUIDELINE_SPEC["CO_QUAN"]["definition"],
        co_quan_bounds=ZERO_SHOT_GUIDELINE_SPEC["CO_QUAN"]["boundaries"],
        co_quan_neg=ZERO_SHOT_GUIDELINE_SPEC["CO_QUAN"]["do_not_tag"],
        van_ban_def=ZERO_SHOT_GUIDELINE_SPEC["VAN_BAN"]["definition"],
        van_ban_bounds=ZERO_SHOT_GUIDELINE_SPEC["VAN_BAN"]["boundaries"],
        van_ban_neg=ZERO_SHOT_GUIDELINE_SPEC["VAN_BAN"]["do_not_tag"],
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


def parse_json_entity_response(raw_output: str, source_text: str) -> list[dict]:
    """Parse JSON entity predictions and align verbatim spans left-to-right onto `source_text`."""
    payload = _extract_json_payload(raw_output)
    if payload is None:
        return []
    items = payload.get("entities", []) if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return []

    cursor = 0
    results: list[dict] = []
    occupied: list[tuple[int, int]] = []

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

        # Search from current cursor first to preserve left-to-right multiple occurrences, then fallback to full text.
        idx = source_text.find(span_text, cursor)
        if idx < 0:
            idx = source_text.find(span_text)
        if idx < 0:
            continue
        end = idx + len(span_text)
        if any(min(end, b) > max(idx, a) for a, b in occupied):
            alt = source_text.find(span_text, end)
            while alt >= 0:
                alt_end = alt + len(span_text)
                if not any(min(alt_end, b) > max(alt, a) for a, b in occupied):
                    idx, end = alt, alt_end
                    break
                alt = source_text.find(span_text, alt + 1)
            else:
                continue

        occupied.append((idx, end))
        cursor = max(cursor, end)
        entry = {
            "start": idx,
            "end": end,
            "text": source_text[idx:end],
            "label": label,
        }
        en_gloss = item.get("en_gloss")
        if isinstance(en_gloss, str) and en_gloss.strip():
            entry["en_gloss"] = en_gloss.strip()
        results.append(entry)

    results.sort(key=lambda r: (r["start"], r["end"], r["label"]))
    return results
