"""Deterministic View 3 guideline verifier, View 2 bilingual matching, and Tri-View consensus.

View 3 implements the rules of Quy-tac-gan-nhan-v9.md that can be decided from the segment text
alone. Clause codes in comments (B1-B7, C1-C10, A1-A4) refer to Section 6 of that guideline;
"S4" is its Section 4 list of phrases that are never tagged.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import re
import unicodedata

DOC_CODE_RE = re.compile(r"\b\d+(?:/\d{2,4})?/[A-Za-zĐđ][A-Za-zĐđ0-9-]*\b|\b\d{1,4}-[A-ZĐ]{1,6}\b")

# Old/new tone-mark placement at the end of a syllable (Toà/Tòa, Uỷ/Ủy, Hoà/Hòa); length-preserving.
_TONE_VARIANT_RE = re.compile(r"(?<![qQ])(?:o[àáảãạ]|u[ỳýỷỹỵ])(?![^\W\d_])", re.IGNORECASE)
_TONE_CANONICAL = dict(zip(
    ("oà", "oá", "oả", "oã", "oạ", "uỳ", "uý", "uỷ", "uỹ", "uỵ"),
    ("òa", "óa", "ỏa", "õa", "ọa", "ùy", "úy", "ủy", "ũy", "ụy"),
))

_END = r"(?![^\W\d_])"  # not followed by another letter
_QUOC_HIEU = r"cộng\s+hòa\s+xã\s+hội\s+chủ\s+nghĩa\s+việt\s+nam"
_KHAU_HIEU = r"độc\s+lập\s*[-–—]\s*tự\s+do(?:\s*[-–—]\s*hạnh\s+phúc)?"

# CO_QUAN 4 / B6: role titles that precede an agency name (the guideline's list is open).
_AGENCY_TITLES = (
    r"(?:phó\s+)?(?:tổng\s+cục\s+trưởng|tổng\s+giám\s+đốc|tổng\s+thanh\s+tra|thủ\s+tướng|chủ\s+tịch|"
    r"chủ\s+nhiệm|cục\s+trưởng|vụ\s+trưởng|giám\s+đốc(?!\s+thẩm)|viện\s+trưởng|bộ\s+trưởng|chánh\s+án|"
    r"chánh\s+thanh\s+tra|chánh\s+văn\s+phòng|thống\s+đốc|(?:tổng\s+)?bí\s+thư)|thứ\s+trưởng|người\s+đứng\s+đầu|"
    r"ủy\s+viên|thủ\s+trưởng"
)
# "Liên" is dropped only in "Liên Bộ"; "Liên đoàn", "Liên hợp quốc" are names.
CO_QUAN_TITLE_PREFIX_RE = re.compile(
    rf"^(?:{_AGENCY_TITLES}|(?:phó\s+)?tổng(?=\s+kiểm\s+toán)|liên(?=\s+bộ\b)|các|những)\s+", re.IGNORECASE
)
CO_QUAN_TITLE_ONLY_RE = re.compile(rf"(?:{_AGENCY_TITLES})(?:\s+nước)?", re.IGNORECASE)

CO_QUAN_TRAILING_NOISE_RE = re.compile(
    rf"(?:\s+(?:của\s+)?(?:nước\s+)?{_QUOC_HIEU}"
    r"|[\s,]+khóa\s+(?:[ivxlcdm]+|\d+)(?![^\W_])"
    r"|[\s,]+kỳ\s+họp\s+thứ\s+\w+"
    rf"|[\s-]+{_KHAU_HIEU})+$",
    re.IGNORECASE,
)
# B2: a name split by the national header/motto during text extraction.
CO_QUAN_BROKEN_INSIDE_RE = re.compile(rf"{_QUOC_HIEU}|{_KHAU_HIEU}", re.IGNORECASE)
CO_QUAN_BROKEN_AFTER_RE = re.compile(
    rf"\s*{_QUOC_HIEU}\s+(?!{_KHAU_HIEU})[^\W\d_]+\s+{_KHAU_HIEU}", re.IGNORECASE
)
STATE_PRESIDENT_RE = re.compile(r"^(?:phó\s+)?chủ\s+tịch\s+nước(?![^\W\d_])", re.IGNORECASE)
# After dropping a title, a lowercase remainder is only a name if it starts with an agency type word.
_AGENCY_TYPE_RE = re.compile(
    r"^(?:ủy\s+ban|bộ|sở|cục|tổng\s+cục|chi\s+cục|tòa|viện|chính\s+phủ|quốc\s+hội|ngân\s+hàng|phòng|công\s+an|"
    r"cơ\s+quan|hội|ban|trung\s+tâm|văn\s+phòng|kho\s+bạc|đại\s+sứ\s+quán|hải\s+quan|thanh\s+tra)(?![^\W\d_])",
    re.IGNORECASE,
)
# CO_QUAN 2: lowercase verbs that start a description of what the agency does (case-sensitive on purpose).
CO_QUAN_VERB_TAIL_RE = re.compile(
    r"\s+(?:chủ\s+trì|quy\s+định|có\s+trách\s+nhiệm|ban\s+hành|phối\s+hợp\s+với)(?![^\W\d_]).*$", re.DOTALL
)
# CO_QUAN 3: "<generic unit> thuộc Y" keeps only Y.
CO_QUAN_PARENT_RE = re.compile(r"^(?:cơ\s+quan|đơn\s+vị|tổ\s+chức)\b[^.;]*?\bthuộc\s+(?=\S)", re.IGNORECASE)
# C2 / CO_QUAN 2: drop the functional description that follows a name.
CO_QUAN_FUNCTION_TAIL_RE = re.compile(
    r"\s+(?:đang|có\s+thẩm\s+quyền|thụ\s+lý|nơi)(?![^\W\d_]).*$", re.IGNORECASE | re.DOTALL
)
# B4, C6: internal programme bodies and case-specific panels.
CO_QUAN_GENERIC_RE = re.compile(
    r"^(?:hội\s+đồng\s+(?:trọng\s+tài(?!\s+lao\s+động)|xét\s+xử)\b.*"
    r"|(?:ban\s+chỉ\s+đạo|ban\s+thư\s+ký|chánh\s+văn\s+phòng)(?:\s+(?:của\s+)?(?:chương\s+trình|dự\s+án)\b.*)?)$",
    re.IGNORECASE | re.DOTALL,
)
# Section 5 "not yet decided": a standalone "Thanh tra Sở ..." is left untagged.
THANH_TRA_SO_RE = re.compile(r"^thanh\s+tra\s+(?=sở\b)", re.IGNORECASE)

# B7 / CO_QUAN 6 / A1: "sau đây viết tắt là" lead-ins and parenthesised abbreviations.
SAU_DAY_LEAD_RE = re.compile(
    r"^\(?\s*sau\s+đây\s+(?:được\s+)?(?:viết\s+tắt|gọi(?:\s+tắt)?)\s+là\s*:?\s*[\"“]?", re.IGNORECASE
)
SAU_DAY_TAIL_RE = re.compile(r"\s*\(\s*sau\s+đây(?![^\W\d_]).*$", re.IGNORECASE | re.DOTALL)
PAREN_ABBR_RE = re.compile(r"\s*\([A-ZĐ][A-Za-zĐđ0-9&./-]{1,14}\)?$")

# Section 4 non-entity phrases (CO_QUAN), plus their plain plural/list variants.
CO_QUAN_EXCLUSIONS = frozenset(
    {
        "cơ quan", "cơ quan khác", "cơ quan có thẩm quyền", "cơ quan nhà nước có thẩm quyền",
        "cơ quan nhà nước", "cơ quan chuyên môn", "cơ quan thuế", "cơ quan quản lý", "cơ quan liên quan",
        "cơ quan, tổ chức", "cơ quan, tổ chức khác", "cơ quan, đơn vị", "cơ quan, tổ chức, đơn vị",
        "tổ chức", "tổ chức khác", "đơn vị", "tòa án", "tòa án có thẩm quyền", "tòa án nước ngoài",
        "viện kiểm sát", "hội đồng trọng tài", "nhà nước", "nước", "trung ương", "địa phương",
        "hải quan", "ủy ban", "bộ", "các bộ", "cơ quan ngang bộ", "bộ, cơ quan ngang bộ", "bộ, ngành",
        "bộ, ngành, địa phương", "sở, ban, ngành", "ban, ngành", "cấp", "các cấp", "ngành", "các ngành",
        "tổng cục", "cục", "chi cục", "vụ", "viện", "sở", "phòng", "ban chỉ đạo", "ban thư ký",
        "chánh văn phòng", "ban", "các ban", "trung ương đảng", "chính quyền", "các cấp chính quyền",
        "chính quyền các cấp", "chính quyền địa phương", "đơn vị sự nghiệp", "trung tâm", "thanh tra",
        "thanh tra chuyên ngành",
    }
)
# Section 4: "cơ quan đại diện (Việt Nam) (ở nước ngoài)" is a kind of mission, not one named mission.
CO_QUAN_REPRESENTATIVE_RE = re.compile(
    r"^(?:các\s+)?cơ\s+quan\s+đại\s+diện(?:\s+(?:ngoại\s+giao|lãnh\s+sự|của))*(?:\s+(?:nước\s+)?"
    r"(?:cộng\s+hòa\s+xã\s+hội\s+chủ\s+nghĩa\s+)?việt\s+nam)?(?:\s+(?:ở|tại)\s+nước\s+ngoài)?$",
    re.IGNORECASE,
)
# Section 4: a name written all in lowercase from its first letter is a common noun ("bệnh viện",
# "tổ chức tín dụng", "ngân sách nhà nước"), except the people's committee/court/procuracy system names.
CO_QUAN_LOWER_SYSTEM_RE = re.compile(
    r"^(?:ủy\s+ban\s+nhân\s+dân|tòa\s+án\s+nhân\s+dân|viện\s+kiểm\s+sát\s+nhân\s+dân)(?![^\W\d_])", re.IGNORECASE
)
# Section 4: an all-lowercase "cơ quan ..." names a function ("cơ quan bảo hiểm xã hội"), not an agency.
CO_QUAN_LOWER_FUNCTION_RE = re.compile(r"^(?:các\s+|những\s+)?cơ\s+quan(?:\s|$)", re.IGNORECASE)
# Section 1: a database or information system is neither an agency nor a document.
NOT_AGENCY_OR_DOC_RE = re.compile(r"^(?:các\s+)?(?:cơ\s+sở\s+dữ\s+liệu|hệ\s+thống\s+thông\s+tin)(?![^\W\d_])", re.IGNORECASE)


def _is_bare_type_list(text: str) -> bool:
    """Section 4 / CO_QUAN 8: a list made only of bare type words ("Bộ, ban, ngành, cơ quan, đơn vị")."""
    parts = [p for p in re.split(r"\s*(?:,|;|/|\bvà\b|\bhoặc\b)\s*", text) if p]
    return len(parts) > 1 and all(p in CO_QUAN_EXCLUSIONS for p in parts)

VAN_BAN_EXCLUSIONS = frozenset(
    {
        "luật", "bộ luật", "nghị định", "thông tư", "quyết định", "quy chế", "luật này",
        "bộ luật này", "nghị định này", "thông tư này", "quyết định này", "quy chế này", "luật đó",
        "điều", "khoản", "điểm", "mục", "chương", "phụ lục", "nghị định đó", "nghị định hướng dẫn", "luật khác", "văn bản quy phạm pháp luật",
        "văn bản pháp luật", "điều ước quốc tế", "pháp luật về đất đai", "công văn", "công điện",
    }
)

# C10 and Section 1: administrative papers are never VAN_BAN.
VAN_BAN_NON_NORM_PREFIX_RE = re.compile(
    r"^(?:công\s+điện|công\s+văn|báo\s+cáo|thông\s+báo|tờ\s+trình|văn\s+bằng\s+bảo\s+hộ|bản\s+án|hồ\s+sơ"
    r"|giấy|mẫu|phiếu|đơn|tờ\s+khai|công\s+báo|biên\s+bản|chứng\s+chỉ|thẻ|sổ)(?![^\W\d_])",
    re.IGNORECASE,
)
# Section 4: an individual decision or directive with neither number nor date ("quyết định đặc xá",
# "quyết định áp dụng biện pháp …") cannot be identified as one document.
_UNNUMBERED_DECISION_RE = re.compile(r"^(?:quyết\s+định|chỉ\s+thị)(?![^\W\d_])", re.IGNORECASE)
_BARE_NUMBER_RE = re.compile(r"^(?:số\s*:?\s*)?\d", re.IGNORECASE)
NON_NORM_CODE_RE = re.compile(r"^(?:[Ss]ố\s*:?\s*)?\d+(?:/\d{4})?/(?:CĐ|CV|TB|BC|TTr)\b")
NON_NORM_CONTEXT_RE = re.compile(
    r"(?:công\s+điện|công\s+văn|báo\s+cáo|thông\s+báo|tờ\s+trình|bản\s+án)"
    r"(?:\s+(?:khẩn|hỏa\s+tốc))?(?:\s+số)?\s*:?\s*$",
    re.IGNORECASE,
)

# VAN_BAN 5 and C1: clause indexes and "dự thảo" in front of the document name.
VAN_BAN_LEADING_NOISE_RE = re.compile(
    rf"^(?:(?:dự\s+thảo{_END}|các{_END}|những{_END}|(?:"
    rf"điểm\s+[a-zđ]{_END}\)?|khoản\s+\d+[a-zđ]*|điều\s+\d+[a-zđ]*(?:\s*(?:,|và|đến)\s*\d+[a-zđ]*{_END})*"
    rf"|mục\s+(?:\d+[a-z]*|[ivxlcdm]+{_END})|chương\s+(?:\d+|[ivxlcdm]+{_END})"
    rf"|phụ\s+lục(?:\s+(?:số\s+)?(?:\d+[a-z]*|[ivxlcdm]+{_END}))?"
    rf")(?:\s*[,.;:]?\s*(?:của|tại|và|đến|ban\s+hành\s+kèm\s+theo|kèm\s+theo){_END})?)\s*[,.;:]?\s*)+",
    re.IGNORECASE,
)
VAN_BAN_TRAILING_INDEX_RE = re.compile(r"(?:\s*,\s*(?:điều|khoản|điểm)\s+\w+)+$", re.IGNORECASE)

_DECREE = r"(?:nghị\s+định|thông\s+tư(?:\s+liên\s+tịch)?|quyết\s+định|nghị\s+quyết|chỉ\s+thị)"
_DATE = r"(?:ngày\s+\d{1,2}(?:/\d{1,2}/\d{2,4}|\s+tháng\s+\d{1,2}\s+năm\s+\d{4})|(?<![^\W\d_])năm\s+\d{4})"
# VAN_BAN 1 and 4: what may follow a document number and is not part of the reference.
_AFTER_CODE_RE = re.compile(
    rf"^\s*[,;]?\s*(?:ngày|của|về|quy\s+định|hướng\s+dẫn|do|được|đã|sửa\s+đổi|bổ\s+sung){_END}", re.IGNORECASE
)
_NEXT_REFERENCE_RE = re.compile(
    rf"^\s*(?:(?:và|hoặc){_END}|[,;]\s*(?:bộ\s+luật|luật|pháp\s+lệnh|{_DECREE}){_END})", re.IGNORECASE
)
# A number may be split or extended by separators the number pattern stops at ("BLĐTB&XH", "NĐ- CP").
_CODE_CONTINUATION_RE = re.compile(r"(?:\s*[-–&/]\s*[A-ZĐ][A-ZĐ0-9]*(?![^\W\d_]))*")
_TYPE_START_RE = re.compile(
    rf"^(?:bộ\s+luật|luật|pháp\s+lệnh|lệnh|hiến\s+pháp|điều\s+lệ|{_DECREE}){_END}", re.IGNORECASE
)
# Words a reference written in lowercase can start with; any other lowercase remainder is not a document.
_DOCUMENT_WORD_RE = re.compile(
    rf"^(?:bộ\s+luật|luật|pháp\s+lệnh|lệnh|hiến\s+pháp|điều\s+lệ|quy\s+chế|công\s+ước|hiệp\s+định|hiệp\s+ước|"
    rf"nghị\s+định\s+thư|thỏa\s+ước|thỏa\s+thuận|{_DECREE}){_END}",
    re.IGNORECASE,
)
# A second, non-specific reference glued after the first one.
_GENERIC_CONJUNCT_RE = re.compile(
    rf"\s+(?:và|hoặc)\s+(?:(?:các\s+)?(?:văn\s+bản|quy\s+định){_END}.*|"
    rf"(?:bộ\s+luật|luật|pháp\s+lệnh|{_DECREE})\s+này)$",
    re.IGNORECASE | re.DOTALL,
)
# Without a number, keep the issuance date/year and cut what trails it (VAN_BAN 2).
_AFTER_DATE_RE = re.compile(
    rf"^(.*?{_DATE})\s*[,;]?\s+(?:của|về|quy\s+định|hướng\s+dẫn|được|đã|do|có\s+hiệu\s+lực){_END}",
    re.IGNORECASE | re.DOTALL,
)
_LAW_SUMMARY_RE = re.compile(
    rf"\s+(?:quy\s+định\s+chi\s+tiết|hướng\s+dẫn\s+thi\s+hành){_END}.*$", re.IGNORECASE | re.DOTALL
)
# VAN_BAN 4: "của <issuer>". "Bộ luật" is a document, not a ministry.
_ISSUER_ANY = r"thủ\s+tướng|chính\s+phủ|bộ\s+trưởng|bộ(?!\s+luật)"
_ISSUER_DECREE = r"quốc\s+hội|chủ\s+tịch|tổng\s+cục|cục|sở|ủy\s+ban|hội\s+đồng|tòa\s+án|viện|ngân\s+hàng|thanh\s+tra"
_ISSUER_RE = re.compile(rf"\s+của\s+(?:{_ISSUER_ANY}){_END}[^.;]*$", re.IGNORECASE)
_ISSUER_DECREE_RE = re.compile(rf"\s+của\s+(?:{_ISSUER_ANY}|{_ISSUER_DECREE}){_END}[^.;]*$", re.IGNORECASE)
_TREATY_TAIL_RE = re.compile(
    r",\s*(?:ký\s+(?:tại|ngày|kết)|được\s+sửa\s+đổi|sửa\s+đổi\s+(?:ngày|năm)).*$", re.IGNORECASE | re.DOTALL
)

# B1 / C8: the document naming itself.
_SELF_TITLE_INNER_RE = re.compile(
    rf"(?<![^\W\d_])của\s+({_DECREE}\s+số\s*:?\s*{DOC_CODE_RE.pattern.split('|')[0]})", re.IGNORECASE
)
_SELF_TITLE_START_RE = re.compile(rf"^(?:{_DECREE}|kế\s+hoạch|luật\s+sửa\s+đổi){_END}", re.IGNORECASE)
_REFERENCE_LEAD_RE = re.compile(r"(?:căn\s+cứ|theo|tại|của|và)\s*[,:]?\s*$", re.IGNORECASE)
_ISSUING_LEAD_RE = re.compile(r"ban\s+hành\s*$", re.IGNORECASE)
_DESCRIPTIVE_DECREE_RE = re.compile(rf"^{_DECREE}\s+(?:quy\s+định|hướng\s+dẫn|về\s+việc){_END}", re.IGNORECASE)
_HAS_DATE_RE = re.compile(_DATE, re.IGNORECASE)
# VAN_BAN 2: an issuance date or year written right after an unnumbered name belongs to the span.
_FOLLOWING_DATE_RE = re.compile(rf"^\s+{_DATE}(?!\d)", re.IGNORECASE)

# S4, A4, B5: references that do not identify one document. Only applied when there is no number.
VAN_BAN_GENERIC_RE = re.compile(
    r"^(?:(?:luật|bộ\s+luật|pháp\s+lệnh|lệnh|nghị\s+định|nghị\s+quyết|quyết\s+định|chỉ\s+thị|"
    r"thông\s+tư(?:\s+liên\s+tịch)?|điều\s+lệ|quy\s+chế|hiệp\s+định|công\s+ước|hiệp\s+ước|kế\s+hoạch)"
    r"(?:\s+(?:này|đó|trên|nêu\s+trên|nói\s+trên|khác|hướng\s+dẫn|liên\s+quan))*"
    r"|(?:luật|pháp\s+lệnh|nghị\s+định|nghị\s+quyết|quyết\s+định|chỉ\s+thị|thông\s+tư(?:\s+liên\s+tịch)?|"
    r"quy\s+chế|điều\s+lệ)\s+của(?![^\W\d_]).*"
    r"|pháp\s+luật(?![^\W\d_]).*|(?:hệ\s+thống\s+)?văn\s+bản(?![^\W\d_]).*"
    r"|điều\s+ước\s+quốc\s+tế(?![^\W\d_]).*|danh\s+mục(?![^\W\d_]).*|.*(?<![^\W\d_])này"
    r"|(?:bộ\s+luật|luật|pháp\s+lệnh|nghị\s+định|nghị\s+quyết|quyết\s+định|chỉ\s+thị|thông\s+tư(?:\s+liên\s+\w+)?|"
    r"quy\s+chế)\s+(?:(?:này|đó)(?![^\W\d_]).*|số)"
    r"|(?:điều|khoản|điểm|mục|chương|phụ\s+lục)\s+(?:này|đó)(?![^\W\d_]).*"
    r"|\d.*)$",
    re.IGNORECASE | re.DOTALL,
)

EN_STOPWORDS = frozenset({"the", "of", "and", "for", "in", "on", "to", "a", "an", "under", "no", "number"})

_EN_TOKEN_CANONICAL = {
    "minister": "ministry",
    "ministers": "ministry",
    "ministries": "ministry",
    "governments": "government",
    "departments": "department",
    "courts": "court",
    "committees": "committee",
    "agencies": "agency",
    "commissions": "commission",
    "councils": "council",
    "authorities": "authority",
    "bureaus": "bureau",
    "offices": "office",
    "directorates": "directorate",
    "inspectorates": "inspectorate",
    "provinces": "province",
    "provincial": "province",
    "municipalities": "municipality",
    "municipal": "municipality",
}


def _fold(text: str) -> str:
    """Canonicalize tone-mark placement without changing length, so offsets stay valid."""

    def _swap(match: re.Match) -> str:
        found = match.group(0)
        target = _TONE_CANONICAL[found.lower()]
        return "".join(new.upper() if old.isupper() else new for old, new in zip(found, target))

    return _TONE_VARIANT_RE.sub(_swap, text)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", _fold(text))).strip().casefold()


def _strip_edge_punctuation(text: str, start: int, end: int) -> tuple[int, int]:
    """Trim spaces, punctuation, quotes and wrapping/unmatched brackets; keep balanced inner brackets."""
    edge = " \t\r\n,;.\"'“”‘’"
    while True:
        before = (start, end)
        while start < end and text[start] in edge:
            start += 1
        while end > start and text[end - 1] in edge:
            end -= 1
        for opening, closing in (("(", ")"), ("[", "]")):
            if start >= end:
                break
            piece = text[start:end]
            surplus_open = piece.count(opening) - piece.count(closing)
            if piece[0] == opening and piece[-1] == closing:
                start, end = start + 1, end - 1
            elif piece[0] == closing or (piece[0] == opening and surplus_open > 0):
                start += 1
            elif piece[-1] == opening or (piece[-1] == closing and surplus_open < 0):
                end -= 1
        if (start, end) == before:
            return start, end


def _rejected(reason: str, orig: dict, negative_type: str | None) -> dict:
    hard_negative = None if negative_type is None else {**orig, "negative_type": negative_type}
    return {"status": "rejected", "reason": reason, "hard_negative": hard_negative}


def _calibrate_co_quan(text: str, start: int, end: int) -> tuple[int, int, tuple[str, str | None] | None]:
    """Return calibrated offsets, or a (reason, negative_type) rejection."""

    def cur() -> str:
        return _fold(text[start:end])

    def excluded() -> bool:
        norm = _normalize_text(text[start:end])
        return (
            norm in CO_QUAN_EXCLUSIONS
            or bool(CO_QUAN_GENERIC_RE.match(cur()))
            or _is_bare_type_list(norm)
            or bool(NOT_AGENCY_OR_DOC_RE.match(cur()))
            or (CO_QUAN_LOWER_FUNCTION_RE.match(cur()) is not None and cur()[1:] == cur()[1:].lower())
            or bool(CO_QUAN_REPRESENTATIVE_RE.match(cur()))
        )

    generic = ("co_quan_exclusion", "generic_agency_exclusion")
    if excluded():  # before stripping "Các", so "các cấp" / "các bộ" and B4 bodies stay rejected
        return start, end, generic
    if CO_QUAN_TITLE_ONLY_RE.fullmatch(cur()) or STATE_PRESIDENT_RE.match(cur()):
        return start, end, ("title_only", "title_only")

    stripped_from = start
    while True:
        match = CO_QUAN_TITLE_PREFIX_RE.match(cur()) or CO_QUAN_PARENT_RE.match(cur())
        if not match:
            break
        start += match.end()
    if start != stripped_from and cur()[:1].islower() and not _AGENCY_TYPE_RE.match(cur()):
        return start, end, ("title_only", "title_only")
    lead = SAU_DAY_LEAD_RE.match(cur())
    if lead:
        start += lead.end()
    for pattern in (SAU_DAY_TAIL_RE, PAREN_ABBR_RE, CO_QUAN_TRAILING_NOISE_RE, CO_QUAN_FUNCTION_TAIL_RE, CO_QUAN_VERB_TAIL_RE):
        tail = pattern.search(cur())
        if tail and tail.start() > 0:
            end = start + tail.start()
    start, end = _strip_edge_punctuation(text, start, end)
    if start >= end:
        return start, end, ("title_only", "title_only")

    if CO_QUAN_BROKEN_INSIDE_RE.search(cur()) or CO_QUAN_BROKEN_AFTER_RE.match(_fold(text[end:])):
        return start, end, ("broken_by_extraction", "broken_name_fragment")  # B2
    inspector = THANH_TRA_SO_RE.match(cur())
    if inspector:
        if not re.search(r"chánh\s+$", text[:start], re.IGNORECASE):
            return start, end, ("undecided_case", None)  # not a training negative either
        start += inspector.end()  # B6: "Chánh Thanh tra Sở X" -> "Sở X"
    if excluded() or CO_QUAN_TITLE_ONLY_RE.fullmatch(cur()):
        return start, end, generic
    if cur()[:1].islower() and not CO_QUAN_LOWER_SYSTEM_RE.match(cur()):
        return start, end, generic
    return start, end, None


def _calibrate_van_ban(
    text: str, start: int, end: int, is_document_header: bool
) -> tuple[int, int, tuple[str, str | None] | None]:
    """Return calibrated offsets, or a (reason, negative_type) rejection."""

    def cur() -> str:
        return _fold(text[start:end])

    lead = SAU_DAY_LEAD_RE.match(cur())  # B7
    if lead:
        start += lead.end()
    lead = VAN_BAN_LEADING_NOISE_RE.match(cur())  # VAN_BAN 5, C1
    if lead:
        start += lead.end()
    start, end = _strip_edge_punctuation(text, start, end)
    if start >= end:
        return start, end, ("index_only", "clause_index_only")

    before = _fold(text[:start])
    if VAN_BAN_NON_NORM_PREFIX_RE.match(cur()) or NON_NORM_CODE_RE.match(cur()) or NOT_AGENCY_OR_DOC_RE.match(cur()):
        return start, end, ("non_normative_doc_type", "non_normative_doc")
    if _BARE_NUMBER_RE.match(cur()):
        if NON_NORM_CONTEXT_RE.search(before):  # C10: only the number of a công điện / công văn
            return start, end, ("non_normative_doc_type", "non_normative_doc")
        if re.search(r"(?:Số|SỐ)\s*:\s*$", before):  # VAN_BAN 8: the document's own number line
            return start, end, ("self_number", "generic_or_self_doc")
    if re.match(r"^(?:Số|SỐ)\s*:", cur()):
        return start, end, ("self_number", "generic_or_self_doc")

    all_caps = cur().isupper()
    if all_caps and re.search(r"sửa\s+đổi", cur(), re.IGNORECASE):  # B1
        inner = list(_SELF_TITLE_INNER_RE.finditer(cur()))
        if inner:
            start, end = start + inner[-1].start(1), start + inner[-1].end(1)

    for pattern in (SAU_DAY_TAIL_RE, PAREN_ABBR_RE, _GENERIC_CONJUNCT_RE, VAN_BAN_TRAILING_INDEX_RE):
        tail = pattern.search(cur())
        if tail and tail.start() > 0:
            end = start + tail.start()

    code = DOC_CODE_RE.search(cur())
    if code:
        code_end = _CODE_CONTINUATION_RE.match(cur(), code.end()).end()
        rest = cur()[code_end:]
        amending = re.search(r"sửa\s+đổi", cur()[:code.start()], re.IGNORECASE)
        # VAN_BAN 1: a named reference ends with its number. Amending titles may name further documents.
        if not amending and _TYPE_START_RE.match(cur()):
            end = start + code_end
        elif _AFTER_CODE_RE.match(rest) or (not amending and _NEXT_REFERENCE_RE.match(rest)):
            end = start + code_end
    else:
        head = cur().casefold()
        dated = _AFTER_DATE_RE.match(cur())
        if dated:
            end = start + dated.end(1)
        elif head.startswith(("luật", "bộ luật", "pháp lệnh")) and "sửa đổi" not in head:
            summary = _LAW_SUMMARY_RE.search(cur())
            if summary:
                end = start + summary.start()
        decree = re.match(rf"(?:{_DECREE}|lệnh|kế\s+hoạch){_END}", cur(), re.IGNORECASE)
        issuer = (_ISSUER_DECREE_RE if decree else _ISSUER_RE).search(cur())
        # "Quyết định của <issuer>" is cut to the bare type word here and rejected as generic below.
        if issuer and issuer.start() > 0:
            end = start + issuer.start()
        if head.startswith(("hiệp ước", "công ước", "hiệp định", "nghị định thư", "thỏa ước", "thỏa thuận")):
            tail = _TREATY_TAIL_RE.search(cur())  # A3
            if tail:
                end = start + tail.start()

    start, end = _strip_edge_punctuation(text, start, end)
    if start >= end:
        return start, end, ("index_only", "clause_index_only")

    rejection = ("van_ban_exclusion", "generic_or_self_doc")
    if DOC_CODE_RE.search(cur()) is None:
        before = _fold(text[:start])
        if _normalize_text(text[start:end]) in VAN_BAN_EXCLUSIONS or VAN_BAN_GENERIC_RE.match(cur()):
            return start, end, rejection
        if cur()[:1].islower() and not _DOCUMENT_WORD_RE.match(cur()):
            return start, end, rejection
        if _SELF_TITLE_START_RE.match(cur()):  # B1, C8
            if cur().isupper() and not _REFERENCE_LEAD_RE.search(before):
                return start, end, rejection
            if is_document_header and _ISSUING_LEAD_RE.search(before):
                return start, end, rejection
        if _DESCRIPTIVE_DECREE_RE.match(cur()) and not _HAS_DATE_RE.search(cur()):
            return start, end, rejection
        if not _HAS_DATE_RE.search(cur()):
            following = _FOLLOWING_DATE_RE.match(_fold(text[end:]))
            if following:
                end += following.end()  # VAN_BAN 2: keep the issuance date the model left out
            elif _UNNUMBERED_DECISION_RE.match(cur()) and not re.search(r"\d", cur()):
                return start, end, rejection
    return start, end, None


def verify_and_calibrate_span(
    text: str,
    start: int,
    end: int,
    label: str,
    *,
    is_document_header: bool = False,
) -> dict:
    """Apply View 3 deterministic v9 guideline rules to calibrate or reject a candidate span."""
    if label not in ("CO_QUAN", "VAN_BAN") or not (0 <= start < end <= len(text)):
        raise ValueError(f"Invalid span [{start}, {end}) or label {label!r}")

    orig_start, orig_end = start, end
    orig = {"start": orig_start, "end": orig_end, "text": text[orig_start:orig_end], "label": label}
    start, end = _strip_edge_punctuation(text, start, end)
    if start >= end:
        return _rejected("empty_after_strip", orig, None)

    if label == "CO_QUAN":
        start, end, rejection = _calibrate_co_quan(text, start, end)
    else:
        start, end, rejection = _calibrate_van_ban(text, start, end, is_document_header)
    if rejection:
        return _rejected(rejection[0], orig, rejection[1])

    hard_negative = None
    status = "kept"
    if (start, end) != (orig_start, orig_end):
        hard_negative = {**orig, "negative_type": "boundary_overshoot", "calibrated_text": text[start:end]}
        status = "trimmed"

    return {
        "status": status,
        "reason": "ok" if status == "kept" else "boundary_calibrated",
        "span": {"start": start, "end": end, "text": text[start:end], "label": label},
        "hard_negative": hard_negative,
    }


def _resolve_overlaps(entities: list[dict]) -> tuple[list[dict], list[dict]]:
    """Guideline Section 2 forbids nesting/overlap; a document name keeps what it contains (VAN_BAN 6, C7)."""

    def contains(a: dict, b: dict) -> bool:
        return a is not b and a["start"] <= b["start"] and b["end"] <= a["end"]

    def priority(entity: dict) -> tuple:
        container = entity["label"] == "VAN_BAN" and any(
            contains(entity, other)
            and (other["label"] == "CO_QUAN" or "sửa đổi" in _normalize_text(entity["text"]))
            for other in entities
        )
        return (0 if container else 1, -entity["votes"], entity["start"] - entity["end"], entity["start"])

    kept: list[dict] = []
    negatives: list[dict] = []
    for entity in sorted(entities, key=priority):
        clashes = [k for k in kept if entity["start"] < k["end"] and k["start"] < entity["end"]]
        if not clashes:
            kept.append(entity)
        elif entity["label"] == "CO_QUAN" and any(k["label"] == "VAN_BAN" and contains(k, entity) for k in clashes):
            negatives.append(
                {key: entity[key] for key in ("start", "end", "text", "label")}
                | {"negative_type": "nested_in_document"}
            )
    kept.sort(key=lambda e: (e["start"], e["end"]))
    return kept, negatives


def _normalize_doc_code(code: str) -> str:
    return unicodedata.normalize("NFC", code).strip().upper().replace("Đ", "D")


def _en_content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    return {
        _EN_TOKEN_CANONICAL.get(tok, tok)
        for tok in tokens
        if tok not in EN_STOPWORDS and len(tok) > 1
    }


def verify_bilingual_match(
    vi_span: str,
    label: str,
    en_gloss: str,
    en_text: str,
    en_entities: list[str] | None = None,
) -> dict:
    """View 2 cross-lingual check verifying whether a Vietnamese span aligns with the parallel English text."""
    en_lower = re.sub(r"\s+", " ", unicodedata.normalize("NFC", en_text)).strip().casefold()

    if label == "VAN_BAN":
        codes = DOC_CODE_RE.findall(vi_span)
        if codes:
            norm_en = _normalize_doc_code(en_text)
            matched_codes = [c for c in codes if _normalize_doc_code(c) in norm_en]
            if matched_codes:
                return {"matched": True, "matched_en": matched_codes[0], "bilingual_score": 1.0}
            return {"matched": False, "matched_en": "", "bilingual_score": 0.0}

    candidates = []
    if en_gloss and en_gloss.strip():
        candidates.append(en_gloss.strip())
    if en_entities:
        candidates.extend(e.strip() for e in en_entities if e and e.strip())

    best_score = 0.0
    best_en = ""
    en_tokens = _en_content_tokens(en_lower)

    for cand in candidates:
        cand_norm = re.sub(r"\s+", " ", cand).strip().casefold()
        if not cand_norm:
            continue
        if cand_norm in en_lower:
            return {"matched": True, "matched_en": cand, "bilingual_score": 1.0}
        cand_tokens = _en_content_tokens(cand_norm)
        if not cand_tokens:
            continue
        recall = len(cand_tokens & en_tokens) / len(cand_tokens)
        if recall > best_score:
            best_score = recall
            best_en = cand

    return {
        "matched": best_score >= 0.75,
        "matched_en": best_en if best_score >= 0.75 else "",
        "bilingual_score": round(best_score, 4),
    }


def aggregate_triview_consensus(
    vi_text: str,
    en_text: str,
    view1_runs: list[list[dict]],
    en_entities: list[str] | None = None,
    *,
    min_votes: int = 2,
    is_document_header: bool = False,
) -> dict:
    """Aggregate K stochastic View 1 runs with View 2 bilingual matching and View 3 calibration."""
    if not view1_runs:
        raise ValueError("view1_runs must contain at least one run")

    vote_counts: Counter[tuple[int, int, str]] = Counter()
    gloss_pools: dict[tuple[int, int, str], list[str]] = defaultdict(list)
    hard_negatives: list[dict] = []
    seen_neg_keys: set[tuple[int, int, str]] = set()

    def _add_negative(neg: dict) -> None:
        neg_key = (neg["start"], neg["end"], neg["negative_type"])
        if neg_key not in seen_neg_keys:
            seen_neg_keys.add(neg_key)
            hard_negatives.append(neg)

    for run in view1_runs:
        seen_in_run: set[tuple[int, int, str]] = set()
        for pred in run:
            verdict = verify_and_calibrate_span(
                vi_text,
                pred["start"],
                pred["end"],
                pred["label"],
                is_document_header=is_document_header,
            )
            if verdict.get("hard_negative"):
                _add_negative(verdict["hard_negative"])
            if verdict["status"] == "rejected":
                continue

            span = verdict["span"]
            key = (span["start"], span["end"], span["label"])
            if key not in seen_in_run:
                seen_in_run.add(key)
                vote_counts[key] += 1
            if isinstance(pred.get("en_gloss"), str) and pred["en_gloss"].strip():
                gloss_pools[key].append(pred["en_gloss"].strip())

    total_runs = len(view1_runs)
    accepted: list[dict] = []

    for key, votes in sorted(vote_counts.items()):
        if votes < min_votes:
            continue
        start, end, label = key
        span_text = vi_text[start:end]
        glosses = gloss_pools.get(key, [])
        top_gloss = Counter(glosses).most_common(1)[0][0] if glosses else ""
        biling = verify_bilingual_match(span_text, label, top_gloss, en_text, en_entities)

        tier = "high" if biling["matched"] else "medium"
        weight = 1.0 if tier == "high" else 0.5
        accepted.append(
            {
                "start": start,
                "end": end,
                "text": span_text,
                "label": label,
                "votes": votes,
                "vote_ratio": round(votes / total_runs, 4),
                "bilingual_matched": biling["matched"],
                "bilingual_score": biling["bilingual_score"],
                "en_gloss": biling["matched_en"] or top_gloss,
                "consensus_tier": tier,
                "sample_weight": weight,
            }
        )

    accepted, nested = _resolve_overlaps(accepted)
    for neg in nested:
        _add_negative(neg)
    glossary_pairs = [
        {"vi": e["text"], "en": e["en_gloss"], "label": e["label"]}
        for e in accepted
        if e["bilingual_matched"] and e["en_gloss"]
    ]

    return {
        "entities": accepted,
        "hard_negatives": hard_negatives,
        "glossary_pairs": glossary_pairs,
    }
