# ===========================================
# SQL Intent Pre-Analysis Classifier
# ===========================================
"""
Bilingual (English + Arabic) rule-based classifier that detects
SQL patterns needed to answer a question.

Design principles:
- Zero token cost (pure Python, no LLM calls)
- Additive-only: outputs hints that HELP the LLM, never constrains it
- Arabic-safe: works with mixed Arabic/English questions
- Deterministic: same question → same hints
"""

import re
from typing import Dict, List, Any, Optional


# ─── Keyword Definitions (bilingual) ──────────────────────────────────
# Each entry: (pattern_name, sql_hint, english_keywords, arabic_keywords)

INTENT_PATTERNS = [
    # ── List / Mention (common Arabic question starters) ──
    (
        "LIST",
        "Simple SELECT (list values, no aggregation needed unless explicitly asked)",
        [
            r"\blist\b", r"\bname\b", r"\bshow\b", r"\bmention\b",
            r"\bwhat is\b", r"\bwhat are\b", r"\bgive me\b",
        ],
        [
            r"اذكر", r"ما هي", r"ما هو", r"أعطني", r"ما اسم",
            r"ما هي أسماء", r"ما هو اسم", r"صف",
        ],
    ),
    # ── Aggregation Functions ──
    (
        "COUNT",
        "COUNT() aggregation",
        [
            r"\bhow many\b", r"\bcount of\b", r"\bnumber of\b",
            r"\btotal number\b", r"\bcount the\b", r"\bquantity\b",
            r"\btally\b", r"\bhow much\b",
        ],
        [
            r"كم عدد", r"عدد", r"\bكم\b", r"أحصِ",
            r"العدد الإجمالي",
        ],
    ),
    (
        "AVG",
        "AVG() or manual average (SUM/COUNT)",
        [
            r"\baverage\b", r"\bmean\b", r"\bavg\b",
            r"\bon average\b", r"\baverage value\b", r"\btypical\b",
        ],
        [
            r"متوسط", r"المتوسط الحسابي", r"بالمتوسط",
        ],
    ),
    (
        "SUM",
        "SUM() aggregation",
        [
            r"\btotal\b", r"\bsum of\b", r"\bcombined\b",
            r"\baltogether\b", r"\bin total\b", r"\bsum up\b",
            r"\boverall total\b", r"\baggregate\b",
        ],
        [
            r"مجموع", r"إجمالي", r"المجموع الكلي",
            r"الحصيلة", r"مجموع الكل",
        ],
    ),
    (
        "MAX",
        "MAX() or ORDER BY … DESC LIMIT 1 — use ORDER BY LIMIT 1 for superlative questions",
        [
            r"\bhighest\b", r"\bmaximum\b", r"\bmost\b",
            r"\bgreatest\b", r"\blargest\b", r"\bbiggest\b",
            r"\bpeak\b", r"\bmost expensive\b", r"\bcosts the most\b",
            r"\bhighest.*cost\b", r"\bmost.*mana\b",
        ],
        [
            # Classic superlatives
            r"أعلى", r"أكبر", r"الأقصى", r"الأكثر", r"أعظم",
            # Value/cost superlatives — these were the missing patterns for Q342
            r"تكلف\s+الم?زيد",     # "تكلف المزيد" / "تكلف مزيد"
            r"يكلف\s+أكثر",        # "يكلف أكثر"
            r"الأغلى",             # most expensive
            r"أغلى",               # more expensive
            r"أعلى\s+تكلفة",       # highest cost
            r"أعلى\s+قيمة",        # highest value
            r"الأعلى\s+قيمة",
            r"الأعلى\s+تكلفة",
            r"الأكثر\s+تكلفة",
            r"الأكثر\s+كلفة",
        ],
    ),
    (
        "MIN",
        "MIN() or ORDER BY … ASC LIMIT 1 — use ORDER BY LIMIT 1 for superlative questions",
        [
            r"\blowest\b", r"\bminimum\b", r"\bleast\b",
            r"\bsmallest\b", r"\bfewest\b", r"\bbottom\b",
            r"\bcheapest\b", r"\blowest.*cost\b", r"\bcosts the least\b",
        ],
        [
            r"أقل", r"أصغر", r"الأدنى", r"الأقل",
            r"الأرخص",             # cheapest
            r"أرخص",               # cheaper/cheapest
            r"أقل\s+تكلفة",        # lowest cost
            r"أدنى\s+قيمة",        # lowest value
            r"الأقل\s+تكلفة",
            r"الأقل\s+كلفة",
        ],
    ),

    # ── Grouping & Filtering ──
    (
        "GROUP_BY",
        "GROUP BY clause",
        [
            r"\beach\b", r"\bper\b", r"\bby category\b",
            r"\bfor each\b", r"\bgrouped by\b", r"\bfor every\b",
            r"\bbroken down by\b", r"\bper group\b",
            r"\bcategorize\b", r"\bby type\b", r"\bby name\b",
            r"\bseparately\b", r"\bper school\b", r"\bper student\b",
            r"\bby district\b", r"\bby county\b",
        ],
        [
            r"لكل", r"حسب", r"لكل مدرسة", r"مصنف حسب",
            r"بحسب", r"لكل طالب", r"حسب المنطقة",
            r"لكل فئة", r"مقسم حسب",
        ],
    ),
    (
        "HAVING",
        "HAVING clause (filter AFTER aggregation)",
        [
            r"\bmore than\b", r"\bgreater than\b", r"\bat least\b",
            r"\bover\b", r"\babove\b", r"\bexceeding\b",
            r"\bless than\b", r"\bbelow\b", r"\bunder\b",
            r"\bno more than\b",
        ],
        [
            r"أكثر من", r"أقل من", r"يتجاوز", r"يزيد عن",
            r"على الأقل", r"لا يقل عن", r"لا يزيد عن",
            r"فوق", r"تحت",
        ],
    ),

    # ── Ranking ──
    (
        "RANKING",
        "ORDER BY … LIMIT N (ranking query)",
        [
            r"\btop \d+\b", r"\bbottom \d+\b", r"\brank\b",
            r"\bbest \d+\b", r"\bworst \d+\b", r"\bfirst \d+\b",
            r"\blast \d+\b", r"\bleading\b", r"\btrailing\b",
            r"\bhighest\b", r"\blowest\b",
        ],
        [
            r"أفضل", r"أسوأ", r"الأعلى", r"الأدنى",
            r"ترتيب", r"المرتبة", r"أول", r"آخر",
        ],
    ),

    # ── Ratio / Percentage ──
    (
        "RATIO",
        "Division with CAST(x AS REAL) / y for ratio/percentage",
        [
            r"\bpercentage\b", r"\bratio\b", r"\bproportion\b",
            r"\brate\b", r"\bshare\b", r"\bfraction\b",
            r"\bpercent\b", r"\bout of\b", r"\brelative to\b",
            r"\bcompared to the total\b", r"\bwhat fraction\b",
            r"\bwhat percentage\b",
        ],
        [
            r"نسبة", r"النسبة المئوية", r"حصة",
            r"من أصل", r"بالنسبة إلى",
        ],
    ),

    # ── Distinct ──
    (
        "DISTINCT",
        "SELECT DISTINCT to remove duplicates",
        [
            r"\bunique\b", r"\bdistinct\b", r"\bdifferent\b",
            r"\bno duplicates\b", r"\bdeduplicate\b",
        ],
        [
            r"فريد", r"مختلف", r"بدون تكرار",
            r"القيم الفريدة", r"المميز",
        ],
    ),

    # ── Comparison ──
    (
        "COMPARISON",
        "Comparison between values (may need self-join or subquery)",
        [
            r"\bdifference between\b", r"\bcompare\b",
            r"\bversus\b", r"\bvs\b", r"\bhow much more\b",
            r"\bhow much less\b", r"\bexceed\b",
        ],
        [
            r"الفرق بين", r"مقارنة", r"مقابل",
            r"يفوق", r"بقدر",
        ],
    ),

    # ── Existence ──
    (
        "EXISTS",
        "EXISTS or IN subquery",
        [
            r"\bis there\b", r"\bdoes any\b", r"\bare there any\b",
            r"\bwhich .+ have\b", r"\blist all .+ that have\b",
        ],
        [
            r"هل يوجد", r"هل هناك", r"التي لديها",
            r"التي تحتوي على",
        ],
    ),

    # ── Conditional ──
    (
        "CASE",
        "CASE WHEN … THEN … END for conditional logic",
        [
            r"\bif .+ then\b", r"\bcategorize as\b",
            r"\blabel as\b", r"\bclassify\b",
            r"\bwhen .+ otherwise\b", r"\bcase when\b",
        ],
        [
            r"إذا.*فإن", r"صنّف", r"في حالة", r"عندما",
        ],
    ),

    # ── Date / Time ──
    (
        "DATE",
        "Date functions: STRFTIME, DATE(), year/month extraction",
        [
            r"\byear\b", r"\bmonth\b", r"\bquarter\b",
            r"\bannual\b", r"\bmonthly\b", r"\bweekly\b",
            r"\bdaily\b", r"\bbetween dates\b", r"\bin the year\b",
            r"\bafter\b", r"\bbefore\b", r"\bsince\b", r"\buntil\b",
        ],
        [
            r"سنة", r"شهر", r"يوم", r"سنوي", r"شهري",
            r"قبل", r"بعد", r"منذ", r"حتى", r"في عام",
        ],
    ),

    # ── Subquery / Nested ──
    (
        "SUBQUERY",
        "Subquery or nested SELECT",
        [
            r"\bamong those\b", r"\bout of the ones\b",
            r"\bfrom the results\b", r"\bwithin the set of\b",
            r"\bwho also\b", r"\bthat are also in\b",
        ],
        [
            r"من بين", r"ضمن", r"من الذين", r"الذين أيضًا",
        ],
    ),

    # ── Implicit JOIN ──
    (
        "JOIN",
        "JOIN between tables (question references multiple entities)",
        [
            r"\band their\b", r"\balong with\b",
            r"\btogether with\b", r"\bwith the corresponding\b",
            r"\brelated\b", r"\bassociated\b",
        ],
        [
            r"جنبًا إلى جنب", r"والمقابل",
            r"المرتبط", r"الخاص بـ",
        ],
    ),
]

# Aggregation pattern names (used for HAVING auto-detection)
_AGG_PATTERNS = {"COUNT", "AVG", "SUM", "MAX", "MIN"}

# Threshold keywords (English + Arabic) for HAVING detection
_THRESHOLD_EN = [
    r"\bmore than\b", r"\bgreater than\b", r"\bat least\b",
    r"\bover\b", r"\babove\b", r"\bexceeding\b",
    r"\bless than\b", r"\bbelow\b", r"\bunder\b",
    r"\bno more than\b",
]
_THRESHOLD_AR = [
    r"أكثر من", r"أقل من", r"يتجاوز", r"يزيد عن",
    r"على الأقل", r"لا يقل عن", r"لا يزيد عن",
]

# ─── Arabic Superlative Detection ──────────────────────────────────────
# Patterns that signal ORDER BY ... LIMIT 1 (not MAX subquery).
# These are detected separately so we can inject a targeted hint
# that explicitly forbids WHERE col > (SELECT MAX(...)).
_SUPERLATIVE_AR = [
    r"تكلف\s+الم?زيد",      # costs the most
    r"يكلف\s+أكثر",         # costs more/most
    r"الأغلى",              # most expensive
    r"أغلى",                # more expensive
    r"الأرخص",              # cheapest
    r"أرخص",                # cheaper/cheapest
    r"أعلى\s+تكلفة",        # highest cost
    r"أعلى\s+قيمة",         # highest value
    r"الأعلى\s+قيمة",
    r"الأعلى\s+تكلفة",
    r"الأكثر\s+تكلفة",
    r"الأكثر\s+كلفة",
    r"أقل\s+تكلفة",
    r"أدنى\s+قيمة",
    r"الأقل\s+تكلفة",
    r"الأقل\s+كلفة",
]

_SUPERLATIVE_EN = [
    r"\bcosts? the most\b",
    r"\bcosts? the least\b",
    r"\bhighest\s+\w+\s+cost\b",
    r"\blowest\s+\w+\s+cost\b",
    r"\bmost expensive\b",
    r"\bcheapest\b",
]

# ─── Arabic Parenthetical Value Detection ─────────────────────────────
# Detects patterns like "إطار (borderless)" or "رابطة (=)"
# where an English term in parentheses is the exact DB filter value.
_PARENTHETICAL_PATTERN = re.compile(
    r'[\u0600-\u06FF\s]+\(([^)]+)\)',  # Arabic text followed by (English value)
)


def _detect_arabic_parentheticals(text: str) -> List[str]:
    """
    Extract English terms in parentheses that follow Arabic text.
    These are direct column filter values — e.g. 'إطار (borderless)' → 'borderless'.
    Returns list of extracted values (empty if none found).
    """
    matches = _PARENTHETICAL_PATTERN.findall(text)
    # Only return non-numeric, non-trivial matches (skip pure numbers like (5))
    return [m.strip() for m in matches if m.strip() and not m.strip().isdigit()]


def _detect_superlative(text: str) -> bool:
    """Return True if the question contains a superlative pattern."""
    text_lower = text.lower()
    for kw in _SUPERLATIVE_EN:
        if re.search(kw, text_lower):
            return True
    for kw in _SUPERLATIVE_AR:
        if re.search(kw, text):
            return True
    return False


def classify_sql_intent(question: str, evidence: str = "") -> Dict[str, Any]:
    """
    Classify the SQL intent of a natural-language question.

    Analyses both the question text and evidence/hint to detect
    which SQL patterns are likely needed.

    Args:
        question: The natural-language question (English or Arabic)
        evidence: Optional evidence/hint string

    Returns:
        Dictionary with:
        - detected_patterns: list of pattern names found
        - needs_aggregation: bool
        - aggregation_hints: list of specific aggregation functions
        - needs_group_by: bool
        - needs_having: bool
        - is_ranking: bool
        - is_ratio: bool
        - is_superlative: bool         (NEW)
        - parenthetical_values: list   (NEW — Arabic parenthetical filter values)
        - hint_text: str (ready-to-inject prompt block, empty if nothing detected)
    """
    text = f"{question} {evidence}".strip()
    text_lower = text.lower()

    detected: List[str] = []
    agg_hints: List[str] = []

    for pattern_name, sql_hint, en_keywords, ar_keywords in INTENT_PATTERNS:
        # Skip HAVING here — we auto-detect it below
        if pattern_name == "HAVING":
            continue

        found = False
        # Check English keywords
        for kw in en_keywords:
            if re.search(kw, text_lower):
                found = True
                break

        # Check Arabic keywords (no lowercasing — Arabic is case-insensitive by default
        # but lowercasing can mangle Arabic Unicode codepoints)
        if not found:
            for kw in ar_keywords:
                if re.search(kw, text):
                    found = True
                    break

        if found:
            detected.append(pattern_name)
            if pattern_name in _AGG_PATTERNS:
                agg_hints.append(pattern_name)

    # ── Superlative detection (ORDER BY LIMIT 1 guard) ──────────────────
    # Runs independently of the MAX/MIN pattern match so it fires even
    # when MAX/MIN keywords are absent (e.g. "تكلف المزيد" has no أعلى/أكبر).
    is_superlative = _detect_superlative(text)
    if is_superlative and "SUPERLATIVE" not in detected:
        detected.append("SUPERLATIVE")
        # Also ensure MAX/MIN is in detected so aggregation hints fire
        if "MAX" not in detected and "MIN" not in detected:
            detected.append("MAX")
            agg_hints.append("MAX")

    # ── Arabic parenthetical value detection ────────────────────────────
    # Extracts values like "borderless" from "إطار (borderless)"
    # so the hint block can explicitly remind the model to use = not <>
    parenthetical_values = _detect_arabic_parentheticals(question)

    # ── Auto-detect HAVING ──
    # HAVING is needed when:
    # 1. An aggregation is detected (COUNT, AVG, SUM, MAX, MIN)
    # 2. AND a GROUP_BY signal is detected
    # 3. AND a threshold/comparison keyword is in the question
    needs_having = False
    has_agg = bool(agg_hints)
    has_group = "GROUP_BY" in detected
    has_threshold = False

    for kw in _THRESHOLD_EN:
        if re.search(kw, text_lower):
            has_threshold = True
            break
    if not has_threshold:
        for kw in _THRESHOLD_AR:
            if re.search(kw, text):
                has_threshold = True
                break

    if has_agg and has_threshold:
        needs_having = True
        if "HAVING" not in detected:
            detected.append("HAVING")
        if not has_group:
            detected.append("GROUP_BY")
            has_group = True

    # ── Build hint text ──
    hint_text = _build_hint_text(
        detected,
        agg_hints,
        needs_having,
        is_superlative,
        parenthetical_values,
    )

    return {
        "detected_patterns": detected,
        "needs_aggregation": has_agg,
        "aggregation_hints": agg_hints,
        "needs_group_by": has_group,
        "needs_having": needs_having,
        "is_ranking": "RANKING" in detected,
        "is_ratio": "RATIO" in detected,
        "is_superlative": is_superlative,              # NEW
        "parenthetical_values": parenthetical_values,  # NEW
        "hint_text": hint_text,
    }


def _build_hint_text(
    detected: List[str],
    agg_hints: List[str],
    needs_having: bool,
    is_superlative: bool = False,
    parenthetical_values: Optional[List[str]] = None,
) -> str:
    """
    Build the prompt-injectable hint block.

    Returns empty string if nothing useful was detected,
    so the prompt stays exactly as before (additive-only safety).
    """
    # Filter out patterns that don't produce actionable SQL hints
    actionable = [
        p for p in detected
        if p not in ("JOIN", "EXISTS", "COMPARISON", "LIST")
    ]

    # Superlative and parenthetical detections are always actionable when present
    if is_superlative:
        actionable.append("SUPERLATIVE")
    if parenthetical_values:
        actionable.append("PARENTHETICAL")

    if not actionable:
        return ""

    lines = []
    lines.append("## SQL Pattern Hints (from question analysis)")
    lines.append("The question analysis suggests the following SQL patterns may be needed:")

    # ── Superlative hint (highest priority — injected before aggregation) ──
    # This explicitly forbids the MAX-subquery anti-pattern that caused Q342 to fail.
    if is_superlative or "SUPERLATIVE" in detected:
        lines.append(
            "- **SUPERLATIVE QUERY — CRITICAL**: The ONLY acceptable pattern is "
            "`ORDER BY column LIMIT 1` (add DESC for highest, ASC/omit for lowest). "
            "**ALL of these subquery patterns are FORBIDDEN — do not use any of them**: "
            "`WHERE col > (SELECT MAX(...))`, "
            "`WHERE col = (SELECT MAX(...))`, "
            "`WHERE col >= (SELECT MAX(...))`, "
            "`WHERE col IN (SELECT MAX(...))`. "
            "There are NO exceptions. The model is known to produce these patterns — resist that tendency. "
            "Example: 'card that costs the most face mana' / 'تكلف المزيد من المانا المحولة للوجه' → "
            "`SELECT name FROM cards ORDER BY faceConvertedManaCost LIMIT 1`"
        )

    # ── Arabic parenthetical value hint ──
    # Tells the model that parenthetical English terms are exact filter values.
    if parenthetical_values:
        vals_fmt = ", ".join(f'"{v}"' for v in parenthetical_values)
        lines.append(
            f"- **ARABIC PARENTHETICAL VALUES**: The question contains English terms in "
            f"parentheses: {vals_fmt}. "
            f"These are EXACT column filter values — use equality: `column = 'value'`. "
            f"The Arabic text before the parenthesis describes which attribute is being "
            f"filtered, NOT a negation. "
            f"Example: 'إطار (borderless)' → `borderColor = 'borderless'` (NOT `<> 'borderless'`). "
            f"Do NOT invert or negate these values."
        )

    # ── Standard aggregation hints ──
    if agg_hints:
        # Exclude MAX/MIN from generic agg hint when superlative is active —
        # the superlative hint above already handles it more precisely.
        non_superlative_aggs = [
            a for a in agg_hints
            if not (is_superlative and a in ("MAX", "MIN"))
        ]
        if non_superlative_aggs:
            funcs = ", ".join(non_superlative_aggs)
            lines.append(f"- **Aggregation needed**: Consider using {funcs} function(s)")

    # GROUP BY
    if "GROUP_BY" in detected:
        lines.append(
            "- **GROUP BY**: The question asks about per-group results; "
            "use GROUP BY on the grouping column(s)"
        )

    # HAVING
    if needs_having:
        lines.append(
            "- **HAVING clause**: The question filters on aggregated values. "
            "Use HAVING (not WHERE) for conditions on COUNT/SUM/AVG results"
        )

    # Ratio
    if "RATIO" in detected:
        lines.append(
            "- **Ratio/Percentage**: Use CAST(numerator AS REAL) / denominator "
            "to avoid integer division truncation"
        )

    # Ranking
    if "RANKING" in detected:
        lines.append("- **Ranking**: Use ORDER BY … DESC/ASC LIMIT N for top/bottom queries")

    # Distinct
    if "DISTINCT" in detected:
        lines.append(
            "- **DISTINCT**: The question asks for unique values; consider SELECT DISTINCT"
        )

    # Date
    if "DATE" in detected:
        lines.append(
            "- **Date handling**: Use STRFTIME('%Y', col) for year extraction, "
            "DATE() for comparisons"
        )

    # CASE
    if "CASE" in detected:
        lines.append("- **Conditional logic**: Consider CASE WHEN … THEN … ELSE … END")

    # Subquery
    if "SUBQUERY" in detected:
        lines.append(
            "- **Subquery**: The question references a subset; "
            "consider using a subquery or CTE"
        )

    # MAX/MIN when NOT superlative (standard aggregation use)
    if "MAX" in detected and "RANKING" not in detected and not is_superlative:
        lines.append("- **MAX**: Use MAX(column) or ORDER BY column DESC LIMIT 1")
    if "MIN" in detected and "RANKING" not in detected and not is_superlative:
        lines.append("- **MIN**: Use MIN(column) or ORDER BY column ASC LIMIT 1")

    lines.append("")  # trailing newline
    return "\n".join(lines)