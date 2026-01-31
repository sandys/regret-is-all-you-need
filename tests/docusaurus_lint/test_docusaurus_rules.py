import re
from pathlib import Path

DOCS_ROOT = Path("docusaurus/docs")

RE_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
RE_CODE_FENCE = re.compile(r"^```(.*)$")
RE_INLINE_CODE = re.compile(r"`[^`]*`")
RE_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)

RE_DISALLOWED_W8 = re.compile(r"\bW8\b(?!-RL)")
RE_DISALLOWED_W8RL = re.compile(r"\bW8RL\b|\bW8 RL\b")

RE_HTML_TAG = re.compile(r"<[^>]+>")

RE_NEXT_STEPS = re.compile(r"^##\s+(Next steps|Related docs|See also)\b", re.IGNORECASE)

RE_REQUIREMENTS_KEYWORDS = re.compile(r"\b(Docker|GPU|CUDA)\b", re.IGNORECASE)

RE_VERSION_MARKER = re.compile(r"Tested with", re.IGNORECASE)
RE_SIDEBAR_LABELS = [
    re.compile(r"label:\\s*\"W8-RL\""),
    re.compile(r"label:\\s*\"Getting Started\""),
    re.compile(r"label:\\s*\"Guides\""),
    re.compile(r"label:\\s*\"Compatibility\""),
    re.compile(r"label:\\s*\"Architecture\""),
    re.compile(r"label:\\s*\"Rewards\""),
    re.compile(r"label:\\s*\"Operations\""),
    re.compile(r"label:\\s*\"Reference\""),
]


def load_docs():
    if not DOCS_ROOT.exists():
        raise AssertionError("docusaurus/docs does not exist")
    return sorted(DOCS_ROOT.rglob("*.md"))


def split_front_matter(text: str):
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            return parts[1], parts[2]
    return "", text


def parse_front_matter(front: str):
    data = {}
    for line in front.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = value.strip()
    return data


def strip_code_fences(text: str):
    lines = text.splitlines()
    out = []
    in_fence = False
    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        out.append(line)
    return "\n".join(out)


def strip_inline_code(text: str):
    return RE_INLINE_CODE.sub("", text)


def remove_html_comments(text: str):
    return RE_HTML_COMMENT.sub("", text)


def iter_code_fences(text: str):
    for idx, line in enumerate(text.splitlines()):
        if line.strip().startswith("```"):
            yield idx, line


def iter_bash_fences(text: str):
    lines = text.splitlines()
    in_fence = False
    fence_lang = ""
    start_idx = None
    for idx, line in enumerate(lines):
        match = RE_CODE_FENCE.match(line.strip())
        if match:
            if not in_fence:
                in_fence = True
                fence_lang = match.group(1).strip()
                start_idx = idx
                if fence_lang == "bash":
                    yield start_idx, idx, lines
            else:
                in_fence = False
                fence_lang = ""
                start_idx = None


def iter_paragraphs(text: str):
    paras = []
    buff = []
    for line in text.splitlines():
        if not line.strip():
            if buff:
                paras.append(" ".join(buff).strip())
                buff = []
            continue
        if line.strip().startswith("-") or line.strip().startswith("*"):
            if buff:
                paras.append(" ".join(buff).strip())
                buff = []
            continue
        if RE_HEADING.match(line):
            if buff:
                paras.append(" ".join(buff).strip())
                buff = []
            continue
        buff.append(line.strip())
    if buff:
        paras.append(" ".join(buff).strip())
    return paras


def test_front_matter_has_id_title_sidebar_position():
    missing = []
    for doc in load_docs():
        text = doc.read_text(encoding="utf-8")
        front, _ = split_front_matter(text)
        data = parse_front_matter(front)
        if not data.get("id") or not data.get("title") or not data.get("sidebar_position"):
            missing.append(doc)
    assert not missing, f"Missing front-matter id/title/sidebar_position: {missing}"


def test_code_fences_have_language_tags():
    missing = []
    for doc in load_docs():
        text = doc.read_text(encoding="utf-8")
        in_fence = False
        for line in text.splitlines():
            if not line.strip().startswith("```"):
                continue
            if not in_fence:
                match = RE_CODE_FENCE.match(line.strip())
                if match and not match.group(1).strip():
                    missing.append(doc)
                    break
                in_fence = True
            else:
                in_fence = False
    assert not missing, f"Code fences without language tags: {missing}"


def test_no_mdx_raw_tags_outside_code():
    violations = []
    for doc in load_docs():
        text = doc.read_text(encoding="utf-8")
        _, body = split_front_matter(text)
        body = remove_html_comments(body)
        body = strip_code_fences(body)
        body = strip_inline_code(body)
        for match in RE_HTML_TAG.finditer(body):
            token = match.group(0)
            if token.startswith("<http") or token.startswith("<https"):
                continue
            # allow escaped &lt; and &gt; already handled by removing inline code
            violations.append((doc, token))
            break
    assert not violations, f"Raw MDX/HTML tokens outside code: {violations}"


def test_consistent_product_naming():
    violations = []
    for doc in load_docs():
        text = doc.read_text(encoding="utf-8")
        _, body = split_front_matter(text)
        body = strip_code_fences(body)
        body = strip_inline_code(body)
        if RE_DISALLOWED_W8.search(body) or RE_DISALLOWED_W8RL.search(body):
            violations.append(doc)
    assert not violations, f"Inconsistent product naming: {violations}"


def test_heading_level_no_skips():
    violations = []
    for doc in load_docs():
        text = doc.read_text(encoding="utf-8")
        _, body = split_front_matter(text)
        last_level = 1
        for line in body.splitlines():
            match = RE_HEADING.match(line.strip())
            if not match:
                continue
            level = len(match.group(1))
            if level - last_level > 1:
                violations.append(doc)
                break
            last_level = level
    assert not violations, f"Heading level skips detected: {violations}"


def test_paragraph_length_limit():
    violations = []
    for doc in load_docs():
        text = doc.read_text(encoding="utf-8")
        _, body = split_front_matter(text)
        body = strip_code_fences(body)
        body = strip_inline_code(body)
        for para in iter_paragraphs(body):
            if len(para) > 900:
                violations.append(doc)
                break
    assert not violations, f"Paragraphs too long (>900 chars): {violations}"


def test_docs_have_next_steps_or_related():
    violations = []
    for doc in load_docs():
        text = doc.read_text(encoding="utf-8")
        _, body = split_front_matter(text)
        if not any(RE_NEXT_STEPS.match(line.strip()) for line in body.splitlines()):
            violations.append(doc)
    assert not violations, f"Missing Next steps/Related docs section: {violations}"


def test_requirements_use_admonitions():
    violations = []
    for doc in load_docs():
        text = doc.read_text(encoding="utf-8")
        _, body = split_front_matter(text)
        if RE_REQUIREMENTS_KEYWORDS.search(body) and ":::" not in body:
            violations.append(doc)
    assert not violations, f"Docs mentioning Docker/GPU/CUDA must use admonitions: {violations}"


def test_bash_blocks_have_context_lines():
    violations = []
    for doc in load_docs():
        text = doc.read_text(encoding="utf-8")
        lines = text.splitlines()
        for start_idx, _, _ in iter_bash_fences(text):
            # find previous non-empty line
            prev = ""
            for i in range(start_idx - 1, -1, -1):
                if lines[i].strip():
                    prev = lines[i].strip()
                    break
            if not prev or prev.startswith("#") or prev.startswith("-"):
                violations.append(doc)
                break
    assert not violations, f"Bash blocks must be preceded by context text: {violations}"


def test_versions_doc_present():
    # Require at least one doc to declare tested versions.
    docs = load_docs()
    found = False
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        if RE_VERSION_MARKER.search(text):
            found = True
            break
    assert found, "No 'Tested with' version pin found in docs"


def test_glossary_present_if_acronyms_used():
    docs = load_docs()
    combined = "\n".join(doc.read_text(encoding="utf-8") for doc in docs)
    if re.search(r"\b(EnvActor|ChromiumRL|GRPO)\b", combined):
        glossary = DOCS_ROOT / "reference" / "glossary.md"
        assert glossary.exists(), "Glossary required when acronyms are used"


def test_sidebars_structure_and_capitalization():
    sidebar = Path("docusaurus/sidebars.js")
    assert sidebar.exists(), "docusaurus/sidebars.js missing"
    text = sidebar.read_text(encoding="utf-8")
    for pattern in RE_SIDEBAR_LABELS:
        assert pattern.search(text), f"Missing sidebar label: {pattern.pattern}"
