"""Refresh the practice links in the handbook without modifying source chapters or transcripts."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

from export import load, link, SECTION

HEADING = '## 配套面试题'
TABLE = ['| 学习资料 | 练习专题 |', '|---|---|']
TOPIC = r'\[[^\[\]\n]+\]\((?:\.\./)+07-面试题库/[^()\n]+\.md\)'
ROW = rf'\| \[[^\[\]\n]+\]\([^()\n]+\.md\) \| {TOPIC}(?: · {TOPIC})* \|'
INDEXES = {
    Path('04-大模型推理/vLLMClassroom'): Path('04-大模型推理/vLLMClassroom/README.md'),
    Path('08-论文与书籍/AI-Infra-from-Zero-to-Hero'): Path('08-论文与书籍/README.md'),
    Path('09-Agent与RAG/深入理解AI-Agent'): Path('09-Agent与RAG/README.md'),
}


def sections(home):
    _, topics, *_ = load(home)
    practice = defaultdict(lambda: defaultdict(list))
    labels = {}
    for topic in topics.values():
        if not topic['reading']:
            continue
        filename, label = topic['reading']
        note = Path(filename)
        page = next((p for folder, p in INDEXES.items() if note.is_relative_to(folder)), note)
        if not (home / topic['path']).is_file():
            raise FileNotFoundError(topic['path'])
        labels[note] = label
        practice[page][note].append(link(page, topic['path'], topic['title']))
    for page, notes in practice.items():
        lines = [HEADING, '']
        if page in INDEXES.values():
            lines += TABLE
            for note in sorted(notes, key=lambda n: re.sub(r'\d+', lambda m: m[0].zfill(4), n.as_posix())):
                lines.append(f'| {link(page, note, labels[note])} | {" · ".join(notes[note])} |')
        else:
            lines += [f'- {item}' for item in notes[page]]
        yield page, '\n'.join(lines)


def refresh(page, text, content):
    # Only replace a generated list or table. Annotations must never be discarded.
    headings = list(re.finditer(rf'(?m)^{HEADING}[ \t]*\r?$', text))
    if not content:
        return text
    if not headings:
        newline = '\r\n' if text.endswith('\r\n') else '\n'
        sep = '' if text.endswith(newline * 2) else newline if text.endswith(newline) else newline * 2
        return text + sep + content.replace('\n', newline) + newline
    if len(headings) != 1:
        raise ValueError(f'Ambiguous practice headings in {page}')
    start = headings[0].start()
    following = re.compile(r'(?m)^#{1,2}[ \t]+').search(text, headings[0].end())
    section = text[start:following.start() if following else len(text)]
    end = start + len(section.rstrip('\r\n'))
    original = text[start:end]
    lines = original.splitlines()
    table = page in INDEXES.values()
    header = [HEADING, ''] + (TABLE if table else [])
    entries = lines[len(header):]
    pattern = ROW if table else '- ' + TOPIC
    if lines[:len(header)] != header or not entries or not all(re.fullmatch(pattern, s) for s in entries):
        raise ValueError(f'Review custom practice content in {page} before updating')
    newline = '\r\n' if '\r\n' in original else '\n'
    return text[:start] + content.replace('\n', newline) + text[end:]


def changes(home):
    sections_by_page = dict(sections(home))
    for p in home.glob('0[1-9]-*/**/*.md'):
        if p.is_relative_to(home / SECTION) or p.relative_to(home) in sections_by_page:
            continue
        # An unmapped section may be handwritten. Never remove it automatically.
        if HEADING.encode() in p.read_bytes() and re.search(rf'(?m)^{HEADING}[ \t]*\r?$', p.read_text(encoding='utf-8-sig')):
            print(f'Review unmapped practice section (left intact): {p.relative_to(home)}')
    for page, content in sections_by_page.items():
        p = home / page
        if p != p.resolve() or not p.is_relative_to(home) or p.suffix != '.md':
            raise ValueError(page)
        raw = p.read_bytes()
        text = raw.decode('utf-8')
        updated = refresh(page, text, content)
        if text != updated:
            yield p, updated.encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handbook', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--update', action='store_true')
    args = parser.parse_args()
    home = args.handbook.resolve()
    updates = list(changes(home))
    print(f'{len(updates)} practice sections to update')
    if args.check and updates:
        raise SystemExit('\n'.join(str(p.relative_to(home)) for p, _ in updates))
    for p, content in updates:
        p.write_bytes(content)


if __name__ == '__main__':
    main()
