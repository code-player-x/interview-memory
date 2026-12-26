"""Build the Markdown interview section from the curated bank and a stable-ID editorial plan."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import parse_qsl, urlsplit

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
BANK = SOURCE / 'crawler/questions_v2'
SECTION = Path('07-面试题库')
LEVELS = {'1': '基础', '2': '进阶', '3': '挑战'}
MAIN = SECTION / 'README.md'
LOOKUP = SECTION / '题号索引.md'
CS = SECTION / 'CS336面试复盘.md'
GROUPS = [
    ('基础与训练', ['llm-basics', 'llm-pretraining', 'llm-posttraining', 'multimodal']),
    ('AI Infra 核心', ['ai-cuda', 'ai-distributed', 'ai-inference', 'ai-kvcache', 'ai-platform', 'ai-coding']),
    ('应用与工程', ['agent', 'rag', 'prompt', 'evaluation', 'safety', 'ai-product']),
]


def read(p):
    return p.read_text(encoding='utf-8-sig')


def rows(p):
    return (json.loads(line) for line in read(p).splitlines() if line.strip())


def href(page, target):
    return os.path.relpath(target, page.parent).replace('\\', '/').replace(' ', '%20').replace('(', '%28').replace(')', '%29')


def link(page, target, text, anchor=''):
    return f'[{text}]({href(page, target)}{anchor})'


def unique(items):
    return list(dict.fromkeys(items))


def safe_url(value):
    parts = urlsplit(value)
    sensitive = {'access_token', 'auth', 'authorization', 'api_key', 'apikey', 'key', 'password',
                 'sig', 'signature', 'token', 'xsec_token', 'x-amz-signature', 'x-goog-signature'}
    fields = {name.casefold() for part in (parts.query, parts.fragment)
              for name, _ in parse_qsl(part, keep_blank_values=True)}
    if (parts.scheme != 'https' or not parts.hostname or parts.username is not None or
            parts.password is not None or fields & sensitive or re.search(r'[\s<>\\]', value)):
        raise ValueError(f'Check URL on {parts.hostname}')
    return value


def source_links(urls):
    parts = []
    for u in unique(urls):
        domain = urlsplit(safe_url(u)).hostname.removeprefix('www.')
        host = {'xiaohongshu.com': '小红书', 'nowcoder.com': '牛客', 'arxiv.org': 'arXiv',
                'github.com': 'GitHub', 'maimai.cn': '脉脉', 'zhuanlan.zhihu.com': '知乎'}.get(domain, domain)
        label = f'{host} · {u.split("/abs/")[1]}' if host == 'arXiv' and '/abs/' in u else host
        if len(urls) > 1 and label == host:
            label += f' {len(parts) + 1}'
        target = u.replace('(', '%28').replace(')', '%29')
        parts.append(f'[{label}]({target})')
    return ' · '.join(parts)


def clean(s):
    return '\n'.join(x.rstrip() for x in s.strip().splitlines())


def check_path(p):
    if p.is_absolute() or '..' in p.parts or p.drive:
        raise ValueError(f'Unsafe relative path {p}')
    return p


def load(handbook):
    plan = json.loads(read(HERE / 'topics.json'))
    if list(plan) != [k for _, cats in GROUPS for k in cats]:
        raise ValueError('Category plan and groups differ')
    fixes = {r['id']: r['refs'] for r in rows(BANK / 'reviewed_topic_fixes.jsonl')}
    questions, topics, location = {}, {}, {}
    digest = hashlib.sha256()
    for slug, section in plan.items():
        source = BANK / 'authored' / (slug + '.jsonl')
        # Hash normalized text so the same checkout works with LF or CRLF.
        digest.update(read(source).encode('utf-8'))
        pending = {}
        for entry in rows(source):
            key = entry['id']
            if key in pending or key in questions or not re.fullmatch('q[0-9]+', key):
                raise ValueError(f'Duplicate or malformed ID {key}')
            pending[key] = entry
        for i, topic in enumerate(section['topics'], 1):
            key = f'{slug}:{i:02d}'
            topic['path'] = check_path(SECTION / section['folder'] / topic['file'])
            topic['slug'] = slug
            topic['keys'] = []
            if topic['reading']:
                note = check_path(Path(topic['reading'][0]))
                if not (handbook / note).is_file():
                    raise FileNotFoundError(note)
            topics[key] = topic
            for pair in topic['questions']:
                qid, level = pair.split(':')
                if qid not in pending:
                    raise ValueError(f'Unassigned, moved or repeated question {qid} in {key}')
                item = pending.pop(qid)
                # Do not present untraceable interview prompts as verified quotes.
                if not item.get('sources'):
                    item['title'] = item['title'].removeprefix('真题：')
                # Double underscores around a Python method are Markdown emphasis.
                if qid == 'q6420':
                    for field in ('title', 'kaodian'):
                        item[field] = re.sub(r'(?<!`)__call__(?!`)', '`__call__`', item[field])
                if not all(item[f].strip() for f in ('title', 'answer', 'framework', 'kaodian', 'followup')):
                    raise ValueError(f'Empty question field in {qid}')
                if item['freq'] not in range(1, 6):
                    raise ValueError(qid)
                item['level'] = LEVELS[level]
                item['refs'] = unique(fixes.get(qid, []))
                item['origin'] = unique(v['url'] for v in item.get('sources', []))
                questions[qid] = item
                location[qid] = key
                topic['keys'].append(qid)
            if not topic['keys']:
                raise ValueError(f'Empty topic {key}')
        if pending:
            raise ValueError(f'Assign new questions in {slug}: {sorted(pending)}')
    if len({str(t['path']).casefold() for t in topics.values()}) != len(topics):
        raise ValueError('Duplicate paths')
    for key, t in topics.items():
        if t['related'] == key or t['related'] not in topics:
            raise ValueError(f'See also: {key}')
    digest.update(read(BANK / 'reviewed_topic_fixes.jsonl').encode('utf-8'))
    return plan, topics, questions, location, digest.hexdigest()[:12]


def question(item):
    qid = item['id']
    title = item['title']
    answer = clean(item['answer']).removeprefix('**回答：**').lstrip()
    if qid == 'q2997':
        answer = re.sub(r'</?(?:context|question)>', lambda m: chr(96) + m[0] + chr(96), answer)
    sources = []
    if item['refs']:
        sources.append('**技术参考**　' + source_links(item['refs']))
    if item['origin']:
        sources.append('**题目出处**　' + source_links(item['origin']))
    if not sources:
        sources.append('**来源待补**　暂缺可追溯的原帖和技术参考链接。')
    elif not item['refs']:
        sources.append('**技术参考待补**')
    # A short, unique heading keeps existing #q... links stable when a title changes.
    return [
        f'## {qid}', '', f'**{title}**', '',
        f'**难度** {item["level"]}　·　**频次** {item["freq"]}/5　·　[回到题单](#题单)', '',
        '### 考点', '', clean(item['kaodian']), '',
        '### 答题思路', '', clean(item['framework']), '',
        '### 参考答案', '', answer, '',
        '### 面试追问', '', clean(item['followup']), '',
        '### 参考资料', '', '\n\n'.join(sources), '',
    ]


def topic_page(topic, topics, questions):
    page = topic['path']
    neighbors = [t for t in topics.values() if t['slug'] == topic['slug']]
    pos = neighbors.index(topic)
    nav = [link(page, MAIN, '全部分类'), link(page, page.parent / 'README.md', page.parent.name[3:])]
    other = topics[topic['related']]
    links = [link(page, other['path'], other['title'])]
    if topic['reading']:
        path, title = topic['reading']
        links.insert(0, link(page, Path(path), title))
    lines = ['# ' + topic['title'], '', ' / '.join(nav), '', topic['goal'], '',
             '**关联阅读**　' + ' · '.join(links), '',
             '## 题单', '', f'本专题共 {len(topic["keys"])} 题。先看问题，试着独立作答，再点击题号核对思路和答案。', '',
             '| 题号 | 难度 | 问题 |', '|---|---|---|']
    for qid in topic['keys']:
        item = questions[qid]
        title = item['title'].replace('|', r'\|')
        lines.append(f'| [{qid}](#{qid}) | {item["level"]} | {title} |')
    lines.append('')
    for qid in topic['keys']:
        lines += question(questions[qid])
    nav = [link(page, page.parent / 'README.md', '返回分类')]
    if pos:
        prev = neighbors[pos - 1]
        nav.insert(0, link(page, prev['path'], '上一专题 · ' + prev['title']))
    if pos + 1 < len(neighbors):
        nxt = neighbors[pos + 1]
        nav.append(link(page, nxt['path'], '下一专题 · ' + nxt['title']))
    return lines + ['---', '', '　/　'.join(nav)]


def category_page(section, questions):
    page = SECTION / section['folder'] / 'README.md'
    keys = [q for t in section['topics'] for q in t['keys']]
    counts = Counter(questions[k]['level'] for k in keys)
    stats = ' · '.join(f'{v} {counts[v]}' for v in LEVELS.values() if counts[v])
    lines = ['# ' + section['folder'][3:], '',
             link(page, MAIN, '题库首页') + ' / ' + link(page, LOOKUP, '按题号查找'), '',
             f'**{len(keys)} 题**　{stats}', '', '| 专题 | 题数 | 复习时先想一想 |', '|---|---:|---|']
    for topic in section['topics']:
        lines.append(f'| {link(page, topic["path"], topic["title"])} | {len(topic["keys"])} | {topic["goal"]} |')
    return page, lines


def render(handbook):
    plan, topics, questions, location, digest = load(handbook)
    output = {}

    def save(path, lines):
        if path in output:
            raise ValueError(path)
        output[path] = ('\n'.join(lines).rstrip() + '\n').encode('utf-8')

    def jump(page, qid, label=None):
        return link(page, topics[location[qid]]['path'], label or qid, '#' + qid)

    for t in topics.values():
        save(t['path'], topic_page(t, topics, questions))
    for section in plan.values():
        save(*category_page(section, questions))
    cs = re.sub(r'\bq[0-9]+\b', lambda m: jump(CS, m[0]), read(HERE / 'cs336.md.in'))
    save(CS, cs.splitlines())
    index = ['# 题号索引', '', '[返回题库](README.md)', '',
             '按原题号查找。用浏览器或编辑器的页面查找输入题号或关键词，点击题号打开题目。', '']
    last = None
    for qid in sorted(questions, key=lambda k: (int(k[1:]), k)):
        group = int(qid[1:]) // 500
        if last != group:
            index += ['', f'## {group * 500}–{group * 500 + 499}', '']
            last = group
        index.append('- ' + jump(LOOKUP, qid) + '　' + questions[qid]['title'])
    save(LOOKUP, index)
    total = len(questions)
    sourced = sum(bool(item['refs']) for item in questions.values())
    unlinked = sum(not (item['origin'] or item['refs']) for item in questions.values())
    lines = ['# AI 面试题库', '', '[手册首页](../README.md) · [题号索引](题号索引.md) · [CS336 面试复盘](CS336面试复盘.md)', '',
             f'**{total:,} 题 · {len(plan)} 个分类 · {len(topics)} 个专题**', '',
             '先从专题题单里选一道题，试着用一分钟讲清关键机制和适用条件。点击题号核对答题思路和参考答案，再用面试追问检验自己能否把结论用到新场景。', '',
             '## 从一条面试追问开始', '']
    routes = [
        ('推理服务', [('q6612','缓存命中一定更快吗？'), ('q6613','设计对照实验'), ('q6400','判断何时分离预填充和解码'), ('q6706','排查 P99 毛刺')]),
        ('算子优化', [('q3821','在线 Softmax 为什么等价？'), ('q3884','估算分块访存量'), ('q3774','验证训练收益')]),
        ('多模态', [('q1053','图像如何进入语言模型？'), ('q8507','解释混合序列的位置编码'), ('q1328','选择图文检索方案'), ('q7652','把证据交给智能体')]),
        ('应用工程', [('q1072','召回不全怎么排查？'), ('q0004','处理工具失败'), ('q3499','设计离线评测'), ('q0010','上线验证')]),
    ]
    for label, pairs in routes:
        lines += ['- **' + label + '**　' + ' → '.join(jump(MAIN, qid, text) for qid, text in pairs)]
    for group, slugs in GROUPS:
        count = sum(len(t['keys']) for slug in slugs for t in plan[slug]['topics'])
        lines += ['', f'## {group} · {count:,} 题', '', '| 分类 | 专题 | 题数 | 从这里开始 |', '|---|---:|---:|---|']
        for slug in slugs:
            entry = plan[slug]
            ts = entry['topics']
            label = link(MAIN, SECTION / entry['folder'] / 'README.md', entry['folder'][3:])
            first = link(MAIN, ts[0]['path'], ts[0]['title'])
            lines += [f'| {label} | {len(ts)} | {sum(len(t["keys"]) for t in ts)} | {first} |']
    lines += ['', '## 怎样阅读这些标注', '',
              '- **难度**按题面要求估计。基础侧重原理和单点比较，进阶涉及机制推演或取舍，挑战涉及复杂实现、量化推导或综合排障。',
              '- **频次**沿用原题库的 1–5 级标记，仅供安排复习顺序。题目经过整理、补充或改写，不能据此推断公司的实际出题概率。',
              '- **题目出处**指原题附带的来源。**技术参考**来自逐题修订记录，用于回查论文、文档和实现。具体结论还需核对原文版本与实验条件。',
              f'- 共 {sourced:,} 题附技术参考，{total - sourced - unlinked:,} 题仅有题目出处，{unlinked:,} 题两类链接都缺，标有“来源待补”。',
              '- 提交勘误时，建议给出题号、疑问、适用版本和可复核的依据。', '',
              f'资料来自 interview-memory 的正式结构化题库和逐题修订记录。源数据指纹（统一换行后计算）`{digest}`。']
    save(MAIN, lines)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handbook', type=Path, required=True, help='Path to the handbook checkout')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Compare without writing')
    mode.add_argument('--output', type=Path, help='Generate in a new staging directory')
    mode.add_argument('--update', action='store_true', help='Update generated pages in a clean Git working tree')
    args = parser.parse_args()
    home = args.handbook.resolve()
    if not (home / MAIN).is_file():
        parser.error('Expected an existing handbook checkout')
    pages = render(home)
    dest = args.output.resolve() if args.output else home
    if args.output:
        dest.mkdir(parents=True, exist_ok=False)
    else:
        actual = {p.relative_to(home) for p in (home / SECTION).rglob('*') if p.is_file()}
        if actual - pages.keys():
            parser.error('Review unexpected or retired pages before updating: ' + str(sorted(actual - pages.keys())[:5]))
    if args.update:
        import subprocess
        if subprocess.check_output(['git', '--no-optional-locks', '-C', str(home), 'status', '--porcelain', '--', str(SECTION)]):
            parser.error('Uncommitted changes in the question bank. Use --output for a comparison.')
    changed = []
    for path, data in pages.items():
        file = dest / path
        if file.resolve() != file or not file.is_relative_to(dest / SECTION):
            raise ValueError(f'Unexpected output path {file}')
        if not file.exists() or file.read_bytes() != data:
            changed.append(path)
            if not args.check:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
    print(f'{len(pages)} pages, {len(changed)} differences')
    if args.check and changed:
        raise SystemExit('\n'.join(map(str, changed[:15])))


if __name__ == '__main__':
    main()
