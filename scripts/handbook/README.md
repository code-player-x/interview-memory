# 手册题库维护

手册收录 Markdown 笔记和配套图片。这里维护选题、归类、难度、学习资料链接和生成逻辑。运行脚本需要独立的学习手册工作区，其中应包含现有题库首页以及专题引用的笔记。下例假设手册与 interview-memory 在同一父目录。请在 interview-memory 根目录使用 Python 3.11 或更新版本运行下列命令。

## 文档格式

每题用独立二级标题（例如 `## q6518`）定位，题干另起一段加粗。标题中只放题号，修改题干时索引和旧链接仍可沿用。每个专题的题单用同名二级标题，其他内容按考点、答题思路、参考答案、面试追问和参考资料顺序呈现。保持纯 Markdown 格式，正文中作为技术示例的标签使用行内代码或代码块。

## 题目配图

若手册含有 `07-面试题库/visual-notes/`，导出时按 `progress.json` 的原题号读取已完成的笔记。A 类把一份 Mermaid 代码块直接放在参考答案开头。B 类从同名笔记读取图片说明，用相对路径引用 `images/` 中的 PNG。C 类保持原文。修改配图时请维护独立笔记和图片，再重新导出，避免下次更新时覆盖手工改动。

可视化目录由独立任务维护，导出器仅读取该目录。在题库根目录下，带有 `progress.json` 且不属于题库分类的目录视为独立批处理结果。导出器会跳过这些目录，仍会提示核对题库分类中多出的文件和已撤下的旧页。独立预览目录只包含生成的 Markdown，查看插图时须保留原手册中可视化目录的相对位置。首次在无配图的手册中运行时仍可导出纯文本版本。已有图解若缺少对应的完成记录，工具会列出题号并停止写入。请核对配图清单，确实改为口诀的题目应标为已完成的 C 类。

## 检查本地手册

```powershell
$handbook = (Resolve-Path -LiteralPath '..\AI学习').Path
python -B -X utf8 scripts/handbook/export.py --handbook $handbook --check
python -B -X utf8 scripts/handbook/backlinks.py --handbook $handbook --check
```

第一条检查整个题库能否从本地源文件逐字节复现。第二条核对笔记和目录里的配套练习入口。两条命令都只读，发现差异时返回非零退出码。检查不访问外网，无法判断外链可用性或答案是否正确。

## 更新内容

1. 在 `crawler/questions_v2/authored` 的正式分类文件里维护题目、答案、追问、频次和出处。技术参考从 `reviewed_topic_fixes.jsonl` 按题号提取。保留原题号和前导零。
2. 在 `topics.json` 里维护专题和题目顺序。每个选中分类的每道题都要出现且仅出现一次。形如 `q6400:3` 的条目表示题号和估计难度，1、2、3 分别对应基础、进阶、挑战。每个专题的 `related` 指向分类内序号，`reading` 填手册相对路径和名称，无合适材料时填 `null`。调整专题顺序时请复核关联目标。
3. 修改复盘练习时编辑 `cs336.md.in`。新增分类时同步更新 `export.py` 的 `GROUPS`。题目增减或路径变化后，复核手册首页的数量和各章目录的分类链接。
4. 先导出到新目录，用检查命令列出有差异的生成页。下例复制预览所需的 PNG，并演示如何单独比较一篇专题，避免把独立维护的笔记和日志误报成删除。跨章链接需放回手册后使用。

```powershell
$preview = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
python -B -X utf8 scripts/handbook/export.py --handbook $handbook --output $preview
if ($LASTEXITCODE -ne 0) { throw '预览生成失败' }
$images = Join-Path $handbook '07-面试题库\visual-notes\images'
if (Test-Path -LiteralPath $images) {
    $assets = New-Item -ItemType Directory -Path (Join-Path $preview '07-面试题库\visual-notes')
    Copy-Item -LiteralPath $images -Destination $assets.FullName -Recurse
}
$topic = '07-面试题库\06-分布式训练与集合通信\04-张量并行与流水线训练.md'
git diff --no-index -- (Join-Path $handbook $topic) (Join-Path $preview $topic)
```

5. 核对手册中已有的改动并保存。题库工作区干净时可更新。出现待移除的旧路径时，导出器会停下，先检查旧页是否有需要保留的内容。第二条命令按“配套面试题”二级标题识别练习区，只更新仍有关联且格式匹配的列表或表格。失去关联时会列出相应文件，原文保留，供手动核对。个人笔记请写在其他章节。书稿和逐字稿的练习入口位于相应目录页。

```powershell
python -B -X utf8 scripts/handbook/export.py --handbook $handbook --update
if ($LASTEXITCODE -eq 0) {
    python -B -X utf8 scripts/handbook/backlinks.py --handbook $handbook --update
}
```

更新后重新执行两项检查，抽查渲染后的题号跳转、参考答案与练习入口。源数据指纹取选中分类和逐题修订记录按顺序拼接后的 SHA-256 前 12 位，使用 UTF-8 编码并统一换行为 LF。旧版面经和迁移记录不参与导出。
