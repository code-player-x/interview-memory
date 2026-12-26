// 前端逻辑：题库 / 练习 / 错题本 / 复习 / 热力图 / 设置
// 全部通过 fetch 调用后端 API。设计目标：复刻面试题库浏览体验 + 保留原有记忆训练能力。

function escapeHtml(s) {
  return (s == null ? "" : String(s)).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}
function escapeRegExp(s) {
  return String(s).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
function splitKeywords(kw) {
  if (!kw) return [];
  return String(kw).split(/[,，]/).map(x => x.trim()).filter(Boolean);
}
function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
async function requestJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const detail = typeof error.detail === "string" ? error.detail : "HTTP " + response.status;
    const err = new Error(detail);
    err.status = response.status;
    throw err;
  }
  return response.status === 204 ? null : response.json();
}
function newRequestId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  // Idempotency identifiers are not credentials; also support non-secure LAN origins.
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, char => {
    const value = Math.floor(Math.random() * 16);
    return (char === "x" ? value : (value & 3) | 8).toString(16);
  });
}
function diffMeta(d) {
  if (d <= 2) return { label: "简单", cls: "easy" };
  if (d === 3) return { label: "中等", cls: "medium" };
  return { label: "困难", cls: "hard" };
}
function tagsHtml(tags) {
  if (!tags) return "";
  return tags.split(",").filter(t => t.trim()).map(t =>
    "<span class='tag'>" + escapeHtml(t.trim()) + "</span>"
  ).join("");
}

// 大厂面经平台集合（命中则题目卡片展示平台来源）
const BIG_COMPANIES = new Set([
  "字节", "字节跳动", "抖音", "TikTok",
  "美团", "阿里", "阿里巴巴", "蚂蚁", "蚂蚁金服", "淘宝", "天猫", "支付宝",
  "腾讯", "微信", "QQ",
  "百度",
  "京东",
  "滴滴", "DiDi",
  "快手",
  "拼多多", "PDD",
  "华为", "Huawei",
  "小米", "Xiaomi",
  "小红书", "RedBook",
  "蔚来", "NIO",
  "网易", "NetEase",
  "Bilibili", "哔哩哔哩", "B站",
  "携程", "Ctrip",
  "猿辅导", "作业帮", "知乎",
  "Shopee", "虾皮",
  "Google", "Amazon", "Meta", "Facebook", "Apple", "Microsoft"
]);

function isBigCompany(platform) {
  if (!platform) return false;
  const p = String(platform).toLowerCase();
  for (const c of BIG_COMPANIES) {
    if (p.includes(c.toLowerCase())) return true;
  }
  return false;
}

function companyName(platform) {
  if (!platform) return "";
  const p = String(platform).toLowerCase();
  for (const c of BIG_COMPANIES) {
    if (p.includes(c.toLowerCase())) return c;
  }
  return platform;
}

// 题目卡片 tag 精简：难度徽章 + 分类 +（大厂来源）+ 剩余关键字，最多 4 个
function curatedTagsHtml(category, platform, tags, max) {
  max = max || 4;
  const used = new Set();
  const out = [];
  if (category) {
    out.push("<span class='tag'>" + escapeHtml(category) + "</span>");
    used.add(category);
  }
  if (platform && isBigCompany(platform)) {
    const name = companyName(platform);
    if (!used.has(name)) {
      out.push("<span class='tag company'>" + escapeHtml(name) + "</span>");
      used.add(name);
    }
  }
  if (tags) {
    tags.split(",").map(t => t.trim()).filter(Boolean).forEach(t => {
      if (used.has(t) || out.length >= max) return;
      out.push("<span class='tag'>" + escapeHtml(t) + "</span>");
      used.add(t);
    });
  }
  return out.join("");
}

// 依赖无关的轻量 Markdown 渲染：图片 / 链接 / 行内代码 / 加粗 / 换行。
// 先分词再转义；同源路径只允许上传的图片文件。
function _safeUrl(u) {
  const url = u.trim();
  return /^(https?:|data:image\/)/i.test(url) ||
    /^\/data\/images\/[a-f0-9]{32}\.(png|jpe?g|gif|webp|svg|bmp)$/i.test(url)
    ? url : "#";
}
function _resolveAssetUrl(url) {
  if (!url || url === "#") return url;
  const bridge = globalThis.InterviewMobile;
  if (bridge && typeof bridge.getServerUrl === "function" && typeof bridge.resolveUrl === "function") {
    const base = bridge.getServerUrl();
    if (base) return bridge.resolveUrl(url);
  }
  return url;
}
// 残缺链接：URL 部分为空或缺失（飞书导入时大量 [text]( 被截断），但意图是链接。
// 两种形态：[text]() / [text]( ) —— 空 URL + 闭合括号
//          [text]($ / [text](\n —— 没有 URL 也没有闭合括号，到行/字符串末尾
function renderInlineMarkdown(text) {
  return renderSafeInline(String(text ?? "").replace(/\r?\n+/g, " "));
}

function renderSafeInline(text, keywords, lineBreaks = false) {
  const raw = String(text ?? "");
  const words = [...new Set((keywords || []).map(word => String(word).trim()).filter(Boolean))]
    .sort((a, b) => b.length - a.length);
  const keywordPattern = words.length ? new RegExp(words.map(escapeRegExp).join("|"), "g") : null;
  const highlighted = value => {
    if (!keywordPattern) return escapeHtml(value);
    let result = "", last = 0;
    for (const match of value.matchAll(keywordPattern)) {
      result += escapeHtml(value.slice(last, match.index)) + "<mark class='kw'>" + escapeHtml(match[0]) + "</mark>";
      last = match.index + match[0].length;
    }
    return result + escapeHtml(value.slice(last));
  };
  const plain = value => lineBreaks ? highlighted(value).replace(/\r?\n/g, "<br>") : highlighted(value);
  const pattern = /`([^`]+)`|!\[([^\]\n]*)\]\(([^)\s]+)\)|\[([^\]\n]+)\]\(([^)\s]+)\)|\*\*([^*]+)\*\*|\[([^\]\n]{2,200})\]\([ \t]*(?:\)|$)/gm;
  let result = "", last = 0;
  for (const match of raw.matchAll(pattern)) {
    result += plain(raw.slice(last, match.index));
    if (match[1] !== undefined) result += "<code class='md-code'>" + escapeHtml(match[1]) + "</code>";
    else if (match[2] !== undefined) result += "<img class='md-img' src='" + escapeHtml(_resolveAssetUrl(_safeUrl(match[3]))) + "' alt='" + escapeHtml(match[2]) + "' loading='lazy'>";
    else if (match[4] !== undefined) result += "<a class='md-link' href='" + escapeHtml(_resolveAssetUrl(_safeUrl(match[5]))) + "' target='_blank' rel='noopener noreferrer'>" + renderSafeInline(match[4], keywords, lineBreaks) + "</a>";
    else if (match[6] !== undefined) result += "<strong>" + renderSafeInline(match[6], keywords, lineBreaks) + "</strong>";
    else {
      const label = escapeHtml(match[7]);
      result += "<a class='md-link md-link-broken' href='#' data-q='" + label +
        "' title='链接 URL 缺失，点击用百度搜索：&#10;" + label + "'>" + plain(match[7]) + "</a>";
    }
    last = match.index + match[0].length;
  }
  return result + plain(raw.slice(last));
}

function _renderTextBlocks(text, keywords) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const listItem = line => /^(\s*)(?:(\d+)[.)]|([-*+]))\s+(.+)$/.exec(line);
  const output = [];
  let i = 0;
  while (i < lines.length) {
    if (!lines[i].trim()) { i++; continue; }
    const first = listItem(lines[i]);
    if (first) {
      const ordered = Boolean(first[2]), indent = first[1].length;
      const tag = ordered ? "ol" : "ul", items = [];
      while (i < lines.length) {
        const match = listItem(lines[i]);
        if (!match || match[1].length !== indent || Boolean(match[2]) !== ordered) break;
        const body = [match[4]];
        i++;
        while (i < lines.length) {
          if (!lines[i].trim()) {
            let next = i + 1;
            while (next < lines.length && !lines[next].trim()) next++;
            const following = next < lines.length ? listItem(lines[next]) : null;
            if (following && following[1].length === indent && Boolean(following[2]) === ordered) {
              i = next;
              break;
            }
            if (next < lines.length && lines[next].search(/\S/) > indent) {
              body.push(""); i++; continue;
            }
            break;
          }
          if (lines[i].search(/\S/) <= indent) break;
          body.push(lines[i].slice(Math.min(indent + 2, lines[i].search(/\S/))));
          i++;
        }
        items.push("<li>" + _renderTextBlocks(body.join("\n"), keywords) + "</li>");
      }
      output.push("<" + tag + " class='md-list'" + (ordered ? " start='" + Number(first[2]) + "'" : "") + ">" + items.join("") + "</" + tag + ">");
      continue;
    }
    const paragraph = [];
    while (i < lines.length && lines[i].trim() && !listItem(lines[i])) paragraph.push(lines[i++]);
    const raw = paragraph.join("\n");
    const content = renderSafeInline(raw, keywords, true);
    const section = /^\*\*[^*\n]+\*\*$/.test(raw);
    output.push("<p class='" + (section ? "md-section" : "md-p") + "'>" + content + "</p>");
  }
  return output.join("");
}

// 启发式：把「连续 2+ 行、每行以 ≥4 空格/Tab 缩进、且含代码特征、无中文标点」的段落
// 包成 ``` 围栏，便于统一渲染为高亮代码块（飞书导入的纯文本代码题也能识别）。
function _wrapIndentedCode(text) {
  return text.replace(/```[\s\S]*?(?:```|(?![\s\S]))|((?:^[ \t]{4,}.*(?:\r?\n|$)){2,})/gm, (block, indented) => {
    if (!indented) return block;
    const looksLikeCode = /(func\s|package\s|import\s|class\s|def\s|return\s|=>|var\s|let\s|const\s|if\s|for\s|while\s|#include|public\s|private\s|protected\s|<\?php|print\(|console\.|system\.|SELECT\s|INSERT\s|UPDATE\s|DELETE\s|CREATE\s|FROM\s|echo\s)/i.test(block)
      && !/[，。；：！？、（）《》「」]/u.test(block);
    if (!looksLikeCode) return block;
    const lang = /(func\s|package\s|import\s|var\s|\bgo\b)/i.test(block) ? "go"
               : /(def\s|import\s|print\(|self\.)/i.test(block) ? "python"
               : /(class\s|public\s|private\s|#include|System\.|@Override)/i.test(block) ? "java"
               : /(<\?php|echo\s|\$[a-zA-Z_])/i.test(block) ? "php"
               : /(function\s|const\s|let\s|=>|console\.|document\.)/i.test(block) ? "javascript"
               : /(SELECT\s|INSERT\s|UPDATE\s|DELETE\s|CREATE\s|FROM\s|WHERE\s)/i.test(block) ? "sql"
               : "";
    return "```" + lang + "\n" + block.replace(/[ \t]+$/gm, "") + "\n```";
  });
}

// 启发式：识别「零缩进 / 无围栏」的纯文本代码段（典型：手写代码题的参考答案）。
// 规则：
//   - 累积行：code 强信号 / blank 空行 / ambiguous 模糊行（保留作缓冲不计入 codeCount，避免"代码+描述"被截断）
//   - codeCount >= 3 时整段包成 ```lang 围栏
//   - 遇到中文段落（cn）立即结束 buf 并原样输出该行
//   - 已有 ``` 围栏的行整段原样跳过，避免被再次识别
function _wrapUnindentedCode(text) {
  // 含中文 = 段落分隔（结束当前代码段）
  const hasCN = (s) => /[\u4e00-\u9fff]/.test(s);
  // 判断单行「是否像代码」（启发式）
  // 返回值：
  //   "code"       强信号行（计入 codeCount）
  //   "blank"      空行（保留作段内分隔，不计入 codeCount）
  //   "ambiguous"  模糊行（如纯英文段落，保留在 buf 内但不计入 codeCount；避免"代码+描述"被截断）
  //   "cn"         中文段落（立即结束 buf）
  const looksCodeLine = (s) => {
    const t = s.trim();
    if (!t) return "blank";
    // 注释行（// 行内 / # Python / -- SQL / /* 块注释起始）即使含中文也不算段落分隔
    // 注意：不要把 markdown 加粗 **xx** 误判成注释，所以 * 单独不识别
    if (/^\s*(\/\/|#\s|--\s|\/\*)/.test(t)) return "code";
    // 优先识别 SQL 关键字开头：即使后面有中文表名/字段名（"FROM 表名;"）
    // 也算 code，不要被 hasCN 误判为段落分隔
    if (/^(SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|TRUNCATE|EXPLAIN|DESCRIBE|SHOW|GRANT|REVOKE|COMMIT|ROLLBACK|BEGIN|START|VALUES|FIELDS|LINES|TERMINATED|ENCLOSED|OPTIONALLY|FROM|WHERE|GROUP|ORDER|HAVING|LIMIT|OFFSET|JOIN|UNION|INTO|ON|USING|AS|AND|OR|NOT|NULL|DEFAULT|PRIMARY|KEY|INDEX|CONSTRAINT|REFERENCES)\b/i.test(t)) return "code";
    // 剥掉行尾 // / # / -- 注释后再判断是否含中文
    const withoutTailComment = t.replace(/(\s\/\/.*|\s#.*|\s--.*)$/, "").trim();
    if (hasCN(withoutTailComment)) return "cn";
    // 强代码信号
    if (/^(func|package|import|def|class|return|var|const|let|for|if|else|while|switch|case|default|defer|go|wg\.|fmt\.|println|print\(|print\s|console\.|echo\s|<\?php|#include|@interface|@protocol|wg\.Add|wg\.Done|wg\.Wait|ch\s*<-|->\s*ch|:=|^\s*[}\])\]]\s*$|^\s*[{}\[\(]\s*$)/i.test(t)) return "code";
    if (/^[{}\[\]()]/.test(t)) return "code";
    if (/^[a-zA-Z_]\w*\s*[:=]/.test(t)) return "code";
    if (/^[a-zA-Z_]\w*\(/.test(t)) return "code";
    if (/^[a-zA-Z_][\w.]*\.\w+\s*\(/.test(t)) return "code";
    if (/^[a-zA-Z_]\w*\.\w+/.test(t)) return "code";
    return "ambiguous";
  };
  // 探测语言
  const detectLang = (block) => {
    if (/(func\s|package\s|import\s|\bgo\b|:=|wg\.|ch\s*<-)/i.test(block)) return "go";
    if (/(def\s|import\s|self\.|print\(|__init__|:\s*$)/i.test(block)) return "python";
    if (/(class\s|public\s|private\s|#include|System\.|@Override|@interface|@protocol)/i.test(block)) return "java";
    if (/(<\?php|echo\s|\$[a-zA-Z_])/i.test(block)) return "php";
    if (/(function\s|const\s|let\s|=>|console\.|document\.|require\(|module\.)/i.test(block)) return "javascript";
    if (/(SELECT\s|INSERT\s|UPDATE\s|DELETE\s|CREATE\s|FROM\s|WHERE\s)/i.test(block)) return "sql";
    if (/(<\s*template|<\s*div|<\s*span|class=")/i.test(block)) return "html";
    if (/(<\?xml|<\s*[a-zA-Z]+:[a-zA-Z]+)/i.test(block)) return "xml";
    return "";
  };

  let result = text;
  // 单轮扫描：处理"零缩进纯文本代码"已经够；多轮会导致 ``` 围栏被再次识别为代码
  // 遇到 ``` 围栏行整段跳过，避免被误判
  const lines = result.split("\n");
  const out = [];
  let buf = []; // 累积行（code/blank/ambiguous 都进）
  let codeCount = 0; // 强信号行计数（决定是否真包成围栏）
  let inFence = false; // 是否在已有 ``` 围栏内
  const flush = () => {
    if (codeCount >= 2) {
      const start = buf.findIndex(line => line.trim());
      let end = buf.length;
      while (end > start && !buf[end - 1].trim()) end--;
      for (let i = 0; i < start; i++) out.push(buf[i]);
      const block = buf.slice(start, end).join("\n");
      out.push("```" + detectLang(block) + "\n" + block + "\n```");
      for (let i = end; i < buf.length; i++) out.push(buf[i]);
    } else if (buf.length) {
      out.push(buf.join("\n"));
    }
    buf = [];
    codeCount = 0;
  };
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    if (/^\s*```/.test(ln)) {
      flush();
      inFence = !inFence;
      out.push(ln);
      continue;
    }
    if (inFence) {
      out.push(ln);
      continue;
    }
    const c = looksCodeLine(ln);
    if (c === "code") {
      buf.push(ln);
      codeCount++;
    } else if (c === "blank" || c === "ambiguous") {
      // 空行/模糊行：累积到 buf 但不计数（让"代码+描述"不被截断）
      buf.push(ln);
    } else {
      // "cn" 中文段落：立即结束 buf
      flush();
      out.push(ln);
    }
  }
  flush();
  return out.join("\n");
}

// 注意：lang 接受任意非换行字符（包括空格、+、- 等），让 ```Plain Text / ```c++ / ```objective-c 等都生效。
// 之前用 \w* 会把含空格的 lang 漏识别，导致下一个空 lang 围栏被错认成"开"，吞掉中间正文。
const _FENCE = /```([^\n]*)\r?\n([\s\S]*?)```/g;

// 把「1) xxx；2) xxx；3) xxx；4) ...」这种中文括号编号一整段，
// 自动拆成美观的 <ol class="md-pretty"> 块（每条独立成行，绕开 markdown）。
// 规则：
//   - 必须 ≥3 个连续编号（1,2,3... 顺序连续）才拆
//   - 编号格式：1) / 1. / 1、 / 1: / 1： 都识别
//   - 分隔符：上一项结尾必须是 ；;。!！?？ 或行首；禁止逗号（太容易误伤）
//   - 跳过 ``` 围栏区和行内代码
// 私有区占位符字符（和原 _FENCE 占位符保持一致）
const _P1 = "";

function _beautifyAnswer(text, _P0) {
  // 抽离围栏 + 行内代码（占位符隔离，避免被正则误识）
  const fences = [];
  text = text.replace(/```[\s\S]*?```/g, (m) => { fences.push(m); return _P0 + "K" + (fences.length - 1) + _P1; });
  const codes = [];
  text = text.replace(/`[^`\n]+`/g, (m) => { codes.push(m); return _P0 + "C" + (codes.length - 1) + _P1; });

  // 把占位符还原为原始围栏/行内代码（用于列表项 content 还原）
  const _restorePh = (s) => s
    .replace(new RegExp(_P0 + "K(\\d+)" + _P1, "g"), (m, i) => fences[+i] != null ? fences[+i] : m)
    .replace(new RegExp(_P0 + "C(\\d+)" + _P1, "g"), (m, i) => codes[+i] != null ? codes[+i] : m);

  // 匹配：(起始分隔符)(编号)(括号)(内容)，内容到下一编号前
  // 起始：^ 或 ；;。!！?？：\n（中文冒号也常见于"关键要素：1) ..."）
  // 编号括号：) / . / 、 / : / ：
  // 结束：下一编号前 或 串尾
  const SEQ_RE = /(?:^|[；;。！!？?：])[ \t]*(\d+)[ \t]*[\)\.、:：][ \t]*([^\r\n]+?)(?=(?:[；;。！!？?：][ \t]*\d+[ \t]*[\)\.、:：])|\r?$)/gm;
  const ranges = []; // {start, end, items:[{num,content}]}
  let m;
  while ((m = SEQ_RE.exec(text)) !== null) {
    const matchStart = m.index;
    const matchEnd = matchStart + m[0].length;
    const headChar = text.slice(matchStart, matchStart + 1);
    const tailChar = text.slice(matchEnd - 1, matchEnd);
    if (headChar === _P0 || tailChar === _P0) continue;
    const num = parseInt(m[1], 10);
    // 先把 content 里的占位符还原成原文（含 `` `code` `` 和围栏），再存入 items。
    // 否则后续 renderMarkdown 步骤 4 的 _MD_CODE 永远碰不到被吃掉的 `` `code` ``。
    const content = _restorePh(m[2].trim());
    const cur = ranges.length ? ranges[ranges.length - 1] : null;
    if (cur && cur.end === matchStart && num === cur.items[cur.items.length - 1].num + 1) {
      cur.items.push({ num, content });
      cur.end = matchEnd;
    } else if (num === 1) {
      // 起始必须是 1；半截不收
      ranges.push({ start: matchStart, end: matchEnd, items: [{ num, content }] });
    }
  }
  const valid = ranges.filter(r => {
    if (r.items.length < 3) return false;
    for (let i = 0; i < r.items.length; i++) if (r.items[i].num !== i + 1) return false;
    return true;
  });
  valid.sort((a, b) => b.start - a.start);
  let out = text;
  valid.forEach((r, vi) => {
    // content 不在此处 escapeHtml，由调用方在最终统一处理（避免双重转义）
    out = out.slice(0, r.start) + _P0 + "L" + vi + _P1 + out.slice(r.end);
  });
  out = _restorePh(out);
  return { out, valid, count: valid.length };
}

// 语法高亮（highlight.js 可用时在字符串阶段内联高亮，调用方零改动）
function _highlightCode(code, lang) {
  try {
    if (window.hljs) {
      if (lang && hljs.getLanguage(lang)) return hljs.highlight(code, { language: lang }).value;
      return hljs.highlightAuto(code).value;
    }
  } catch (e) {}
  return escapeHtml(code);
}

async function writeClipboardText(value) {
  const text = String(value == null ? "" : value);
  if (typeof window !== "undefined" && window.AndroidNativeBridge && typeof window.AndroidNativeBridge.copyToClipboard === "function") {
    try {
      if (window.AndroidNativeBridge.copyToClipboard(text)) return true;
    } catch (e) {}
  }
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (e) {}
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.cssText = "position:fixed;left:-9999px;top:0;opacity:0;";
  document.body.appendChild(textarea);
  textarea.select();
  try { textarea.setSelectionRange(0, text.length); } catch (e) {}
  let copied = false;
  try { copied = document.execCommand("copy"); } catch (e) {}
  textarea.remove();
  return copied;
}

// 一键复制问 AI（方案 A：附带清晰提问引导语，解析展开时自动附带参考解析）
function buildAskAiPrompt(questionObj, options = {}) {
  const q = questionObj || {};
  const qText = String(q.question_text || q.title || "").trim();
  const cat = String(q.category || "").trim();
  const ref = String(q.reference_answer || q.answer || "").trim();
  const includeAnswer = Boolean(options.includeAnswer && ref);
  const parts = [];
  if (includeAnswer) {
    parts.push("下面这道面试题和参考解析我没太看懂，请用通俗易懂的方式，结合底层原理、类比和具体例子帮我彻底讲透：");
  } else {
    parts.push("下面这道面试题我不太会，请用通俗易懂的方式，结合底层原理、类比和具体例子帮我彻底讲透，并给出清晰的面试回答思路：");
  }
  parts.push("");
  if (cat) parts.push("【分类】" + cat);
  parts.push("【题目】" + qText);
  if (includeAnswer) {
    parts.push("");
    parts.push("【参考解析】");
    parts.push(ref);
  }
  return parts.join("\n");
}

async function copyQuestionForAi(questionObj, triggerEl = null, options = {}) {
  const promptText = buildAskAiPrompt(questionObj, options);
  const copied = await writeClipboardText(promptText);
  const bridge = globalThis.InterviewMobile;
  if (copied) {
    try { bridge?.hapticLight?.(); } catch (_) {}
    const tipMsg = options.includeAnswer && (questionObj?.reference_answer || questionObj?.answer)
      ? "已复制题目与解析，去粘贴问 AI 吧"
      : "已复制整道题，去粘贴问 AI 吧";
    if (bridge && typeof bridge.showToast === "function") {
      bridge.showToast(tipMsg, 2200);
    }
    if (triggerEl && triggerEl.tagName === "BUTTON") {
      if (!triggerEl.dataset.origLabel) triggerEl.dataset.origLabel = triggerEl.textContent;
      triggerEl.textContent = "✓ 已复制";
      clearTimeout(triggerEl._copyTimer);
      triggerEl._copyTimer = setTimeout(() => {
        triggerEl.textContent = triggerEl.dataset.origLabel || "🤖 复制问AI";
      }, 1400);
    }
  } else if (typeof prompt === "function") {
    prompt("复制失败，请手动全选复制：", promptText);
  }
  return copied;
}

function hasTextSelection() {
  try {
    const sel = typeof window !== "undefined" && window.getSelection ? window.getSelection() : null;
    return Boolean(sel && sel.toString().trim());
  } catch (_) {
    return false;
  }
}

// 代码块「复制」按钮回调
function copyCode(btn) {
  const c = btn.getAttribute("data-c") || "";
  const old = btn.textContent;
  writeClipboardText(c).then(copied => {
    btn.textContent = copied ? "已复制" : "复制失败";
    setTimeout(() => { btn.textContent = old; }, 1200);
  });
}

function renderMarkdown(text, keywords) {
  if (!text) return "";
  // 1) 启发式把缩进代码 + 零缩进纯文本代码都包成围栏（顺序：先零缩进，避免它和缩进判断冲突）
  let raw = _wrapUnindentedCode(text);
  raw = _wrapIndentedCode(raw);
  // Keep list markers out of the inline renderer and generated HTML attributes.
  let prefix = "";
  while (raw.includes(prefix)) prefix += prefix;
  const pretty = _beautifyAnswer(raw, prefix);
  const listToken = new RegExp(prefix + "L(\\d+)" + _P1, "g");
  const renderText = value => _renderTextBlocks(value, keywords);

  function renderBlocks(value) {
    let html = "", last = 0;
    for (const match of value.matchAll(_FENCE)) {
      const lang = match[1].trim().toLowerCase(), code = match[2].replace(/\r?\n$/, "");
      html += renderText(value.slice(last, match.index));
      html += "<div class='md-pre-wrap'>" + (lang ? "<span class='code-lang'>" + escapeHtml(lang) + "</span>" : "") +
        "<button class='code-copy' type='button' onclick='copyCode(this)' data-c='" + escapeHtml(code) + "'>复制</button>" +
        "<pre class='md-pre'><code class='md-code-block'>" + _highlightCode(code, lang) + "</code></pre></div>";
      last = match.index + match[0].length;
    }
    return html + renderText(value.slice(last));
  }

  let html = "", last = 0;
  for (const match of pretty.out.matchAll(listToken)) {
    html += renderBlocks(pretty.out.slice(last, match.index));
    const items = pretty.valid[Number(match[1])].items;
    html += "<ol class='md-pretty'>" + items.map(it => "<li>" + renderBlocks(it.content) + "</li>").join("") + "</ol>";
    last = match.index + match[0].length;
  }
  return "<div class='md'>" + html + renderBlocks(pretty.out.slice(last)) + "</div>";
}

const TITLES = {
  bank:     ["题库", "浏览全部面试题，按难度、分类、标签筛选"],
  memorize: ["背题", "大页面逐题展示问题与参考答案，← / → 逐题翻阅"],
  practice: ["练习", "作答后由判题引擎评分"],
  wrong:    ["错题本", "答错的题自动归集，按错误原因聚类"],
  review:   ["复习", "艾宾浩斯遗忘曲线调度"],
  quiz:     ["智能组卷", "按薄弱点/目标公司出题，模拟面试出复盘报告"],
  exp:      ["面经", "真实面试经历与真题分享"],
  heatmap:  ["热力图", "GitHub 风格作答记录"],
  settings: ["设置", "邮件推送与间隔策略"],
  articles: ["技术文章摘抄", "内嵌 lianglianglee.com 文章站，可一键新窗口打开"],
  pomodoro: ["番茄待办", "番茄钟 + 待办清单 + 专注统计"],
  growth:   ["成长中心", "连续学习天数 · 成就徽章 · 学习报告 · 本月目标"],
};

// ---------------- 视图切换 ----------------
function switchView(name) {
  detailVersion++;
  if (name === "admin") {
    const adminUrl = _resolveAssetUrl("/admin/");
    const bridge = globalThis.InterviewMobile;
    if (bridge && typeof bridge.isNative === "function" && bridge.isNative()) {
      if (typeof writeClipboardText === "function") {
        writeClipboardText(adminUrl).catch(() => {});
      }
      if (typeof bridge.showToast === "function") {
        bridge.showToast("管理后台为电脑端页面，已复制链接，请在电脑浏览器打开", 3200);
      } else {
        alert("管理后台为电脑端页面，请在电脑浏览器打开：\n" + adminUrl);
      }
      return;
    }
    window.location.href = adminUrl;
    return;
  }
  const navName = name === "practiceSession" ? "practice" : name;
  document.querySelectorAll("nav button[data-view]").forEach(b => {
    const active = b.dataset.view === navName;
    b.classList.toggle("active", active);
    if (active) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  });
  document.querySelectorAll("details.mobile-menu").forEach(menu => { menu.open = false; });
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === name));
  const t = TITLES[navName];
  document.getElementById("viewTitle").textContent = t[0];
  document.getElementById("viewSub").textContent = t[1];
  if (name === "bank") {
    if (!bank.inList) { bank.category = ""; bank.offset = 0; }
    loadCategoryGrid();
    if (bank.inList) loadBank();
  }
  else if (name === "memorize") loadMemorize();
  else if (name === "wrong") loadWrongBook();
  else if (name === "review") loadReview();
  else if (name === "heatmap") loadHeatmap();
  else if (name === "practice") {
    document.getElementById("pmConfig").style.display = "";
    document.getElementById("pmAction").style.display = "";
    loadPracticeCats();
  }
  else if (name === "quiz") loadQuizCats();
  else if (name === "exp") loadExperiences();
  else if (name === "settings") {
    loadSettings();
    if (typeof refreshSyncSettingsUI === "function") refreshSyncSettingsUI();
  }
  else if (name === "articles") loadArticles();
  else if (name === "pomodoro") loadPomodoro();
  else if (name === "growth") loadGrowth();
}

// ---------------- 题库 ----------------
const bank = { keyword: "", category: "", tags: "", level: 0, offset: 0, limit: 10, total: 0, inList: false };

async function loadCategoryGrid() {
  let cats = [];
  let detailOk = false;
  try { cats = await requestJson("/api/categories/detail"); detailOk = true; }
  catch (e) {
    // 兼容旧后端：降级到 /api/categories
    try {
      const names = await requestJson("/api/categories");
      cats = (names || []).map(n => ({ name: n, count: null, icon: "📄", description: n + " 面试题" }));
    } catch (e2) { cats = []; }
  }
  const wrap = document.getElementById("catGrid");
  const header = document.getElementById("bankCatHeader");
  const list = document.getElementById("bankList");
  const pager = document.getElementById("bankPager");
  const total = detailOk ? cats.reduce((sum, c) => sum + (c.count || 0), 0) : null;
  const totalLabel = document.getElementById("bankTotal");
  const categoryLabel = document.getElementById("bankCategories");
  if (totalLabel) totalLabel.textContent = total == null ? "—" : total.toLocaleString("zh-CN");
  if (categoryLabel) categoryLabel.textContent = detailOk || cats.length ? cats.length : "—";
  ["bankOverview", "bankSectionHeading"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.hidden = bank.inList;
  });

  // 列表模式：隐藏分类网格，显示头部 + 题目列表
  if (bank.inList) {
    wrap.style.display = "none";
    header.style.display = "block";
    const activeCat = cats.find(c => c.name === bank.category) || {};
    const titleText = bank.category
      ? (activeCat.icon || "📄") + " " + bank.category
      : "📚 全部分类";
    document.getElementById("bankCatTitle").textContent = titleText;
    const selectedCount = bank.category ? activeCat.count : total;
    document.getElementById("bankCatSub").textContent =
      (bank.category
        ? (activeCat.description || bank.category + " 面试题")
        : "全部分类面试题合集") +
      (selectedCount != null ? " · 共 " + selectedCount + " 题" : "");
    list.style.display = "";
    pager.style.display = "";
  } else {
    // 网格模式：只展示分类，隐藏题目列表
    header.style.display = "none";
    list.style.display = "none";
    list.innerHTML = "";
    pager.style.display = "none";
    pager.innerHTML = "";
    wrap.style.display = "grid";
  }

  // 构建分类卡片
  wrap.innerHTML = "";

  const mk = (label, val, icon, count, desc, masteredCount = 0) => {
    const el = document.createElement("button");
    el.type = "button";
    el.className = "cat-card";
    const mBadge = masteredCount > 0
      ? "<span class='cat-mastered-badge'>已斩 " + masteredCount + "</span>"
      : "";
    el.innerHTML =
      "<div class='cat-icon'>" + escapeHtml(icon) + "</div>" +
      "<div class='cat-name'>" + escapeHtml(label) + "</div>" +
      "<div class='cat-desc'>" + escapeHtml(desc || label + " 面试题") + "</div>" +
      "<div class='cat-count'>" + (count == null ? "-" : count) + " 题" + mBadge + "</div>";
    el.onclick = () => {
      bank.category = val;
      bank.inList = true;
      bank.offset = 0;
      loadCategoryGrid();
      loadBank();
    };
    return el;
  };

  const totalMastered = detailOk ? cats.reduce((sum, c) => sum + (c.mastered_count || 0), 0) : 0;
  wrap.appendChild(mk("全部分类", "", "📚", total, "全部分类面试题合集", totalMastered));
  cats.forEach(c => wrap.appendChild(mk(c.name, c.name, c.icon || "📄", c.count, c.description, c.mastered_count || 0)));

  if (!detailOk && cats.length) {
    const tip = document.createElement("div");
    tip.className = "muted";
    tip.style.cssText = "width:100%;margin-bottom:12px;padding:10px 12px;background:#fff3cd;border:1px solid #ffeaa7;border-radius:8px;color:#856404;font-size:13px;";
    tip.innerHTML = "<b>分类题数不可用</b>：当前后端可能未返回题数统计。请刷新页面（Ctrl+F5）重试；若仍不可用，请确认后端已用最新代码启动。";
    wrap.insertBefore(tip, wrap.firstChild);
  }

  // 绑定返回按钮
  const back = document.getElementById("bankCatBack");
  if (back) back.onclick = () => {
    bank.inList = false;
    bank.category = "";
    bank.offset = 0;
    loadCategoryGrid();
    loadBank();
  };
}

let bankRequestId = 0;
async function loadBank() {
  const requestId = ++bankRequestId;
  const qs = [];
  if (bank.keyword) qs.push("keyword=" + encodeURIComponent(bank.keyword));
  if (bank.category) qs.push("category=" + encodeURIComponent(bank.category));
  if (bank.tags) qs.push("tags=" + encodeURIComponent(bank.tags));
  if (bank.level) qs.push("level=" + bank.level);
  qs.push("limit=" + bank.limit + "&offset=" + bank.offset);
  let data = { total: 0, items: [] };
  try {
    data = await requestJson("/api/questions?" + qs.join("&"));
  } catch (e) {
    if (requestId !== bankRequestId) return;
    document.getElementById("bankList").innerHTML = "<div class='empty' role='alert'>题库加载失败：" + escapeHtml(e.message) + "。请重新搜索或刷新页面。</div>";
    document.getElementById("bankPager").innerHTML = "";
    return;
  }
  if (requestId !== bankRequestId) return;
  bank.total = data.total;

  const list = document.getElementById("bankList");
  list.innerHTML = "";
  if (!data.items.length) {
    list.innerHTML = "<div class='empty'>没有匹配的题目，换个关键词或筛选条件试试。</div>";
  } else {
    data.items.forEach((q, i) => {
      const dm = diffMeta(q.difficulty);
      const card = document.createElement("div");
      card.className = "qcard";
      card.innerHTML =
        "<div class='idx'>" + (bank.offset + i + 1) + "</div>" +
        "<div class='body'>" +
          "<div class='qt'>" + escapeHtml(q.question_text) + "</div>" +
          "<div class='meta'>" +
            "<span class='badge " + dm.cls + "'>" + dm.label + "</span>" +
            curatedTagsHtml(q.category, q.platform, q.tags, 4) +
          "</div>" +
        "</div>" +
        "<div class='actions'>" +
          "<button class='btn sm' data-act='practice' data-id='" + q.id + "'>练习</button>" +
          "<button class='btn ghost sm' data-act='detail' data-id='" + q.id + "'>解析</button>" +
        "</div>";
      list.appendChild(card);
    });
  }
  renderPager();
  list.querySelectorAll("button[data-act]").forEach(b => {
    b.onclick = () => {
      const id = b.dataset.id;
      if (b.dataset.act === "detail") openDetail(id);
      else startPractice(id);
    };
  });
}

function renderPager() {
  const pager = document.getElementById("bankPager");
  const pages = Math.max(1, Math.ceil(bank.total / bank.limit));
  const cur = Math.floor(bank.offset / bank.limit) + 1;
  pager.innerHTML = "";
  const prev = document.createElement("button");
  prev.className = "btn ghost sm"; prev.textContent = "上一页";
  prev.disabled = cur <= 1;
  prev.onclick = () => { bank.offset = Math.max(0, bank.offset - bank.limit); loadBank(); };
  const info = document.createElement("span");
  info.textContent = "第 " + cur + " / " + pages + " 页 · 共 " + bank.total + " 题";
  const next = document.createElement("button");
  next.className = "btn ghost sm"; next.textContent = "下一页";
  next.disabled = cur >= pages;
  next.onclick = () => { bank.offset += bank.limit; loadBank(); };
  pager.appendChild(prev); pager.appendChild(info); pager.appendChild(next);
}

// ---------------- 背题模式 ----------------
const mem = { category: "", level: 0, source: "unmastered", items: [], idx: 0, total: 0, offset: 0, limit: 5, loading: false };
const MEM_TOPICS_LS_KEY = "im_mem_topics_v1";
let memTopics = {};
try {
  const _rawTopics = globalThis.localStorage && globalThis.localStorage.getItem(MEM_TOPICS_LS_KEY);
  if (_rawTopics) {
    const _parsed = JSON.parse(_rawTopics);
    if (_parsed && typeof _parsed === "object") memTopics = _parsed;
  }
} catch (_) {}
// Offline question IDs belong to the bundled bank and may differ from the server's.
const offlineMemTopics = {};
function currentMemTopics() {
  return usingOfflineBank() ? offlineMemTopics : memTopics;
}
function topicKeyFor(cat) { return cat ? String(cat) : "__all__"; }
function saveMemTopicsLocal() {
  if (usingOfflineBank()) return;
  try {
    if (globalThis.localStorage) globalThis.localStorage.setItem(MEM_TOPICS_LS_KEY, JSON.stringify(memTopics));
  } catch (_) {}
}
function recordCurrentTopicCursor() {
  const q = mem.items[mem.idx];
  if (!q) return;
  currentMemTopics()[topicKeyFor(mem.category)] = {
    qid: q.id,
    idx: mem.idx,
    level: mem.level || 0,
    source: mem.source || "unmastered",
    updated_at: new Date().toISOString(),
  };
  saveMemTopicsLocal();
}
function getSavedTopicCursor(cat) {
  return currentMemTopics()[topicKeyFor(cat)] || null;
}
function mergeRemoteTopics(remoteTopics) {
  if (!remoteTopics || typeof remoteTopics !== "object") return false;
  let changed = false;
  const topics = currentMemTopics();
  for (const k of Object.keys(remoteTopics)) {
    const r = remoteTopics[k];
    if (!r || typeof r !== "object") continue;
    const local = topics[k];
    const rTs = Date.parse(r.updated_at || "") || 0;
    const lTs = Date.parse((local && local.updated_at) || "") || 0;
    if (!local || rTs > lTs) {
      topics[k] = r;
      changed = true;
    }
  }
  if (changed) saveMemTopicsLocal();
  return changed;
}

// 底部带操作按钮的撤销/提示 Snackbar
let _actionToastTimer = null;
function showActionToast(message, actionLabel, onAction, durationMs = 3800) {
  if (typeof document === "undefined" || !document.body) return;
  let el = document.getElementById("imActionToast");
  if (!el) {
    el = document.createElement("div");
    el.id = "imActionToast";
    el.className = "im-action-toast";
    el.setAttribute("role", "status");
    el.setAttribute("aria-live", "polite");
    document.body.appendChild(el);
  }
  el.innerHTML = "";
  const msgSpan = document.createElement("span");
  msgSpan.textContent = String(message || "");
  el.appendChild(msgSpan);
  if (actionLabel && typeof onAction === "function") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "im-action-toast-btn";
    btn.textContent = String(actionLabel);
    btn.onclick = () => {
      el.classList.remove("show");
      clearTimeout(_actionToastTimer);
      try { onAction(); } catch (_) {}
    };
    el.appendChild(btn);
  }
  clearTimeout(_actionToastTimer);
  void el.offsetWidth;
  el.classList.add("show");
  _actionToastTimer = setTimeout(() => {
    el.classList.remove("show");
  }, durationMs);
}

function _isCompactDrawer() {
  return typeof window !== "undefined" && window.innerWidth <= 600;
}
function updateMasterButtonEl(btn, isMastered) {
  if (!btn) return;
  btn.classList.toggle("is-mastered", Boolean(isMastered));
  const inDrawer = btn.id === "dqMasterBtn" && _isCompactDrawer();
  btn.textContent = isMastered ? (inDrawer ? "♻️ 恢复" : "♻️ 已斩·恢复") : (inDrawer ? "斩题" : "🔪 斩题");
  btn.title = isMastered ? "从已斩回收站恢复到练习池" : "标记已掌握，移出练习与背题池";
}
function syncCompactDrawerButtons() {
  if (!_isCompactDrawer()) return;
  const ans = document.getElementById("dqAnswer");
  const reveal = document.getElementById("dqReveal");
  if (reveal) reveal.textContent = ans && ans.style.display === "none" ? "答案" : "隐藏";
  const cp = document.getElementById("dqCopyAi");
  if (cp && !cp.textContent.includes("已复制")) cp.textContent = "问AI";
  const ed = document.getElementById("dqEditBtn");
  if (ed) ed.textContent = "编辑";
  const pr = document.getElementById("dqPractice");
  if (pr) pr.textContent = "练习";
}

function syncSourceBarUI() {
  const bar = document.getElementById("memSourceBar");
  if (bar && typeof bar.querySelectorAll === "function") {
    bar.querySelectorAll(".mem-source-pill").forEach(b => {
      const act = b.dataset.source === mem.source;
      b.classList.toggle("active", act);
      b.setAttribute("aria-selected", String(act));
    });
  }
  const restoreBtn = document.getElementById("memRestoreCatBtn");
  if (restoreBtn) {
    restoreBtn.hidden = mem.source !== "mastered";
    restoreBtn.textContent = mem.category ? "♻️ 复活「" + mem.category + "」已斩题" : "♻️ 复活全部已斩题";
  }
  const toggleBtn = document.getElementById("memFilterToggle");
  if (toggleBtn) {
    const labelMap = { unmastered: "未斩题", all: "全部", wrong: "仅错题", mastered: "已斩" };
    const panel = document.getElementById("memFilterPanel");
    const expanded = Boolean(panel && panel.classList.contains("is-expanded"));
    toggleBtn.textContent = (labelMap[mem.source] || "筛选") + (expanded ? " ▴" : " ▾");
    toggleBtn.setAttribute("aria-expanded", String(expanded));
  }
}

async function masterQuestion(qid, opts = {}) {
  const version = memSync.sourceVersion;
  const res = await requestJson("/api/mastered/" + qid, { method: "POST" });
  if (version !== memSync.sourceVersion) throw new Error("数据来源已切换，请在原服务核对操作结果");
  if (currentDetail && currentDetail.id === qid) {
    currentDetail.is_mastered = true;
    updateMasterButtonEl(document.getElementById("dqMasterBtn"), true);
  }
  try { globalThis.InterviewMobile?.hapticLight?.(); } catch (_) {}
  if (opts.onDone) opts.onDone(res);
  return res;
}

async function unmasterQuestion(qid, opts = {}) {
  const version = memSync.sourceVersion;
  const res = await requestJson("/api/mastered/" + qid, { method: "DELETE" });
  if (version !== memSync.sourceVersion) throw new Error("数据来源已切换，请在原服务核对操作结果");
  if (currentDetail && currentDetail.id === qid) {
    currentDetail.is_mastered = false;
    updateMasterButtonEl(document.getElementById("dqMasterBtn"), false);
  }
  try { globalThis.InterviewMobile?.hapticLight?.(); } catch (_) {}
  if (opts.onDone) opts.onDone(res);
  return res;
}

async function restoreMasteredBatch(category) {
  const label = category ? "「" + category + "」分类下" : "全部";
  if (!confirm("确定复活" + label + "的已斩题目，重新放回练习池吗？")) return;
  try {
    const res = await requestJson("/api/mastered/restore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ category: category || "", older_than_days: 0 }),
    });
    showActionToast("已复活 " + (res.restored || 0) + " 道题目");
    await memStart({ skipSyncSave: true });
    if (typeof loadCategoryGrid === "function") loadCategoryGrid();
  } catch (e) {
    alert("恢复失败：" + (e.message || e));
  }
}
const memCategoryPicker = { items: [] };

function selectedMemCategory() {
  const value = document.getElementById("memCat").value;
  return memCategoryPicker.items.find(item => item.value === value) || memCategoryPicker.items[0];
}

function updateMemCategoryTrigger() {
  const selected = selectedMemCategory();
  const total = memCategoryPicker.items
    .filter(item => item.value)
    .reduce((sum, item) => sum + (Number.isFinite(item.count) ? item.count : 0), 0);
  const label = document.getElementById("memCatLabel");
  const meta = document.getElementById("memCatMeta");
  const totalEl = document.getElementById("memCatTotal");
  if (label) label.textContent = selected ? selected.name : "全部分类";
  if (meta) {
    meta.textContent = selected && selected.value
      ? (Number.isFinite(selected.count) ? "共 " + selected.count + " 题" : "该分类题目")
      : (total ? "全部 " + total + " 题" : "全部题目");
  }
  if (totalEl) totalEl.textContent = total ? total + " 题" : "按分类浏览";
}

function renderMemCategoryOptions() {
  const options = document.getElementById("memCatOptions");
  const search = document.getElementById("memCatSearch");
  if (!options) return;
  const query = (search ? search.value : "").trim().toLocaleLowerCase();
  const selectedValue = document.getElementById("memCat").value;
  const items = memCategoryPicker.items.filter(item => !query || item.name.toLocaleLowerCase().includes(query));
  options.innerHTML = "";
  if (!items.length) {
    options.innerHTML = "<div class='mem-category-empty'>没有匹配的分类</div>";
    return;
  }
  items.forEach(item => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "mem-category-option";
    button.dataset.value = item.value;
    button.setAttribute("role", "option");
    button.setAttribute("aria-selected", String(item.value === selectedValue));
    const name = document.createElement("span");
    name.className = "mem-category-option-name";
    name.textContent = item.name;
    const count = document.createElement("span");
    count.className = "mem-category-option-count";
    count.textContent = item.value && Number.isFinite(item.count) ? item.count + " 题" : "全部";
    button.append(name, count);
    options.appendChild(button);
  });
}

function visibleMemCategoryOptions() {
  return Array.from(document.querySelectorAll("#memCatOptions .mem-category-option"));
}

function focusMemCategoryOption(where = "selected") {
  const items = visibleMemCategoryOptions();
  if (!items.length) return;
  const activeIndex = items.indexOf(document.activeElement);
  const selectedIndex = items.findIndex(item => item.getAttribute("aria-selected") === "true");
  let index = selectedIndex >= 0 ? selectedIndex : 0;
  if (where === "first") index = 0;
  else if (where === "last") index = items.length - 1;
  else if (where === "next") index = activeIndex >= 0 ? Math.min(activeIndex + 1, items.length - 1) : 0;
  else if (where === "previous") index = activeIndex >= 0 ? Math.max(activeIndex - 1, 0) : items.length - 1;
  items[index].focus();
}

function positionMemCategoryMenu() {
  const picker = document.getElementById("memCatPicker");
  const trigger = document.getElementById("memCatTrigger");
  if (!picker || !trigger) return;
  const bounds = trigger.getBoundingClientRect();
  const roomBelow = window.innerHeight - bounds.bottom;
  picker.classList.toggle("opens-up", roomBelow < 310 && bounds.top > roomBelow);
}

function closeMemCategoryPicker({ focus = false } = {}) {
  const picker = document.getElementById("memCatPicker");
  const trigger = document.getElementById("memCatTrigger");
  const menu = document.getElementById("memCatMenu");
  if (!trigger || !menu) return;
  trigger.setAttribute("aria-expanded", "false");
  menu.hidden = true;
  if (picker) picker.classList.remove("is-open", "opens-up");
  if (focus) trigger.focus();
}

function openMemCategoryPicker({ focusSearch = false } = {}) {
  const picker = document.getElementById("memCatPicker");
  const trigger = document.getElementById("memCatTrigger");
  const menu = document.getElementById("memCatMenu");
  const search = document.getElementById("memCatSearch");
  if (!trigger || !menu) return;
  if (search) search.value = "";
  trigger.setAttribute("aria-expanded", "true");
  menu.hidden = false;
  if (picker) picker.classList.add("is-open");
  positionMemCategoryMenu();
  renderMemCategoryOptions();
  requestAnimationFrame(() => {
    const selected = document.querySelector("#memCatOptions .mem-category-option[aria-selected='true']");
    if (selected) selected.scrollIntoView({ block: "nearest" });
    if (focusSearch && search) search.focus();
  });
}

function chooseMemCategory(value) {
  recordCurrentTopicCursor();
  const select = document.getElementById("memCat");
  select.value = value;
  updateMemCategoryTrigger();
  closeMemCategoryPicker({ focus: true });
  const saved = getSavedTopicCursor(value);
  if (saved && (saved.qid || saved.idx > 0)) {
    memStart({ targetQid: saved.qid || null, targetIdx: saved.idx || 0 });
  } else {
    memStart();
  }
}

function setupMemCategoryPicker() {
  const picker = document.getElementById("memCatPicker");
  const trigger = document.getElementById("memCatTrigger");
  const search = document.getElementById("memCatSearch");
  const options = document.getElementById("memCatOptions");
  if (!picker || !trigger || !search || !options) return;
  trigger.onclick = () => {
    if (trigger.getAttribute("aria-expanded") === "true") closeMemCategoryPicker();
    else openMemCategoryPicker({ focusSearch: false });
  };
  search.oninput = renderMemCategoryOptions;
  options.onclick = event => {
    const option = event.target.closest(".mem-category-option");
    if (option) chooseMemCategory(option.dataset.value || "");
  };
  picker.onkeydown = event => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeMemCategoryPicker({ focus: true });
    }
  };
  trigger.onkeydown = event => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    openMemCategoryPicker();
    focusMemCategoryOption(event.key === "ArrowDown" ? "selected" : "last");
  };
  search.onkeydown = event => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      focusMemCategoryOption("first");
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      focusMemCategoryOption("last");
    } else if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      focusMemCategoryOption(event.key === "Home" ? "first" : "last");
    }
  };
  options.onkeydown = event => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      focusMemCategoryOption("next");
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      focusMemCategoryOption("previous");
    } else if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      focusMemCategoryOption(event.key === "Home" ? "first" : "last");
    }
  };
  document.addEventListener("pointerdown", event => {
    if (!picker.contains(event.target)) closeMemCategoryPicker();
  });
  window.addEventListener("resize", () => {
    if (trigger.getAttribute("aria-expanded") === "true") positionMemCategoryMenu();
  });
}

const memSync = { sourceVersion: 0, lastLocalChangeAt: 0, lastRemoteUpdatedAt: "", saveTimer: null, bannerTimer: null };

function usingOfflineBank() {
  return Boolean(globalThis.InterviewOffline?.isOfflineMode?.());
}

function allowSourceChange(interactive) {
  // Hidden views can retain answers and forms after navigating to Settings.
  const dirty = practice.history.some(q => q.draft?.trim() && q.draft !== q.answered?.user_answer)
    || [...document.querySelectorAll("#quizBox .qa-input, #memNoteInput, #expForm input, #expForm textarea, #pomTitle, #pomDue")]
      .some(el => el.value.trim())
    || document.getElementById("addModal").style.display === "flex"
    || (currentDetail && document.getElementById("dqEdit").style.display === "block")
    || document.getElementById("grGoalEditBox").style.display === "block"
    || SETTINGS_CONTROL_IDS.some(id => {
      const input = document.getElementById(id);
      return input?.dataset.savedValue !== undefined && input.value !== input.dataset.savedValue;
    })
    || pom.running || pom.remaining < pom.total;
  if (!dirty) return true;
  return interactive && confirm("切换数据来源将结束当前练习和计时，放弃未提交的答案、笔记和表单内容。确定继续吗？");
}

function resetSourceViews() {
  // Question, review and todo IDs are meaningful only within their source.
  practice.sessionId++;
  Object.assign(practice, {
    current: null, history: [], historyIdx: -1, loading: false, seenIds: [],
    singleCat: "", multiCats: new Set(), seqOffset: 0, total: 0,
  });
  if (document.getElementById("practiceSession").classList.contains("active")) switchView("practice");
  updateSessionNav();
  document.getElementById("expSave").disabled = false;
  document.getElementById("pomAddBtn").disabled = false;
  quiz.generation++;
  Object.assign(quiz, { items: [], results: [], attempt: null, submitting: false });
  document.getElementById("qStart").disabled = false;
  document.getElementById("qProgress").textContent = "";
  detailVersion++;
  if (currentDetail) closeDetail();
  if (document.getElementById("addModal").style.display === "flex") closeAddModal();
  clearTimeout(_actionToastTimer);
  document.getElementById("imActionToast")?.remove();
  reviewRequest++;
  wrongBookRequest++;
  experienceRequest++;
  todoListRequest++;
  todoCategoriesRequest++;
  for (const id of ["sessionBox", "quizBox", "memCard", "reviewList", "wbBody", "wbGroups",
                    "expList", "pomList", "pomCats", "pomTodoSel"]) {
    document.getElementById(id).innerHTML = "";
  }
  document.getElementById("reviewMetaBar").hidden = true;
  document.getElementById("pomCat").innerHTML = "<option>默认</option>";
  for (const el of document.querySelectorAll("#expForm input, #expForm textarea, #pomTitle, #pomDue")) el.value = "";
  document.getElementById("expForm").style.display = "none";
  document.getElementById("grGoalEditBox").style.display = "none";
  document.getElementById("grGoalInput").value = "100";
  Object.assign(pom, { todoId: null, filterCat: "", focusDone: 0 });
  if (pom.initialized) pomSetMode("focus", false);
  resetSettingsForSourceChange();
}

function resumeServerBank(previousUrl) {
  const nextUrl = globalThis.InterviewMobile?.getServerUrl?.();
  const switched = previousUrl !== undefined && previousUrl !== nextUrl;
  if (!usingOfflineBank() && !switched) return;
  memSync.sourceVersion++;
  clearTimeout(memSync.saveTimer);
  memSync.lastLocalChangeAt = 0;
  memSync.lastRemoteUpdatedAt = "";
  if (usingOfflineBank()) globalThis.InterviewOffline.setOfflineMode(false);
  if (switched) {
    // The legacy key holds the active server's cursors. Keep a copy for each
    // previous endpoint so a round trip restores its own local progress.
    const prefix = MEM_TOPICS_LS_KEY + ":";
    try { globalThis.localStorage?.setItem(prefix + previousUrl, JSON.stringify(memTopics)); } catch (_) {}
    memTopics = {};
    try {
      const saved = JSON.parse(globalThis.localStorage?.getItem(prefix + nextUrl) || "{}");
      if (saved && typeof saved === "object") memTopics = saved;
    } catch (_) {}
    saveMemTopicsLocal();
  }
  // Outstanding pages and retained cards belong to the previous source.
  memRequestId++;
  mem.items = [];
  mem.idx = mem.total = mem.offset = 0;
  mem.loading = false;
  resetSourceViews();
}

function showMemSyncBanner(deviceName) {
  const banner = document.getElementById("memSyncBanner");
  if (!banner) return;
  const from = deviceName ? "（来自 " + deviceName + "）" : "";
  banner.textContent = "☁ 已同步进度" + from;
  banner.hidden = false;
  clearTimeout(memSync.bannerTimer);
  memSync.bannerTimer = setTimeout(() => {
    banner.hidden = true;
  }, 4500);
}

function memScheduleSyncSave() {
  memSync.lastLocalChangeAt = Date.now();
  clearTimeout(memSync.saveTimer);
  memSync.saveTimer = setTimeout(() => {
    memPushSyncProgress();
  }, 700);
}

async function memPushSyncProgress() {
  const version = memSync.sourceVersion;
  const offline = usingOfflineBank();
  const q = mem.items[mem.idx];
  if (!q) return;
  recordCurrentTopicCursor();
  const payload = {
    category: mem.category || "",
    level: mem.level || 0,
    source: mem.source || "unmastered",
    qid: q.id,
    idx: mem.idx,
    total: mem.total || mem.items.length,
  };
  const bridge = globalThis.InterviewMobile;
  try {
    let res = null;
    if (!usingOfflineBank() && bridge && typeof bridge.saveSyncProgress === "function") {
      res = await bridge.saveSyncProgress("memorize", payload);
      if (version !== memSync.sourceVersion || offline !== usingOfflineBank()) return;
      bridge.saveSyncProgress("memorize_topics", { topics: memTopics }).catch(() => {});
    } else {
      const device_name = usingOfflineBank() ? "Android 离线" : "电脑浏览器";
      res = await requestJson("/api/sync/progress/memorize", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          payload,
          device_name,
          client_updated_at: new Date().toISOString(),
        }),
      });
      if (version !== memSync.sourceVersion || offline !== usingOfflineBank()) return;
      requestJson("/api/sync/progress/memorize_topics", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          payload: { topics: currentMemTopics() },
          device_name,
          client_updated_at: new Date().toISOString(),
        }),
      }).catch(() => {});
    }
    if (res && res.updated_at) memSync.lastRemoteUpdatedAt = res.updated_at;
    if (typeof setSyncStatusUI === "function") {
      setSyncStatusUI("synced", "已同步", res && res.updated_at);
    }
  } catch (_) {
    // 静默失败，不中断背题流程
  }
}

async function syncPullMemorizeProgress(options = {}) {
  const version = memSync.sourceVersion;
  const offline = usingOfflineBank();
  const { force = false, silent = true, cats = null } = options || {};
  const bridge = globalThis.InterviewMobile;
  let data = null;
  try {
    if (!usingOfflineBank() && bridge && typeof bridge.fetchSyncProgress === "function") {
      data = await bridge.fetchSyncProgress();
    } else {
      data = await requestJson("/api/sync/progress");
    }
  } catch (e) {
    if (version !== memSync.sourceVersion || offline !== usingOfflineBank()) return { applied: false, reason: "source_changed" };
    if (!silent && typeof setSyncStatusUI === "function") setSyncStatusUI("offline", "离线");
    return { applied: false, error: e };
  }
  if (version !== memSync.sourceVersion || offline !== usingOfflineBank()) return { applied: false, reason: "source_changed" };
  if (typeof setSyncStatusUI === "function") {
    setSyncStatusUI("synced", "已同步", data && data.server_time);
  }
  const remoteTopicsWrap = data && data.scopes && data.scopes.memorize_topics;
  if (remoteTopicsWrap && remoteTopicsWrap.payload && remoteTopicsWrap.payload.topics) {
    mergeRemoteTopics(remoteTopicsWrap.payload.topics);
  }
  const remote = data && data.scopes && data.scopes.memorize;
  const payload = remote && remote.payload;
  if (!payload || typeof payload !== "object") {
    return { applied: false, data };
  }
  const remoteTs = Date.parse(remote.updated_at || "") || 0;
  const shouldApply =
    force ||
    !memSync.lastLocalChangeAt ||
    (remoteTs > 0 && remoteTs > memSync.lastLocalChangeAt);
  if (!shouldApply) {
    return { applied: false, data, reason: "local_newer" };
  }

  const targetCat = typeof payload.category === "string" ? payload.category : "";
  const targetLevel = Number.isFinite(Number(payload.level)) ? parseInt(payload.level, 10) || 0 : 0;
  const targetQid = Number.isInteger(Number(payload.qid)) && Number(payload.qid) > 0 ? parseInt(payload.qid, 10) : null;
  const targetIdx = Number.isInteger(Number(payload.idx)) && Number(payload.idx) >= 0 ? parseInt(payload.idx, 10) : 0;

  const targetSource = ["unmastered", "all", "wrong", "mastered"].includes(payload.source)
    ? payload.source : "unmastered";
  const curQ = mem.items[mem.idx];
  const alreadyMatches =
    mem.items.length > 0 &&
    mem.category === targetCat &&
    mem.level === targetLevel &&
    mem.source === targetSource &&
    ((targetQid && curQ && curQ.id === targetQid) || (!targetQid && mem.idx === targetIdx));
  if (alreadyMatches && !force) {
    memSync.lastRemoteUpdatedAt = remote.updated_at || memSync.lastRemoteUpdatedAt;
    return { applied: false, data, reason: "already_synced" };
  }

  const sel = document.getElementById("memCat");
  const diffEl = document.getElementById("memDiff");
  const availableCats = Array.isArray(cats)
    ? cats
    : memCategoryPicker.items.filter(it => it.value).map(it => ({ name: it.value }));
  const validCat = !targetCat || availableCats.some(c => c.name === targetCat);
  if (sel) sel.value = validCat ? targetCat : "";
  if (diffEl) diffEl.value = String(targetLevel);
  mem.source = targetSource;
  updateMemCategoryTrigger();
  renderMemCategoryOptions();
  memSync.lastRemoteUpdatedAt = remote.updated_at || memSync.lastRemoteUpdatedAt;
  const deviceLabel = remote.device_name || "其他设备";
  await memStart({
    fromSync: true,
    targetIdx,
    targetQid,
    syncDevice: usingOfflineBank() ? "" : deviceLabel,
  });
  return { applied: true, data, deviceName: deviceLabel };
}

async function loadMemorize() {
  const version = memSync.sourceVersion;
  let cats = [];
  try { cats = await requestJson("/api/categories/detail"); } catch (e) { cats = []; }
  if (version !== memSync.sourceVersion) return;
  const sel = document.getElementById("memCat");
  const cur = sel.value;
  sel.innerHTML = "<option value=''>全部分类</option>";
  memCategoryPicker.items = [{ value: "", name: "全部分类", count: null }];
  cats.forEach(c => {
    const o = document.createElement("option");
    o.value = c.name;
    o.textContent = c.name + " (" + (c.count == null ? "-" : c.count) + ")";
    sel.appendChild(o);
    memCategoryPicker.items.push({ value: c.name, name: c.name, count: c.count });
  });
  if (cur && cats.some(c => c.name === cur)) sel.value = cur;
  updateMemCategoryTrigger();
  renderMemCategoryOptions();
  const syncRes = await syncPullMemorizeProgress({ silent: true, cats });
  if (version !== memSync.sourceVersion || syncRes?.applied) return;
  if ((syncRes && (syncRes.reason === "already_synced" || syncRes.reason === "local_newer")) && mem.items.length > 0) {
    await memRender();
    return;
  }
  await memStart({ skipSyncSave: true });
}

let memRequestId = 0;
async function memLoadPage(requestId = memRequestId, pageLimit = mem.limit) {
  const qs = [];
  if (mem.category) qs.push("category=" + encodeURIComponent(mem.category));
  if (mem.level) qs.push("level=" + mem.level);
  if (mem.source && mem.source !== "all") qs.push("mastery=" + encodeURIComponent(mem.source));
  qs.push("limit=" + (pageLimit || mem.limit) + "&offset=" + mem.offset + "&order=asc");
  const data = await requestJson("/api/questions?" + qs.join("&"));
  if (requestId !== memRequestId) return;
  mem.total = data.total || 0;
  mem.items = mem.items.concat(data.items || []);
  mem.offset += (data.items || []).length;
  // A concurrently edited bank may be smaller than its earlier total.
  if (!data.items.length) {
    mem.total = mem.items.length;
    mem.idx = Math.min(mem.idx, Math.max(0, mem.total - 1));
  }
}

async function memStart(opts) {
  const syncOpts = opts && typeof opts === "object" && !("target" in opts) ? opts : {};
  const fromSync = Boolean(syncOpts.fromSync);
  const skipSyncSave = Boolean(syncOpts.skipSyncSave);
  const targetIdx = Number.isInteger(syncOpts.targetIdx) && syncOpts.targetIdx >= 0 ? syncOpts.targetIdx : 0;
  const targetQid = Number.isInteger(syncOpts.targetQid) && syncOpts.targetQid > 0 ? syncOpts.targetQid : null;

  const requestId = ++memRequestId;
  mem.category = document.getElementById("memCat").value;
  mem.level = parseInt(document.getElementById("memDiff").value, 10) || 0;
  syncSourceBarUI();
  mem.items = []; mem.offset = 0; mem.idx = 0; mem.total = 0; mem.loading = true;
  document.getElementById("memCard").innerHTML = "<div class='empty'>正在加载题目…</div>";
  document.getElementById("memPrev").disabled = true;
  document.getElementById("memNext").disabled = true;
  try {
    const firstBatch = targetIdx > 0 ? Math.min(Math.max(targetIdx + 5, mem.limit), 100) : mem.limit;
    await memLoadPage(requestId, firstBatch);
    if (requestId !== memRequestId) return;

    let batches = 0;
    while (
      batches < 20 &&
      mem.items.length < mem.total &&
      (mem.items.length <= targetIdx && !(targetQid && mem.items.some(q => q.id === targetQid)))
    ) {
      batches++;
      await memLoadPage(requestId, 100);
      if (requestId !== memRequestId) return;
    }

    if (targetQid) {
      const found = mem.items.findIndex(q => q.id === targetQid);
      mem.idx = found >= 0 ? found : Math.min(targetIdx, Math.max(0, mem.items.length - 1));
    } else if (targetIdx > 0) {
      mem.idx = Math.min(targetIdx, Math.max(0, mem.items.length - 1));
    }

    mem.loading = false;
    await memRender();
    if (requestId !== memRequestId) return;
    if (fromSync && syncOpts.syncDevice) {
      showMemSyncBanner(syncOpts.syncDevice);
    } else if (!fromSync && !skipSyncSave) {
      memScheduleSyncSave();
    }
  } catch (e) {
    if (requestId !== memRequestId) return;
    mem.loading = false;
    document.getElementById("memCard").innerHTML = "<div class='empty' role='alert'>题目加载失败：" + escapeHtml(e.message) + "。请重新选择分类或刷新页面。</div>";
  }
}

async function memRender() {
  // 单题文章式：mem.idx 是题索引（不再是页索引），mem.limit 用于后台预取
  const endIdx = mem.idx + 1;
  while (endIdx > mem.items.length && mem.items.length < mem.total && !mem.loading) {
    const requestId = memRequestId;
    mem.loading = true;
    document.getElementById("memNext").disabled = true;
    try {
      await memLoadPage(requestId);
    } catch (e) {
      if (requestId === memRequestId) {
        mem.idx = Math.max(0, mem.idx - 1);
        alert("题目加载失败：" + e.message + "。请重试下一题。");
      }
      return;
    } finally {
      if (requestId === memRequestId) {
        mem.loading = false;
        document.getElementById("memNext").disabled = mem.idx + 1 >= mem.total;
      }
    }
    if (requestId !== memRequestId) return;
  }
  const box = document.getElementById("memCard");
  const q = mem.items[mem.idx];
  if (!q) {
    const emptyMsg = mem.source === "mastered"
      ? "当前分类下还没有已斩题目"
      : mem.source === "wrong"
        ? "当前分类下暂无错题记录"
        : mem.source === "unmastered"
          ? "🎉 当前范围题目已全部斩完！可切到「已斩回收站」恢复复习。"
          : "该分类下暂无题目";
    box.innerHTML = "<div class='empty'>" + emptyMsg + "</div>";
    document.getElementById("memProgress").textContent = "0 / 0";
    document.getElementById("memPrev").disabled = true;
    document.getElementById("memNext").disabled = true;
    return;
  }
  const dm = diffMeta(q.difficulty);
  const kws = splitKeywords(q.keywords);
  const kwHtml = kws.length
    ? "<div class='mem-kws'>" + kws.map(k => "<span class='kw-pill'>" + escapeHtml(k) + "</span>").join("") + "</div>"
    : "";
  const tagsHtml =
    "<div class='mem-tags'>" +
      "<span class='badge " + dm.cls + "'>" + dm.label + "</span>" +
      curatedTagsHtml(q.category, q.platform, q.tags, 2) +
      "<span class='mem-actions-inline'>" +
        "<button class='master-btn" + (q.is_mastered ? " is-mastered" : "") + "' type='button' id='memMasterBtn' title='" + (q.is_mastered ? "恢复到练习池" : "移出练习池") + "'>" + (q.is_mastered ? "♻️ 恢复" : "🔪 斩题") + "</button>" +
        "<button class='copy-ai-btn' type='button' id='memCopyAiBtn' title='复制题目和参考解析直接问 AI'>🤖 问AI</button>" +
        "<button class='mem-share' type='button' title='复制链接' aria-label='分享题目链接' data-qid='" + q.id + "' onclick='copyShareLink(this)'>🔗</button>" +
      "</span>" +
    "</div>";
  box.innerHTML =
    "<article class='mem-article'>" +
      "<h1 class='mem-title copyable-q' id='memTitleCopy' title='点击复制题目问 AI'>" +
        "<span class='mem-qid'>#" + q.id + "</span>" +
        "<span class='md-inline'>" + renderInlineMarkdown(q.question_text || "") + "</span>" +
      "</h1>" +
      tagsHtml +
      "<div class='mem-tabs'>" +
        "<div class='mem-tab active'>📖 推荐答案</div>" +
        "<div class='mem-tab muted'>🎙️ 开始面试（自测模式）</div>" +
      "</div>" +
      "<section class='mem-answer' id='memAnswerSection'>" +
        kwHtml +
        "<div class='mem-a-body'>" + renderMarkdown(q.reference_answer || "（暂无参考答案）", kws) + "</div>" +
      "</section>" +
      "<section class='mem-notes' id='memNotesSection'>" +
        "<div class='mem-notes-head'>" +
          "<span>📝 我的笔记 <span class='mem-note-count muted' id='memNoteCount'></span></span>" +
          "<button type='button' class='btn ghost sm mem-note-toggle' id='memNoteToggle' aria-expanded='false'>＋ 写笔记</button>" +
        "</div>" +
        "<div class='mem-note-editor' id='memNoteEditor' hidden>" +
          "<textarea id='memNoteInput' placeholder='写点自己的理解 / 记忆口诀 / 易错点…'></textarea>" +
          "<div class='mem-note-actions'>" +
            "<button class='btn ghost sm' id='memNoteClear'>清空</button>" +
            "<button class='btn primary sm' id='memNoteSave'>保存笔记</button>" +
          "</div>" +
          "<div class='mem-note-tip muted' id='memNoteTip'></div>" +
        "</div>" +
        "<div class='mem-note-list' id='memNoteList' hidden></div>" +
      "</section>" +
    "</article>";
  const memNoteToggle = document.getElementById("memNoteToggle");
  const memNoteEditor = document.getElementById("memNoteEditor");
  if (memNoteToggle && memNoteEditor) {
    memNoteToggle.onclick = () => {
      const open = memNoteEditor.hidden;
      memNoteEditor.hidden = !open;
      memNoteToggle.textContent = open ? "收起" : "＋ 写笔记";
      memNoteToggle.setAttribute("aria-expanded", String(open));
      if (open) {
        const inp = document.getElementById("memNoteInput");
        if (inp) inp.focus();
      }
    };
  }
  document.getElementById("memNoteSave").onclick = () => memNoteSave(q.id);
  document.getElementById("memNoteClear").onclick = () => { document.getElementById("memNoteInput").value = ""; };
  const memMasterBtn = document.getElementById("memMasterBtn");
  if (memMasterBtn) {
    memMasterBtn.onclick = async () => {
      if (memMasterBtn.disabled) return;
      memMasterBtn.disabled = true;
      const prevIdx = mem.idx;
      try {
        if (q.is_mastered) {
          await unmasterQuestion(q.id);
          q.is_mastered = false;
          if (mem.source === "mastered") {
            mem.items.splice(prevIdx, 1);
            mem.total = Math.max(0, mem.total - 1);
            mem.offset = Math.max(0, mem.offset - 1);
            mem.idx = Math.min(prevIdx, Math.max(0, mem.items.length - 1));
          }
          await memRender();
          showActionToast("已恢复到练习池");
        } else {
          await masterQuestion(q.id);
          q.is_mastered = true;
          if (mem.source === "unmastered") {
            mem.items.splice(prevIdx, 1);
            mem.total = Math.max(0, mem.total - 1);
            mem.offset = Math.max(0, mem.offset - 1);
            mem.idx = Math.min(prevIdx, Math.max(0, mem.items.length - 1));
            await memRender();
            if (typeof memScheduleSyncSave === "function") memScheduleSyncSave();
            showActionToast("已斩题（移出练习池）", "撤销", async () => {
              await unmasterQuestion(q.id);
              q.is_mastered = false;
              mem.items.splice(prevIdx, 0, q);
              mem.total += 1;
              mem.offset += 1;
              mem.idx = prevIdx;
              await memRender();
              if (typeof memScheduleSyncSave === "function") memScheduleSyncSave();
            }, 3500);
          } else {
            await memRender();
            showActionToast("已斩题", "撤销", async () => {
              await unmasterQuestion(q.id);
              q.is_mastered = false;
              await memRender();
            }, 3500);
          }
        }
      } catch (e) {
        alert("操作失败：" + (e.message || e));
      } finally {
        memMasterBtn.disabled = false;
      }
    };
  }
  const memCopyBtn = document.getElementById("memCopyAiBtn");
  if (memCopyBtn) memCopyBtn.onclick = () => copyQuestionForAi(q, memCopyBtn, { includeAnswer: true });
  const memTitleEl = document.getElementById("memTitleCopy");
  if (memTitleEl) memTitleEl.onclick = () => { if (!hasTextSelection()) copyQuestionForAi(q, memCopyBtn, { includeAnswer: true }); };
  memNoteLoad(q.id);
  document.getElementById("memPrev").disabled = mem.idx <= 0;
  document.getElementById("memNext").disabled = mem.idx + 1 >= mem.total;
  document.getElementById("memProgress").textContent = "第 " + (mem.idx + 1) + " / " + mem.total + " 题";
}

function memPrev() {
  if (mem.loading) return;
  if (mem.idx > 0) {
    mem.idx -= 1;
    Promise.resolve(memRender()).then(() => {
      if (typeof memScheduleSyncSave === "function") memScheduleSyncSave();
    });
    try { globalThis.InterviewMobile?.hapticLight?.(); } catch (_) {}
    if (typeof window !== "undefined" && typeof window.scrollTo === "function") {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }
}
function memNext() {
  if (mem.loading) return;
  if (mem.idx + 1 < mem.total) {
    mem.idx += 1;
    Promise.resolve(memRender()).then(() => {
      if (typeof memScheduleSyncSave === "function") memScheduleSyncSave();
    });
    try { globalThis.InterviewMobile?.hapticLight?.(); } catch (_) {}
    if (typeof window !== "undefined" && typeof window.scrollTo === "function") {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }
}

// ---------------- 笔记：增/查/改/删（落库） ----------------
function formatNoteTimestamp(value) {
  if (!value) return "";
  const normalized = String(value).trim().replace(" ", "T");
  if (!normalized) return "";
  // SQLite 等后端常返回无时区的 UTC 时间；显式补 Z，避免浏览器按本地时间错误解析。
  const hasTimezone = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(normalized);
  const date = new Date(hasTimezone ? normalized : normalized + "Z");
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}

async function memNoteLoad(qid) {
  const list = document.getElementById("memNoteList");
  const countEl = document.getElementById("memNoteCount");
  if (!list) return;
  try {
    const r = await fetch("/api/questions/" + qid + "/notes");
    if (!r.ok) throw new Error("HTTP " + r.status);
    const notes = await r.json();
    if (countEl) countEl.textContent = notes.length ? "(" + notes.length + ")" : "";
    if (!notes.length) {
      list.innerHTML = "";
      list.hidden = true;
      return;
    }
    list.hidden = false;
    list.innerHTML = notes.map(n =>
      "<div class='mem-note' data-nid='" + n.id + "'>" +
        "<div class='mem-note-meta'>" +
          "<span class='mem-note-dot'></span>" +
          "<span>" + escapeHtml(formatNoteTimestamp(n.created_at)) + "</span>" +
          "<button class='mem-note-del' type='button' onclick='memNoteDelete(" + qid + "," + n.id + ")'>删除</button>" +
        "</div>" +
        "<div class='mem-note-text'>" + escapeHtml(n.content).replace(/\n/g, "<br>") + "</div>" +
      "</div>"
    ).join("");
  } catch (e) {
    list.innerHTML = "<div class='muted' style='font-size:12px;color:#d33'>加载失败：" + escapeHtml(e.message) + "</div>";
  }
}
async function memNoteSave(qid) {
  const inp = document.getElementById("memNoteInput");
  const tip = document.getElementById("memNoteTip");
  const save = document.getElementById("memNoteSave");
  if (save.disabled) return;
  const v = inp.value.trim();
  if (!v) { tip.textContent = "请先写点内容"; setTimeout(()=>tip.textContent="", 1500); return; }
  tip.textContent = "保存中…";
  save.disabled = true;
  try {
    const r = await fetch("/api/questions/" + qid + "/notes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: v }),
    });
    if (!r.ok) throw new Error("HTTP " + r.status);
    if (inp.value.trim() === v) inp.value = "";
    tip.textContent = "";
    const editor = document.getElementById("memNoteEditor");
    const toggle = document.getElementById("memNoteToggle");
    if (editor) editor.hidden = true;
    if (toggle) { toggle.textContent = "＋ 写笔记"; toggle.setAttribute("aria-expanded", "false"); }
    if (typeof showActionToast === "function") showActionToast("笔记已保存");
    if (mem.items[mem.idx]?.id === qid) memNoteLoad(qid);
  } catch (e) {
    tip.textContent = "保存失败：" + e.message;
  } finally { save.disabled = false; }
}
async function copyShareLink(el) {
  const qid = el.getAttribute('data-qid');
  const serverBase = globalThis.InterviewMobile?.getServerUrl?.();
  const url = new URL(serverBase ? serverBase + "/" : location.href);
  url.search = "";
  url.hash = "";
  url.searchParams.set("q", qid);
  const copied = await writeClipboardText(url.toString());
  if (copied) {
    const old = el.textContent;
    el.textContent = '✓ 已复制';
    setTimeout(() => { el.textContent = old; }, 1200);
  } else {
    prompt('复制失败，请手动复制：', url.toString());
  }
}

async function memNoteDelete(qid, nid) {
  if (!confirm("删除这条笔记？")) return;
  try {
    const r = await fetch("/api/questions/" + qid + "/notes/" + nid, { method: "DELETE" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    if (mem.items[mem.idx]?.id === qid) memNoteLoad(qid);
  } catch (e) {
    alert("删除失败：" + e.message);
  }
}

// ---------------- 手动添加题目 ----------------
let overlayOpener = null;
let overlayScroll = "";
function focusOverlay(target) {
  if (!document.querySelector(".app").inert) {
    overlayOpener = document.activeElement;
    overlayScroll = document.body.style.overflow;
  }
  document.querySelector(".app").inert = true;
  document.body.style.overflow = "hidden";
  target.focus();
}
function releaseOverlay() {
  document.querySelector(".app").inert = false;
  document.body.style.overflow = overlayScroll;
  if (overlayOpener?.isConnected) overlayOpener.focus();
  overlayOpener = null;
}
async function openAddModal() {
  detailVersion++;
  const version = ++addVersion;
  const dl = document.getElementById("catList");
  dl.innerHTML = "";
  document.getElementById("addSave").disabled = false;
  document.getElementById("addCat").value = bank.inList ? bank.category : "";
  document.getElementById("addDiff").value = "3";
  document.getElementById("addPlatform").value = "";
  document.getElementById("addTags").value = "";
  document.getElementById("addQuestion").value = "";
  document.getElementById("addAnswer").value = "";
  document.getElementById("addErr").textContent = "";
  document.getElementById("addMask").classList.add("show");
  document.getElementById("addModal").style.display = "flex";
  focusOverlay(document.getElementById("addQuestion"));
  let cats;
  try { cats = await requestJson("/api/categories/detail"); } catch { return; }
  if (version !== addVersion) return;
  cats.forEach(c => { const o = document.createElement("option"); o.value = c.name; dl.appendChild(o); });
}

let addVersion = 0;
function closeAddModal() {
  addVersion++;
  document.getElementById("addMask").classList.remove("show");
  document.getElementById("addModal").style.display = "none";
  releaseOverlay();
}

async function addSave() {
  const save = document.getElementById("addSave");
  if (save.disabled) return;
  const version = addVersion;
  const question_text = document.getElementById("addQuestion").value.trim();
  const reference_answer = document.getElementById("addAnswer").value.trim();
  const category = document.getElementById("addCat").value.trim();
  const err = document.getElementById("addErr");
  if (!category) { err.textContent = "请填写分类"; return; }
  if (!question_text) { err.textContent = "请填写题目"; return; }
  if (!reference_answer) { err.textContent = "请填写参考答案"; return; }
  const payload = {
    question_text,
    reference_answer,
    category,
    tags: document.getElementById("addTags").value.trim(),
    platform: document.getElementById("addPlatform").value.trim(),
    difficulty: parseInt(document.getElementById("addDiff").value, 10) || 1,
  };
  err.textContent = "保存中…";
  save.disabled = true;
  try {
    const r = await fetch("/api/questions/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      if (version === addVersion) err.textContent = "保存失败：" + (e.detail || ("HTTP " + r.status));
      return;
    }
    if (version === addVersion) closeAddModal();
    loadCategoryGrid();
    if (bank.inList) loadBank();
  } catch (e) {
    if (version === addVersion) err.textContent = "保存失败，请检查后端服务";
  } finally { if (version === addVersion) save.disabled = false; }
}

// ---------------- 题目详情抽屉 ----------------
let currentDetailId = null;
let currentDetail = null;   // 原始题目对象（含 reference_answer 原始 markdown）
let detailVersion = 0;
let detailEditVersion = 0;
let detailSaving = false;
let detailUploading = false;
async function openDetail(id) {
  const version = ++detailVersion;
  currentDetailId = null;
  currentDetail = null;
  let q;
  try {
    const response = await fetch("/api/question/" + id);
    if (!response.ok) throw new Error("HTTP " + response.status);
    q = await response.json();
  } catch (e) {
    if (version === detailVersion) alert("题目不存在或暂时无法加载");
    return;
  }
  if (version !== detailVersion) return;
  currentDetailId = q.id;
  currentDetail = q;
  const dm = diffMeta(q.difficulty);
  const badge = document.getElementById("dqBadge");
  badge.className = "badge " + (dm.cls || "easy");
  badge.textContent = dm.label || "";
  document.getElementById("dqText").textContent = q.question_text || "";
  document.getElementById("dqTags").innerHTML =
    (q.category ? "<span class='tag'>" + escapeHtml(q.category) + "</span>" : "") +
    tagsHtml(q.tags);
  const ans = document.getElementById("dqAnswer");
  ans.style.display = "block";
  document.getElementById("dqAnswerBody").innerHTML = renderMarkdown(q.reference_answer || "（暂无参考答案）", splitKeywords(q.keywords));
  if (document.getElementById("dqReveal")) document.getElementById("dqReveal").textContent = "隐藏答案";
  updateMasterButtonEl(document.getElementById("dqMasterBtn"), Boolean(q.is_mastered));
  syncCompactDrawerButtons();
  // 复位编辑态
  exitEditMode();
  document.getElementById("drawerMask").classList.add("show");
  document.getElementById("detailDrawer").classList.add("show");
  focusOverlay(document.getElementById("drawerClose"));
}
function closeDetail() {
  detailVersion++;
  detailEditVersion++;
  currentDetailId = null;
  currentDetail = null;
  document.getElementById("drawerMask").classList.remove("show");
  document.getElementById("detailDrawer").classList.remove("show");
  releaseOverlay();
}
function revealAnswer() {
  const ans = document.getElementById("dqAnswer");
  const btn = document.getElementById("dqReveal");
  if (!ans) return;
  const hidden = ans.style.display === "none";
  ans.style.display = hidden ? "block" : "none";
  if (btn) btn.textContent = _isCompactDrawer() ? (hidden ? "隐藏" : "答案") : (hidden ? "隐藏答案" : "查看答案");
}
function enterEditMode() {
  if (!currentDetail) return;
  detailEditVersion++;
  detailSaving = false;
  detailUploading = false;
  document.getElementById("dqSave").disabled = false;
  document.getElementById("dqImgBtn").disabled = false;
  document.getElementById("dqAnswerEdit").disabled = false;
  const edit = document.getElementById("dqEdit");
  const ans = document.getElementById("dqAnswer");
  ans.style.display = "none";
  document.getElementById("dqReveal").style.display = "none";
  edit.style.display = "block";
  document.getElementById("dqAnswerEdit").value = currentDetail.reference_answer || "";
  document.getElementById("dqEditBtn").style.display = "none";
  if (document.getElementById("dqCopyAi")) document.getElementById("dqCopyAi").style.display = "none";
  document.getElementById("dqPractice").style.display = "none";
  document.getElementById("dqSave").style.display = "";
  document.getElementById("dqCancel").style.display = "";
}
function exitEditMode() {
  detailEditVersion++;
  const edit = document.getElementById("dqEdit");
  if (!edit) return;
  edit.style.display = "none";
  document.getElementById("dqAnswerEdit").value = "";
  if (document.getElementById("dqReveal")) document.getElementById("dqReveal").style.display = "";
  if (document.getElementById("dqEditBtn")) document.getElementById("dqEditBtn").style.display = "";
  if (document.getElementById("dqCopyAi")) document.getElementById("dqCopyAi").style.display = "";
  if (document.getElementById("dqPractice")) document.getElementById("dqPractice").style.display = "";
  if (document.getElementById("dqSave")) document.getElementById("dqSave").style.display = "none";
  if (document.getElementById("dqCancel")) document.getElementById("dqCancel").style.display = "none";
  const tip = document.getElementById("dqImgTip");
  if (tip) tip.textContent = "";
}
async function saveAnswerEdit() {
  if (!currentDetailId || detailSaving || detailUploading) return;
  const version = detailVersion, editVersion = detailEditVersion, id = currentDetailId;
  detailSaving = true;
  document.getElementById("dqSave").disabled = true;
  document.getElementById("dqAnswerEdit").disabled = true;
  const text = document.getElementById("dqAnswerEdit").value;
  const tip = document.getElementById("dqImgTip");
  tip.textContent = "保存中…";
  try {
    const r = await fetch("/api/questions/" + id, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reference_answer: text })
    });
    if (!r.ok) throw new Error("保存失败");
    const data = await r.json();
    if (version !== detailVersion || editVersion !== detailEditVersion) return;
    currentDetail.reference_answer = data.reference_answer;
    currentDetail.images = data.images;
    document.getElementById("dqAnswerBody").innerHTML = renderMarkdown(data.reference_answer || "（暂无参考答案）");
    document.getElementById("dqAnswer").style.display = "block";
    if (document.getElementById("dqReveal")) document.getElementById("dqReveal").textContent = "隐藏答案";
    detailSaving = false;
    document.getElementById("dqSave").disabled = false;
    document.getElementById("dqAnswerEdit").disabled = false;
    exitEditMode();
    tip.textContent = "已保存";
    setTimeout(() => { if (version === detailVersion && currentDetailId === id) tip.textContent = ""; }, 1500);
  } catch (e) {
    if (version === detailVersion && editVersion === detailEditVersion) tip.textContent = "保存失败：" + e.message;
  } finally {
    if (version === detailVersion && editVersion === detailEditVersion) {
      detailSaving = false;
      document.getElementById("dqSave").disabled = false;
      document.getElementById("dqAnswerEdit").disabled = false;
    }
  }
}
async function uploadAnswerImage() {
  const fileInput = document.getElementById("dqImgFile");
  if (!fileInput.files || !fileInput.files.length || !currentDetailId || detailUploading || detailSaving) return;
  const version = detailVersion, editVersion = detailEditVersion;
  detailUploading = true;
  document.getElementById("dqImgBtn").disabled = true;
  document.getElementById("dqSave").disabled = true;
  const tip = document.getElementById("dqImgTip");
  tip.textContent = "上传中…";
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  try {
    const r = await fetch("/api/images/upload", { method: "POST", body: fd });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.detail || "上传失败");
    }
    const data = await r.json();
    if (version !== detailVersion || editVersion !== detailEditVersion) return;
    const ta = document.getElementById("dqAnswerEdit");
    const token = "\n![图片](" + data.url + ")\n";
    const start = ta.selectionStart, end = ta.selectionEnd;
    ta.value = ta.value.slice(0, start) + token + ta.value.slice(end);
    ta.focus();
    tip.textContent = "已插入图片";
    setTimeout(() => { if (version === detailVersion && editVersion === detailEditVersion) tip.textContent = ""; }, 1500);
  } catch (e) {
    if (version === detailVersion && editVersion === detailEditVersion) tip.textContent = "上传失败：" + e.message;
  } finally {
    if (version === detailVersion && editVersion === detailEditVersion) {
      detailUploading = false;
      document.getElementById("dqImgBtn").disabled = false;
      document.getElementById("dqSave").disabled = false;
      fileInput.value = "";
    }
  }
}

// ---------------- 练习 / 刷题模式 ----------------
const practice = {
  sessionId: 0,
  loading: false,
  mode: "random",          // random | sequential
  scope: "single",         // single | multi
  singleCat: "",
  multiCats: new Set(),
  cats: [],
  catTotals: {},
  seenIds: [],             // random 模式：本轮已见题目 id
  seqOffset: 0,            // sequential 模式：序号
  current: null,
  total: 0,
  history: [],             // 已加载题目队列（含当前题）
  historyIdx: -1,          // 当前题在 history 中的索引
  isSingleQuestion: false, // 从题库"练习"按钮进入的指定单题模式
};

// 进入刷题页
function enterPracticeSession() {
  document.getElementById("pmConfig").style.display = "none";
  document.getElementById("pmAction").style.display = "none";
  switchView("practiceSession");
}

// 返回刷题配置页
function exitPracticeSession() {
  practice.sessionId++;
  practice.loading = false;
  switchView("practice");
  document.getElementById("pmConfig").style.display = "";
  document.getElementById("pmAction").style.display = "";
}

// 渲染刷题页当前题目
function renderSessionQuestion() {
  const box = document.getElementById("sessionBox");
  const q = practice.history[practice.historyIdx];
  if (!q) {
    box.innerHTML = "<p class='muted'>暂无题目</p>";
    return;
  }
  practice.current = q;
  practice.total = q.total || 1;

  // Each fetched question is a separate history entry, including repeat rounds.
  const answer = q.draft ?? q.attempt?.user_answer ?? q.answered?.user_answer ?? "";

  box.innerHTML =
    "<div class='qbox session-qbox'>" +
      "<div class='qmeta'>" +
        "<span class='pill'>" + escapeHtml(q.category || "练习") + "</span>" +
        "<span class='muted'>#" + q.id + "</span>" +
        "<button type='button' class='master-btn' id='pmMasterBtn' title='移出练习池'>🔪 斩题</button>" +
        "<button type='button' class='copy-ai-btn' id='pmCopyAiBtn' title='复制题目问 AI'>🤖 复制问AI</button>" +
      "</div>" +
      "<div class='qtext copyable-q' id='pmQuestionCopy' title='点击复制题目问 AI'>" + renderMarkdown(q.question_text) + "</div>" +
      "<textarea id='ua' rows='5' " + (q.submitting ? "disabled " : "") + "placeholder='在此输入你的答案…'>" + escapeHtml(answer) + "</textarea>" +
      "<div class='result' id='res'></div>" +
    "</div>";

  const input = document.getElementById("ua");
  input.value = answer; // HTML parsing drops the first newline inside a textarea.
  input.oninput = () => {
    q.draft = input.value;
    renderPracticeResult(q);
  };
  updateSessionMeta();
  updateSessionNav();
  renderPracticeResult(q);
  const pmMasterBtn = document.getElementById("pmMasterBtn");
  if (pmMasterBtn) {
    updateMasterButtonEl(pmMasterBtn, Boolean(q.is_mastered));
    pmMasterBtn.onclick = async () => {
      if (pmMasterBtn.disabled) return;
      pmMasterBtn.disabled = true;
      try {
        if (q.is_mastered) {
          await unmasterQuestion(q.id);
          q.is_mastered = false;
          updateMasterButtonEl(pmMasterBtn, false);
          showActionToast("已恢复到练习池");
        } else {
          await masterQuestion(q.id);
          q.is_mastered = true;
          updateMasterButtonEl(pmMasterBtn, true);
          showActionToast("已斩题，下次不再出现", "撤销", async () => {
            await unmasterQuestion(q.id);
            q.is_mastered = false;
            updateMasterButtonEl(pmMasterBtn, false);
          }, 3500);
        }
      } catch (e) { alert("操作失败：" + (e.message || e)); }
      finally { pmMasterBtn.disabled = false; }
    };
  }
  const pmCopyBtn = document.getElementById("pmCopyAiBtn");
  const pmCopyHandler = () => {
    const includeAnswer = Boolean(q.answered && (q.reference_answer || q.answered?.result?.reference_answer));
    const qPayload = {
      question_text: q.question_text,
      category: q.category,
      reference_answer: q.reference_answer || q.answered?.result?.reference_answer || "",
    };
    copyQuestionForAi(qPayload, pmCopyBtn, { includeAnswer });
  };
  if (pmCopyBtn) pmCopyBtn.onclick = pmCopyHandler;
  const pmQEl = document.getElementById("pmQuestionCopy");
  if (pmQEl) pmQEl.onclick = () => { if (!hasTextSelection()) pmCopyHandler(); };
}

function canRefreshJudgment(out) {
  return out.is_correct == null && (out.source || out.judge_by) === "pending" && Number.isSafeInteger(out.submission_id) && out.submission_id > 0;
}

async function refreshJudgment(out, button, isCurrent, render) {
  if (button.disabled || !canRefreshJudgment(out)) return;
  button.disabled = true;
  try {
    const latest = await requestJson("/api/submissions/" + out.submission_id + "/judgment");
    if (!isCurrent() || !canRefreshJudgment(out)) return;
    if (latest.submission_id !== out.submission_id) throw new Error("返回的作答记录不匹配");
    out.is_correct = latest.is_correct;
    out.source = latest.source;
    out.explanation = latest.explanation;
    if (latest.source !== "pending") out.error_reason = "";
    if (latest.source === "pending") button.textContent = "仍待判 · 再次刷新";
    else render();
  } catch (e) {
    if (isCurrent()) alert("刷新判题结果失败：" + e.message);
  } finally { button.disabled = false; }
}

function judgmentButton(out) {
  return canRefreshJudgment(out) ? "<button type='button' class='btn ghost sm' data-judgment='" + out.submission_id + "'>刷新判题结果</button>" : "";
}

function renderPracticeResult(q) {
  if (practice.current !== q) return;
  const res = document.getElementById("res");
  if (!res) return;
  const cached = q.answered;
  if (!cached || document.getElementById("ua").value !== cached.user_answer) {
    if (res.innerHTML) {
      res.className = "result";
      res.innerHTML = "";
    }
    return;
  }
  const out = cached.result;
  res.className = "result show " + (out.is_correct === true ? "ok" : out.is_correct === false ? "bad" : "");
  res.innerHTML = buildResultHtml(out);
  bindPracticeRefresh(q);
}

function bindPracticeRefresh(q) {
  const cached = q.answered;
  if (!cached || !canRefreshJudgment(cached.result)) return;
  const button = document.querySelector("#res [data-judgment]");
  if (!button) return;
  const sessionId = practice.sessionId;
  button.onclick = () => refreshJudgment(cached.result, button,
    () => practice.sessionId === sessionId && q.answered === cached,
    () => {
      // Cache the judgment on its original answer without replacing a newer draft or retry message.
      if (practice.current === q && document.getElementById("ua")?.value === cached.user_answer) renderPracticeResult(q);
    });
}

function buildResultHtml(out) {
  let cls = out.is_correct === true ? "ok" : out.is_correct === false ? "bad" : "";
  let txt = out.is_correct === true ? "✅ 答对了" : out.is_correct === false ? "❌ 答错了" :
    out.source === "cancelled" ? "判题已取消" :
    out.source === "pending" ? "⏳ 判题待重试（已记录）" : "无法自动评分";
  txt += "<br>" + escapeHtml(out.explanation || "");
  if (out.error_reason) txt += "<br><span class='muted'>错误原因：" + escapeHtml(out.error_reason) + "</span>";
  txt += "<br><span class='src'>判题来源：" + escapeHtml(out.source || "") + "</span>";
  txt += judgmentButton(out);
  if (out.reference_answer) {
    txt += "<div class='ref-answer'>" +
      "<div class='ref-title'>参考答案</div>" +
      "<div class='md'>" + renderMarkdown(out.reference_answer) + "</div></div>";
  }
  return "<div class='" + cls + "'>" + txt + "</div>";
}

async function pmSubmit() {
  const q = practice.current;
  if (!q || practice.loading || q.submitting) return;
  const uaEl = document.getElementById("ua");
  if (!uaEl) return;
  const ua = uaEl.value;
  if (!ua.trim()) { alert("请先输入答案"); return; }
  const cached = q.answered;
  if (cached && cached.user_answer === ua) return;
  const sessionId = practice.sessionId;
  let attempt = q.attempt;
  if (!attempt || attempt.user_answer !== ua) {
    attempt = { user_answer: ua, request_id: newRequestId() };
    q.attempt = attempt;
  }
  q.draft = ua;
  q.submitting = true;
  uaEl.disabled = true;
  updateSessionNav();
  let out;
  try {
    out = await requestJson("/api/answer", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question_id: q.id, user_answer: ua, request_id: attempt.request_id })
    });
    if (!out || !Object.hasOwn(out, "is_correct")) throw new Error("判题结果不完整");
  } catch (e) {
    if (sessionId !== practice.sessionId || practice.current !== q) return;
    const resEl = document.getElementById("res");
    if (!resEl) return;
    resEl.className = "result show bad";
    resEl.innerHTML = "<div class='bad'>未能确认判题结果：" + escapeHtml(e.message || "请检查后端服务") + "。可用原答案重试，不会重复记录同次提交。</div>";
    return;
  } finally {
    q.submitting = false;
    if (sessionId === practice.sessionId) {
      if (practice.current === q) {
        const input = document.getElementById("ua");
        if (input) input.disabled = false;
      }
      updateSessionNav();
    }
  }
  if (sessionId !== practice.sessionId) return;
  q.answered = { user_answer: ua, result: out };
  renderPracticeResult(q);
}

async function startPractice(id) {
  if (!id) return;
  const sessionId = ++practice.sessionId;
  practice.loading = true;
  // 从题库“练习”按钮进入：指定单题，但仍使用刷题页
  practice.isSingleQuestion = true;
  practice.history = [];
  practice.historyIdx = -1;
  practice.current = null;
  practice.seenIds = [];
  practice.seqOffset = 0;
  enterPracticeSession();
  updateSessionNav();
  const box = document.getElementById("sessionBox");
  box.innerHTML = "<p class='muted'>加载中…</p>";
  let q;
  try {
    const response = await fetch("/api/question/" + id);
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || ("HTTP " + response.status));
    q = payload;
  } catch (e) {
    if (sessionId !== practice.sessionId) return;
    box.innerHTML = "<p class='muted'>加载失败：" + escapeHtml(e.message || "请检查后端服务") + "</p>";
    return;
  } finally {
    if (sessionId === practice.sessionId) { practice.loading = false; updateSessionNav(); }
  }
  if (sessionId !== practice.sessionId) return;
  q.total = 1;
  practice.history = [q];
  practice.historyIdx = 0;
  renderSessionQuestion();
}

// 刷题模式：分类下拉与多选
async function loadPracticeCats() {
  let cats = [];
  let detailOk = false;
  try {
    cats = await requestJson("/api/categories/detail");
    detailOk = true;
  } catch (e) {
    // 兼容旧后端：降级到 /api/categories（只有名字，没有题数）
    try {
      const names = await requestJson("/api/categories");
      cats = (names || []).map(n => ({ name: n, count: null }));
    } catch (e2) { cats = []; }
  }
  practice.cats = cats;
  practice.catTotals = {};
  cats.forEach(c => practice.catTotals[c.name] = c.count || 0);

  const wrap = document.getElementById("pmCatGrid");
  wrap.innerHTML = "";

  if (!cats.length) {
    wrap.innerHTML = "<p class='muted'>分类加载失败，请检查后端服务是否已重启。</p>";
    practice.singleCat = "";
    practice.multiCats.clear();
    syncPracticeSelection();
    return;
  }

  if (!detailOk) {
    const tip = document.createElement("div");
    tip.className = "muted";
    tip.style.cssText = "width:100%;margin-bottom:12px;padding:10px 12px;background:#fff3cd;border:1px solid #ffeaa7;border-radius:8px;color:#856404;font-size:13px;";
    tip.innerHTML = "<b>分类题数不可用</b>：当前后端可能未返回题数统计与组卷接口。请刷新页面（Ctrl+F5）重试；若仍不可用，请确认后端已用最新代码启动。";
    wrap.appendChild(tip);
  }

  // 全部选项（仅单分类模式）
  const all = document.createElement("button");
  all.type = "button";
  all.className = "cat-chip" + (practice.scope === "single" && practice.singleCat === "" ? " active" : " disabled");
  const totalCount = cats.reduce((s, c) => s + (c.count || 0), 0);
  all.textContent = "全部" + (detailOk ? "（" + totalCount + "）" : "");
  all.dataset.cat = "";
  all.onclick = () => togglePracticeCat("");
  wrap.appendChild(all);

  cats.forEach(c => {
    const el = document.createElement("button");
    el.type = "button";
    el.className = "cat-chip";
    el.textContent = c.name + (detailOk ? "（" + c.count + "）" : "");
    el.dataset.cat = c.name;
    el.onclick = () => togglePracticeCat(c.name);
    wrap.appendChild(el);
  });

  // 默认选中第一个真实分类
  if (cats.length && !practice.singleCat && practice.scope === "single") {
    practice.singleCat = cats[0].name;
  }
  if (practice.multiCats.size === 0 && cats.length && practice.scope === "multi") {
    practice.multiCats.add(cats[0].name);
  }
  syncPracticeSelection();
}

function togglePracticeCat(cat) {
  if (practice.scope === "multi" && cat === "") return; // 多分类下「全部」禁用
  if (practice.scope === "single") {
    practice.singleCat = cat;
  } else {
    if (practice.multiCats.has(cat)) practice.multiCats.delete(cat);
    else practice.multiCats.add(cat);
  }
  syncPracticeSelection();
}

function syncPracticeSelection() {
  const single = practice.scope === "single";
  let selected = single ? [practice.singleCat] : Array.from(practice.multiCats);
  const allCategories = single && practice.singleCat === "";
  const total = allCategories
    ? Object.values(practice.catTotals).reduce((sum, count) => sum + count, 0)
    : selected.reduce((sum, category) => sum + (practice.catTotals[category] || 0), 0);

  document.querySelectorAll("#pmCatGrid .cat-chip").forEach(el => {
    const cat = el.dataset.cat;
    const isActive = single ? (practice.singleCat === cat) : practice.multiCats.has(cat);
    el.classList.toggle("active", isActive);
    el.classList.toggle("disabled", !single && cat === ""); // 全部只在单分类下可用
    el.disabled = !single && cat === "";
    el.setAttribute("aria-pressed", String(isActive));
  });

  document.getElementById("pmSelLabel").textContent = allCategories ? "" : "已选";
  document.getElementById("pmSelCount").textContent = allCategories ? "全部分类" : selected.length;
  document.getElementById("pmSelUnit").textContent = allCategories ? "· 共" : "个分类 · 共";
  document.getElementById("pmSelTotal").textContent = total;
}

function setPracticeMode(mode) {
  practice.mode = mode;
  document.querySelectorAll(".opt-card[data-mode]").forEach(c => {
    c.classList.toggle("active", c.dataset.mode === mode);
    c.setAttribute("aria-pressed", String(c.dataset.mode === mode));
  });
}
function setPracticeScope(scope) {
  practice.scope = scope;
  document.querySelectorAll(".opt-pill[data-scope]").forEach(p => {
    p.classList.toggle("active", p.dataset.scope === scope);
    p.setAttribute("aria-pressed", String(p.dataset.scope === scope));
  });
  if (scope === "single") {
    if (!practice.singleCat) practice.singleCat = practice.cats[0]?.name || "";
  }
  if (scope === "multi" && practice.multiCats.size === 0) {
    if (practice.singleCat) practice.multiCats.add(practice.singleCat);
  }
  syncPracticeSelection();
}

function practiceScopeParam() {
  if (practice.scope === "multi") {
    const arr = Array.from(practice.multiCats);
    if (!arr.length) return null;
    return "categories=" + encodeURIComponent(arr.join(","));
  }
  return "category=" + encodeURIComponent(practice.singleCat);
}

async function pmStart() {
  const sp = practiceScopeParam();
  if (sp === null) { alert("请先勾选至少一个分类"); return; }
  practice.sessionId++;
  practice.loading = false;
  practice.isSingleQuestion = false;
  practice.seenIds = [];
  practice.seqOffset = 0;
  practice.history = [];
  practice.historyIdx = -1;
  practice.current = null;
  practice.total = 0;
  document.getElementById("pmRoundTip").textContent = "";
  enterPracticeSession();
  await pmLoadNext();
}

// 加载下一道新题（从后端取）
async function pmLoadNext() {
  if (practice.loading) return;
  const sp = practiceScopeParam();
  if (sp === null) { alert("请先勾选至少一个分类"); return; }
  const sessionId = practice.sessionId;
  const mode = practice.mode;
  const nextSeenIds = practice.current && mode === "random"
    ? [...new Set([...practice.seenIds, practice.current.id])] : [...practice.seenIds];
  const nextOffset = practice.seqOffset + (practice.current && mode === "sequential" ? 1 : 0);
  practice.loading = true;
  updateSessionNav();
  const box = document.getElementById("sessionBox");
  if (!practice.current) box.innerHTML = "<p class='muted'>加载中…</p>";
  document.getElementById("pmRoundTip").textContent = "正在加载题目…";
  let url = "/api/practice/next?" + sp + "&mode=" + mode;
  let options;
  if (mode === "random") {
    if (nextSeenIds.length > 150) {
      options = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ seen_ids: nextSeenIds }) };
    } else {
      url += "&seen_ids=" + encodeURIComponent(nextSeenIds.join(","));
    }
  } else {
    url += "&offset=" + nextOffset;
  }
  let q;
  try {
    q = await requestJson(url, options);
  } catch (e) {
    if (sessionId === practice.sessionId) {
      document.getElementById("pmRoundTip").textContent = "加载失败：" + e.message + "。请重试下一题。";
      if (!practice.current) box.innerHTML = "<p class='muted'>题目未加载，请重试下一题。</p>";
    }
    return;
  } finally {
    if (sessionId === practice.sessionId) { practice.loading = false; updateSessionNav(); }
  }
  if (sessionId !== practice.sessionId) return;
  practice.seqOffset = nextOffset;
  practice.seenIds = mode === "random" && q.round_complete ? [q.id] : nextSeenIds;
  document.getElementById("pmRoundTip").textContent =
    q.round_complete ? "（本轮已刷完，已开启新一轮）" : "";

  practice.history.push(q);
  practice.historyIdx = practice.history.length - 1;
  renderSessionQuestion();
}

// 下一题：优先走历史前进，否则加载新题
async function pmNext() {
  if (practice.loading) return;
  if (practice.isSingleQuestion) {
    alert("当前是指定单题练习，返回配置后可选择分类刷题");
    return;
  }
  if (practice.historyIdx < practice.history.length - 1) {
    practice.historyIdx++;
    renderSessionQuestion();
  } else {
    await pmLoadNext();
  }
}

// 上一题：从历史记录回退
function pmPrev() {
  if (practice.loading) return;
  if (practice.historyIdx > 0) {
    practice.historyIdx--;
    renderSessionQuestion();
  }
}

function updateSessionMeta() {
  const q = practice.current;
  if (!q) return;
  let shown;
  if (practice.isSingleQuestion) {
    shown = 1;
  } else {
    shown = q.total - q.remaining;
  }
  const scopeText = practice.isSingleQuestion
    ? "指定题目练习"
    : (practice.scope === "multi" ? "多分类" : (practice.singleCat ? "单分类" : "全部分类"))
      + " · " + (practice.mode === "random" ? "随机" : "顺序");
  document.getElementById("pmSessionScope").textContent = scopeText;
  document.getElementById("pmSessionProgress").textContent = shown + " / " + q.total;
}

function updateSessionNav() {
  document.getElementById("pmPrev").disabled = practice.loading || practice.historyIdx <= 0;
  document.getElementById("pmNext2").disabled = practice.loading;
  const submitting = practice.current?.submitting;
  document.getElementById("pmSubmit").disabled = practice.loading || !practice.current || Boolean(submitting);
  document.getElementById("pmSubmit").textContent = submitting ? "判题中…" : "提交答案";
}

// ---------------- 错题本 ----------------
let wrongBookRequest = 0;
async function loadWrongBook() {
  const request = ++wrongBookRequest;
  const cat = document.getElementById("wbCategory").value.trim();
  const only = document.getElementById("wbOnlyReviewing").checked;
  const group = document.getElementById("wbGroupReason").checked;
  let url = "/api/wrong-book?";
  if (cat) url += "category=" + encodeURIComponent(cat) + "&";
  if (only) url += "only_reviewing=true&";
  if (group) url += "group_by_reason=true";
  let data = [];
  const body = document.getElementById("wbBody");
  const groups = document.getElementById("wbGroups");
  try { data = await requestJson(url); } catch (e) {
    if (request !== wrongBookRequest) return;
    body.innerHTML = "";
    body.parentElement.style.display = "none";
    groups.innerHTML = "<div class='empty' role='alert'>错题本加载失败：" + escapeHtml(e.message) + "。请点击刷新重试。</div>";
    return;
  }
  if (request !== wrongBookRequest) return;
  body.innerHTML = "";
  groups.innerHTML = "";
  const badge = { mastered: "easy", learning: "medium", reviewing: "hard" };
  const zh = { mastered: "已掌握", learning: "学习中", reviewing: "复习中" };

  if (group && data.groups) {
    body.parentElement.style.display = "none";
    if (!data.groups.length) {
      groups.innerHTML = "<div class='empty'>当前筛选条件下暂无错题。</div>";
      return;
    }
    data.groups.forEach(g => {
      const wrap = document.createElement("div");
      wrap.className = "reason-group";
      wrap.innerHTML =
        "<div class='reason-head'><span>" + escapeHtml(g.reason || "未归类") + "</span><span class='muted'>" + g.items.length + " 题</span></div>" +
        "<div class='reason-body'>" + g.items.map((it, idx) =>
          "<div class='reason-item'><div class='reason-item-head'><div class='rt copyable-q' data-ri='" + idx + "'>" + escapeHtml(it.question_text) + "</div><button type='button' class='copy-ai-btn' data-ri='" + idx + "'>🤖 问AI</button></div>" +
          "<div class='meta'>" + escapeHtml(it.category || "未分类") + " · 错 " + (it.wrong_count || 1) + " 次 · " + escapeHtml(zh[it.mastery] || it.mastery || "") + "</div></div>"
        ).join("") + "</div>";
      groups.appendChild(wrap);
      wrap.querySelectorAll("[data-ri]").forEach(node => {
        const it = g.items[Number(node.dataset.ri)];
        if (!it) return;
        node.onclick = () => {
          if (node.tagName !== "BUTTON" && hasTextSelection()) return;
          copyQuestionForAi(it, node.tagName === "BUTTON" ? node : null, { includeAnswer: false });
        };
      });
    });
    return;
  }

  if (!data.length) {
    body.parentElement.style.display = "none";
    groups.innerHTML = "<div class='empty'>当前筛选条件下暂无错题。</div>";
    return;
  }
  body.parentElement.style.display = "";
  data.forEach(r => {
    const tr = document.createElement("tr");
    const mastered = r.mastery === "mastered";
    tr.innerHTML =
      "<td>" + escapeHtml(r.question_text) +
        "<div class='muted'>曾答：" + escapeHtml(r.last_user_answer || "") + "</div></td>" +
      "<td>" + escapeHtml(r.category || "未分类") + "</td>" +
      "<td>" + escapeHtml(r.error_reason || "—") + "</td>" +
      "<td>" + (r.wrong_count || 1) + "</td>" +
      "<td>" + (r.first_wrong_at || "").slice(0, 10) + "</td>" +
      "<td><span class='badge " + (badge[r.mastery] || "easy") + "'>" + escapeHtml(zh[r.mastery] || r.mastery || "") + "</span></td>" +
      "<td><div class='wb-acts'><button type='button' class='copy-ai-btn wb-copy-ai'>🤖 问AI</button><button class='btn ghost sm' data-id='" + escapeHtml(String(r.question_id)) + "'" + (mastered ? " disabled" : "") + ">" + (mastered ? "已掌握" : "标记掌握") + "</button></div></td>";
    body.appendChild(tr);
    const wbCopy = typeof tr.querySelector === "function" ? tr.querySelector(".wb-copy-ai") : null;
    if (wbCopy) wbCopy.onclick = () => copyQuestionForAi(r, wbCopy, { includeAnswer: false });
  });
  body.querySelectorAll("button[data-id]").forEach(b => {
    b.onclick = async () => {
      if (b.disabled) return;
      b.disabled = true;
      try {
        await requestJson("/api/wrong-book/" + b.dataset.id + "/master", { method: "POST" });
        await loadWrongBook();
      } catch (e) { alert("标记失败：" + e.message); }
      finally { b.disabled = false; }
    };
  });
}

async function exportWrongBookPDF() {
  const cat = (document.getElementById("wbCategory").value || "").trim();
  const only = !!document.getElementById("wbOnlyReviewing").checked;
  const qs = ["download=true"];
  if (cat) qs.push("category=" + encodeURIComponent(cat));
  if (only) qs.push("only_reviewing=true");
  const url = "/api/wrong-book/export-pdf?" + qs.join("&");
  const bridge = globalThis.InterviewMobile;
  if (bridge && typeof bridge.isNative === "function" && bridge.isNative() && typeof bridge.exportFile === "function") {
    try {
      const out = await bridge.exportFile(url, "wrong_book_export.pdf", "application/pdf");
      if (out && out.empty) alert("当前筛选条件下暂无错题可导出。");
    } catch (e) {
      alert("导出失败：" + (e.message || e));
    }
    return;
  }
  try {
    const res = await fetch(url);
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error(data.detail || ("HTTP " + res.status));
    }
    const exportCount = res.headers && typeof res.headers.get === "function"
      ? res.headers.get("X-Export-Count")
      : null;
    if (exportCount === "0") {
      alert("当前筛选条件下暂无错题可导出。");
      return;
    }
    const blob = await res.blob();
    const objUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = objUrl;
    a.download = "wrong_book_export.pdf";
    try {
      document.body.appendChild(a);
      a.click();
    } finally {
      if (typeof a.remove === "function") a.remove();
      URL.revokeObjectURL(objUrl);
    }
  } catch (e) {
    alert("导出失败：" + (e.message || e));
  }
}

async function exportWrongBookMD() {
  const cat = document.getElementById("wbCategory").value.trim();
  const only = document.getElementById("wbOnlyReviewing").checked;
  const group = document.getElementById("wbGroupReason").checked;
  const qs = [];
  if (cat) qs.push("category=" + encodeURIComponent(cat));
  if (only) qs.push("only_reviewing=true");
  if (group) qs.push("group_by_reason=true");
  const url = "/api/wrong-book/export-md" + (qs.length ? "?" + qs.join("&") : "");
  const bridge = globalThis.InterviewMobile;
  if (bridge && typeof bridge.isNative === "function" && bridge.isNative() && typeof bridge.exportFile === "function") {
    try {
      await bridge.exportFile(url, "wrong_book_export.md", "text/markdown;charset=utf-8");
    } catch (e) {
      alert("导出 Markdown 失败：" + (e.message || e));
    }
    return;
  }
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error("HTTP " + res.status);
    const md = await res.text();
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "wrong_book_export.md";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(a.href);
  } catch (e) {
    alert("导出 Markdown 失败：" + e);
  }
}

// ---------------- 复习（每日上限防雪崩） ----------------
let reviewDailyLimit = 20;
let reviewRequest = 0;
async function loadReview() {
  const request = ++reviewRequest;
  let items = [];
  let totalDue = 0;
  const list = document.getElementById("reviewList");
  const metaBar = document.getElementById("reviewMetaBar");
  const metaText = document.getElementById("reviewMetaText");
  const limitToggle = document.getElementById("reviewLimitToggle");
  try {
    const url = reviewDailyLimit > 0 ? "/api/review/due?limit=" + reviewDailyLimit : "/api/review/due";
    const resp = await fetch(url);
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const hdr = resp.headers && typeof resp.headers.get === "function" ? resp.headers.get("X-Review-Total-Due") : null;
    items = await resp.json();
    if (request !== reviewRequest) return;
    totalDue = hdr ? (parseInt(hdr, 10) || items.length) : items.length;
  } catch (e) {
    if (request !== reviewRequest) return;
    list.innerHTML = "<div class='empty' role='alert'>复习计划加载失败：" + escapeHtml(e.message) + "。请重新进入本页重试。</div>";
    if (metaBar) metaBar.hidden = true;
    return;
  }
  if (metaBar && metaText && limitToggle) {
    if (totalDue > 0) {
      metaBar.hidden = false;
      metaText.textContent = reviewDailyLimit > 0 && totalDue > items.length
        ? "防雪崩模式：本轮展示前 " + items.length + " 题 / 共 " + totalDue + " 题到期（优先薄弱）"
        : "当前共 " + totalDue + " 题到期";
      limitToggle.hidden = totalDue <= 20 && reviewDailyLimit > 0;
      limitToggle.textContent = reviewDailyLimit > 0 ? "查看全部 (" + totalDue + ")" : "每日 20 题防雪崩";
      limitToggle.onclick = () => {
        reviewDailyLimit = reviewDailyLimit > 0 ? 0 : 20;
        loadReview();
      };
    } else {
      metaBar.hidden = true;
    }
  }
  list.innerHTML = "";
  if (!items.length) { list.innerHTML = "<div class='empty'>🎉 当前没有待复习的题目。</div>"; return; }
  items.forEach(it => {
    const el = document.createElement("div");
    el.className = "review-item";
    el.innerHTML =
      "<div class='qt copyable-q' title='点击复制题目问 AI'>" + escapeHtml(it.question_text) + "</div>" +
      "<div class='meta'><span class='tag'>" + escapeHtml(it.category) + "</span>" +
      "<span class='muted'>第 " + (it.stage || 1) + " 阶梯 · 已错 " + it.wrong_count + " 次</span></div>" +
      "<div class='acts'><button class='btn sm' data-r='1'>记住了</button>" +
      "<button class='btn ghost sm' data-r='0'>还没记住</button>" +
      "<button type='button' class='master-btn' data-m='1'>🔪 斩题</button>" +
      "<button type='button' class='copy-ai-btn' data-copy-ai='1'>🤖 复制问AI</button></div>";
    list.appendChild(el);
    const rvCopyBtn = typeof el.querySelector === "function" ? el.querySelector("[data-copy-ai='1']") : null;
    if (rvCopyBtn) rvCopyBtn.onclick = () => copyQuestionForAi(it, rvCopyBtn, { includeAnswer: false });
    const rvQt = typeof el.querySelector === "function" ? el.querySelector(".qt") : null;
    if (rvQt) rvQt.onclick = () => { if (!hasTextSelection()) copyQuestionForAi(it, rvCopyBtn, { includeAnswer: false }); };
    const rvMasterBtn = typeof el.querySelector === "function" ? el.querySelector("[data-m='1']") : null;
    if (rvMasterBtn) {
      rvMasterBtn.onclick = async () => {
        try {
          await masterQuestion(it.question_id);
          showActionToast("已斩题（移出练习池）", "撤销", () => unmasterQuestion(it.question_id), 3500);
        } catch (e) { alert("斩题失败：" + (e.message || e)); }
      };
    }
    const expected = {
      stage: it.stage,
      wrong_count: it.wrong_count,
      review_count: it.review_count,
      status: it.status,
      version: it.version,
      schedule_mode: it.active_schedule_mode || it.schedule_mode
    };
    el.querySelector("[data-r='1']").onclick = () => review(it.question_id, true, el, expected);
    el.querySelector("[data-r='0']").onclick = () => review(it.question_id, false, el, expected);
  });
}
const reviewPending = new Set();
async function review(id, remembered, card, expected = {}) {
  const version = memSync.sourceVersion;
  const key = version + ":" + id;
  if (reviewPending.has(key)) return;
  reviewPending.add(key);
  const buttons = card ? card.querySelectorAll("button") : [];
  buttons.forEach(button => { button.disabled = true; });
  try {
    const rvRes = await requestJson("/api/review/" + id, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        remembered,
        expected_stage: expected?.stage,
        expected_wrong_count: expected?.wrong_count,
        expected_review_count: expected?.review_count,
        expected_status: expected?.status,
        expected_version: expected?.version,
        expected_schedule_mode: expected?.schedule_mode
      })
    });
    if (version !== memSync.sourceVersion) return;
    await loadReview();
    if (version === memSync.sourceVersion && rvRes?.suggest_master) {
      showActionToast("已多次记住，可斩题移出", "🔪 斩题", () => {
        masterQuestion(id).then(() => showActionToast("已斩题", "撤销", () => unmasterQuestion(id))).catch(() => {});
      }, 4500);
    }
  } catch (e) {
    if (version !== memSync.sourceVersion) return;
    alert("复习结果保存失败：" + e.message + (e?.status === 409 ? "，已自动刷新最新列表。" : "。请重试。"));
    if (e?.status === 409) {
      try { await loadReview(); } catch (_) {}
    }
  }
  finally {
    reviewPending.delete(key);
    buttons.forEach(button => { button.disabled = false; });
  }
}

// ---------------- 热力图（GitHub 风格 + 多年历史） ----------------
let heatmapRequest = 0;
async function loadHeatmap() {
  const request = ++heatmapRequest;
  let data = [];
  try { data = await requestJson("/api/activity"); } catch (e) {
    if (request !== heatmapRequest) return;
    document.getElementById("hmTotal").textContent = "—";
    document.getElementById("hmAccuracy").textContent = "—";
    document.getElementById("hmStreak").textContent = "—";
    document.getElementById("hmRangeInfo").textContent = "";
    document.getElementById("heatmapDays").innerHTML = "";
    document.getElementById("heatmapGrid").innerHTML = "";
    const tip = document.getElementById("tip");
    if (tip) tip.style.opacity = 0;
    const note = document.getElementById("hmNote");
    note.textContent = "热力图加载失败：" + (e.message || e) + "。 ";
    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "btn ghost sm";
    retryBtn.textContent = "重试";
    retryBtn.onclick = () => loadHeatmap();
    note.appendChild(retryBtn);
    return;
  }
  if (request !== heatmapRequest) return;
  const map = {};
  data.forEach(d => { map[d.day] = d; });

  const range = document.getElementById("hmRange").value;
  const today = new Date(); today.setHours(0, 0, 0, 0);
  let weeks = 53;
  if (range === "2") weeks = 106;
  if (range === "all") {
    // 根据最早记录或默认近两年
    const first = data.length ? parseLocalDay(data[0].day) : new Date(today);
    const daysSpan = Math.ceil((today - first) / (1000 * 60 * 60 * 24));
    weeks = Math.max(53, Math.ceil(daysSpan / 7) + 2);
  }

  // 结束于本周六，确保今天落在图内
  const end = new Date(today);
  end.setDate(today.getDate() + (6 - today.getDay()));
  const start = new Date(end);
  start.setDate(end.getDate() - weeks * 7 + 1);

  document.getElementById("hmRangeInfo").textContent =
    "展示 " + formatDate(start) + " 至 " + formatDate(end);

  const visible = data.filter(d => {
    const day = parseLocalDay(d.day);
    return day >= start && day <= today;
  });
  const total = visible.reduce((sum, d) => sum + (d.answered || 0), 0);
  const correct = visible.reduce((sum, d) => sum + (d.correct || 0), 0);
  const wrong = visible.reduce((sum, d) => sum + (d.wrong || 0), 0);
  const judged = correct + wrong;
  let streak = 0;
  const cursor = new Date(today);
  if (!((map[formatDate(cursor)] || {}).answered > 0)) {
    cursor.setDate(cursor.getDate() - 1);
  }
  while ((map[formatDate(cursor)] || {}).answered > 0) {
    streak++;
    cursor.setDate(cursor.getDate() - 1);
  }
  document.getElementById("hmTotal").textContent = total;
  document.getElementById("hmAccuracy").textContent = judged ? Math.round(correct * 100 / judged) + "%" : "—";
  document.getElementById("hmStreak").textContent = streak;
  document.getElementById("hmNote").textContent = total
    ? "颜色越深，代表当天完成的题目越多。点击或悬停格子可查看详情。"
    : "从今天开始答第一题，点亮属于你的学习轨迹。";

  const daysEl = document.getElementById("heatmapDays");
  const grid = document.getElementById("heatmapGrid");
  daysEl.innerHTML = "";
  grid.innerHTML = "";
  const tip = document.getElementById("tip");
  if (tip) tip.style.opacity = 0;
  const lv = ["var(--lv0)", "var(--lv1)", "var(--lv2)", "var(--lv3)", "var(--lv4)"];
  const lvl = n => (n === 0 ? 0 : n <= 2 ? 1 : n <= 5 ? 2 : n <= 9 ? 3 : 4);

  const dnames = ["日", "一", "二", "三", "四", "五", "六"];
  const showLabel = [false, true, false, true, false, true, false];
  for (let d = 0; d < 7; d++) {
    const el = document.createElement("div");
    el.className = "dlabel";
    el.textContent = showLabel[d] ? dnames[d] : "";
    daysEl.appendChild(el);
  }

  let prevMonth = null;
  for (let w = 0; w < weeks; w++) {
    const col = document.createElement("div");
    col.className = "week";
    const weekStart = new Date(start);
    weekStart.setDate(start.getDate() + w * 7);
    const mname = (weekStart.getMonth() + 1) + "月";
    const monthLabel = document.createElement("div");
    monthLabel.className = "month-label";
    monthLabel.textContent = mname !== prevMonth ? mname : "";
    col.appendChild(monthLabel);
    prevMonth = mname;

    for (let d = 0; d < 7; d++) {
      const dt = new Date(start);
      dt.setDate(start.getDate() + w * 7 + d);
      const cell = document.createElement("div");
      cell.className = "day";
      if (dt > today) { cell.classList.add("is-future"); col.appendChild(cell); continue; }
      const key = dt.getFullYear() + "-" + String(dt.getMonth() + 1).padStart(2, "0") + "-" + String(dt.getDate()).padStart(2, "0");
      const rec = map[key];
      const n = rec ? rec.answered : 0;
      cell.style.background = lv[lvl(n)];
      const c = rec ? rec.correct : 0, wn = rec ? rec.wrong : 0;
      cell.title = key + " · 答题 " + n + " 道（对" + c + "/错" + wn + "）";
      cell.addEventListener("mousemove", ev => {
        tip.style.opacity = 1;
        tip.textContent = key + " · 答题 " + n + " 道（对" + c + "/错" + wn + "）";
        tip.style.left = (ev.clientX + 12) + "px";
        tip.style.top = (ev.clientY + 12) + "px";
      });
      cell.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
      col.appendChild(cell);
    }
    grid.appendChild(col);
  }

  // 自动滚动到最右侧（今天）
  setTimeout(() => {
    if (request !== heatmapRequest) return;
    const scroll = document.getElementById("heatmapScroll");
    if (scroll) scroll.scrollLeft = scroll.scrollWidth;
  }, 0);
}

function parseLocalDay(value) {
  const [year, month, day] = value.split("-").map(Number);
  return new Date(year, month - 1, day);
}

function formatDate(d) {
  return d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
}

// ---------------- 设置 ----------------
let settingsRequest = 0;
let settingsSaving = false;
const SETTINGS_CONTROL_IDS = ["setEmail", "setPush", "setSteps", "setBase", "setScheduleMode", "saveSettings"];
function resetSettingsForSourceChange() {
  // A late POST from the previous server must not unlock this server's form.
  settingsRequest++;
  settingsSaving = false;
  for (const id of SETTINGS_CONTROL_IDS) {
    if (id === "saveSettings") continue;
    const input = document.getElementById(id);
    input.value = "";
    delete input.dataset.savedValue;
  }
  if (!document.getElementById("settings").classList.contains("active")) return;
  document.getElementById("setMsg").textContent = "正在加载当前服务器的设置…";
  loadSettings();
}
function setSettingsFormDisabled(disabled) {
  for (const id of SETTINGS_CONTROL_IDS) {
    const el = document.getElementById(id);
    if (el) el.disabled = disabled;
  }
}
async function loadSettings() {
  if (settingsSaving) return false;
  const request = ++settingsRequest;
  let s = {};
  setSettingsFormDisabled(true);
  try { s = await requestJson("/api/settings"); } catch (e) {
    if (request !== settingsRequest || settingsSaving) return false;
    document.getElementById("setMsg").textContent = "设置加载失败：" + e.message + "。请重新进入本页重试。";
    return false;
  }
  if (request !== settingsRequest || settingsSaving) return false;
  document.getElementById("setEmail").value = s.email || "";
  document.getElementById("setPush").value = s.push_time || "09:00";
  document.getElementById("setSteps").value = s.ebbinghaus_steps || "1,2,4,7,15,30,60";
  document.getElementById("setBase").value = s.app_base_url || "";
  const modeEl = document.getElementById("setScheduleMode");
  if (modeEl) modeEl.value = s.schedule_mode === "sm2" ? "sm2" : "ebbinghaus";
  for (const id of SETTINGS_CONTROL_IDS) {
    const input = document.getElementById(id);
    if (input && id !== "saveSettings") input.dataset.savedValue = input.value;
  }
  document.getElementById("setMsg").textContent = "";
  setSettingsFormDisabled(false);
  return true;
}
async function saveSettings() {
  if (settingsSaving) return;
  const msg = document.getElementById("setMsg");
  const modeEl = document.getElementById("setScheduleMode");
  const payload = {
    email: document.getElementById("setEmail").value,
    push_time: document.getElementById("setPush").value,
    ebbinghaus_steps: document.getElementById("setSteps").value,
    app_base_url: document.getElementById("setBase").value
  };
  if (modeEl) payload.schedule_mode = modeEl.value;
  settingsSaving = true;
  const request = ++settingsRequest;
  setSettingsFormDisabled(true);
  msg.textContent = "保存中…";
  try {
    const response = await fetch("/api/settings", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || ("HTTP " + response.status));
    }
    if (request === settingsRequest) {
      settingsSaving = false;
      const expectedAfterReload = request + 1;
      const loaded = await loadSettings();
      if (settingsRequest === expectedAfterReload) {
        if (loaded) {
          msg.textContent = "已保存";
        } else {
          msg.textContent = "设置已提交，但重新加载确认失败，请刷新页面核对最新配置。";
        }
        setSettingsFormDisabled(false);
      }
    }
  } catch (e) {
    if (request === settingsRequest) {
      settingsSaving = false;
      msg.textContent = "保存失败：" + (e.message || "请检查后端服务");
      setSettingsFormDisabled(false);
    }
  }
}

// ---------------- 智能组卷 / 模拟面试 ----------------
// 一次性渲染全部题 -> 底部一次性提交 -> 整卷复盘。
const quiz = { items: [], mode: "practice", results: [], box: null, generation: 0, submitting: false, attempt: null, reportMode: "practice" };

async function loadQuizCats() {
  let cats = [];
  try { cats = await requestJson("/api/categories"); } catch (e) { cats = []; }
  const sel = document.getElementById("qCat");
  if (!sel) return;
  const cur = sel.value;
  sel.innerHTML = "<option value=''>全部</option>";
  cats.forEach(c => {
    const o = document.createElement("option");
    o.value = c; o.textContent = c;
    sel.appendChild(o);
  });
  if (cur) sel.value = cur;
}

function setQuizMode(m) {
  quiz.mode = m;
  document.querySelectorAll(".qmode").forEach(b => b.classList.toggle("active", b.dataset.qmode === m));
}

async function qStart() {
  if (quiz.submitting) return;
  const generation = ++quiz.generation;
  quiz.attempt = null;
  quiz.items = [];
  quiz.results = [];
  const count = parseInt(document.getElementById("qCount").value, 10) || 10;
  const category = document.getElementById("qCat").value;
  const company = document.getElementById("qCompany").value.trim();
  const strategy = document.querySelector("input[name='qstrategy']:checked").value;
  const box = document.getElementById("quizBox");
  quiz.box = box;
  box.innerHTML = "<p class='muted'>组卷中…</p>";
  document.getElementById("qProgress").textContent = "";
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 8000);
  let items;
  try {
    const url = "/api/quiz/generate?count=" + count +
      "&category=" + encodeURIComponent(category) +
      "&company=" + encodeURIComponent(company) +
      "&mode=" + encodeURIComponent(strategy);
    const res = await fetch(url, { signal: ctrl.signal });
    if (generation !== quiz.generation) return;
    if (!res.ok) {
      const error = await res.json().catch(() => ({}));
      if (generation !== quiz.generation) return;
      const detail = typeof error.detail === "string" ? error.detail : "HTTP " + res.status;
      box.innerHTML = "<p class='muted'>组卷失败：" + escapeHtml(detail) + "</p>";
      return;
    }
    items = await res.json();
  } catch (e) {
    if (generation !== quiz.generation) return;
    const msg = (e && e.name === "AbortError")
      ? "组卷超时（8 秒无响应），请检查后端服务是否已启动。"
      : ("组卷失败：" + (e.message || e));
    box.innerHTML = "<p class='muted'>" + escapeHtml(msg) + "</p>";
    return;
  } finally {
    clearTimeout(timer);
  }
  if (generation !== quiz.generation) return;
  if (!items.length) { box.innerHTML = "<p class='muted'>该范围内没有题目，换个条件试试。</p>"; return; }
  quiz.items = items;
  quiz.results = [];
  qRenderAll();
}

// 一次性渲染整卷：每题一个 #qa-{id} 锚点 + 答案输入框；底部"提交整卷"按钮。
function qRenderAll() {
  const box = quiz.box;
  const N = quiz.items.length;
  const prog = document.getElementById("qProgress");
  if (prog) prog.textContent = "共 " + N + " 题 · 一次性作答后提交";

  // 顶部：题目导航条
  const nav = quiz.items.map((q, i) =>
    "<a class='qnav-chip' href='#qa-" + q.id + "' data-id='" + q.id + "'>" + (i + 1) + "</a>"
  ).join("");

  // 每题：题面 + 答案框
  const list = quiz.items.map((q, i) => {
    const dm = diffMeta(q.difficulty);
    const badge = dm && dm.label ? "<span class='badge " + dm.cls + "'>" + dm.label + "</span>" : "";
    return ""
      + "<div class='qbox session-qbox' id='qa-" + q.id + "'>"
      +   "<div class='qmeta'>"
      +     "<span class='pill'>第 " + (i + 1) + " / " + N + " 题</span>"
      +     (q.category ? "<span class='pill'>" + escapeHtml(q.category) + "</span>" : "")
      +     (q.platform ? "<span class='tag company'>" + escapeHtml(q.platform) + "</span>" : "")
      +     badge
      +     "<span class='muted'>#" + q.id + "</span>"
      +   "</div>"
      +   "<div class='qtext'>" + renderMarkdown(q.question_text || "") + "</div>"
      +   "<textarea class='qa-input' data-qid='" + q.id + "' rows='4' placeholder='在此输入你的答案…'></textarea>"
      +   "<div class='qresult' data-qid='" + q.id + "'></div>"
      + "</div>";
  }).join("");

  box.innerHTML =
      "<div class='qnav'>" + nav + "</div>"
    + "<div id='qList'>" + list + "</div>"
    + "<div class='qbar'>"
    +   "<button class='btn ghost' id='qCancel'>取消重出卷</button>"
    +   "<button class='btn' id='qSubmitAll'>提交整卷</button>"
    + "</div>";

  // 提交按钮
  const submitBtn = document.getElementById("qSubmitAll");
  if (submitBtn) submitBtn.onclick = qSubmitAll;
  const cancelBtn = document.getElementById("qCancel");
  if (cancelBtn) cancelBtn.onclick = qReset;

  // 导航 chip：点击平滑滚动到对应题
  box.querySelectorAll(".qnav-chip").forEach(chip => {
    chip.addEventListener("click", (e) => {
      e.preventDefault();
      const target = document.getElementById("qa-" + chip.dataset.id);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
}

function qReset() {
  if (quiz.submitting) return;
  if (!confirm("确定放弃当前卷面，重新出卷？")) return;
  quiz.generation++;
  quiz.attempt = null;
  quiz.items = []; quiz.results = [];
  if (quiz.box) quiz.box.innerHTML = "";
  document.getElementById("qProgress").textContent = "";
}

async function qSubmitAll() {
  if (quiz.submitting || !quiz.items.length) return;
  const box = quiz.box;
  if (!box) return;
  const inputs = box.querySelectorAll(".qa-input");
  const payload = {
    items: Array.from(inputs).map(inp => ({
      question_id: parseInt(inp.dataset.qid, 10),
      user_answer: inp.value || "",
    })),
  };
  const answered = payload.items.filter(it => (it.user_answer || "").trim()).length;
  if (!answered) { alert("请至少回答一题再提交"); return; }
  if (answered < payload.items.length) {
    if (!confirm("还有 " + (payload.items.length - answered) + " 题未作答，仍要提交吗？")) return;
  }
  const generation = quiz.generation;
  const submittedItems = quiz.items.map(item => ({ ...item }));
  const submittedMode = quiz.mode;
  const fingerprint = JSON.stringify(payload.items);
  if (!quiz.attempt || quiz.attempt.fingerprint !== fingerprint) {
    quiz.attempt = { fingerprint, request_id: newRequestId() };
  }
  payload.request_id = quiz.attempt.request_id;
  quiz.submitting = true;
  document.getElementById("qStart").disabled = true;

  const submitBtn = document.getElementById("qSubmitAll");
  const cancelBtn = document.getElementById("qCancel");
  if (submitBtn) { submitBtn.disabled = true; submitBtn.textContent = "判题中…"; }
  if (cancelBtn) cancelBtn.disabled = true;
  // 锁住所有输入框
  inputs.forEach(inp => inp.disabled = true);

  let data = { results: [] };
  try {
    const r = await fetch("/api/quiz/submit", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!r.ok) {
      const t = await r.text();
      throw new Error("HTTP " + r.status + " " + t.slice(0, 200));
    }
    data = await r.json();
    const byId = new Map((data.results || []).map(result => [result.question_id, result]));
    if (submittedItems.some(item => !byId.has(item.id))) throw new Error("判题结果不完整，请用原卷面重试");
    if (generation !== quiz.generation) return;
    quiz.results = submittedItems.map(q => ({ q, out: byId.get(q.id) }));
    quiz.reportMode = submittedMode;
  } catch (e) {
    if (generation !== quiz.generation) return;
    alert("提交失败：" + e.message);
    if (submitBtn) { submitBtn.disabled = false; submitBtn.textContent = "提交整卷"; }
    if (cancelBtn) cancelBtn.disabled = false;
    inputs.forEach(inp => inp.disabled = false);
    return;
  } finally {
    if (generation === quiz.generation) {
      quiz.submitting = false;
      document.getElementById("qStart").disabled = false;
    }
  }
  if (generation !== quiz.generation) return;
  qShowReport();
}

// 整卷复盘：每题展示【题面 / 我的答案 / 参考答案 / 判题结果】
function quizResultStatus(out) {
  if (out.is_correct === true) return "correct";
  if (out.is_correct === false) return "wrong";
  const source = out.source || out.judge_by;
  if (source === "pending") return "pending";
  if (source === "cancelled" || out.error_reason === "question_missing") return "unavailable";
  return (out.user_answer || "").trim() ? "unavailable" : "skipped";
}

function qShowReport() {
  const box = quiz.box;
  const results = quiz.results;
  const total = results.length;
  const correct = results.filter(r => r.out.is_correct === true).length;
  const wrong = results.filter(r => r.out.is_correct === false).length;
  const pending = results.filter(r => quizResultStatus(r.out) === "pending").length;
  const unavailable = results.filter(r => quizResultStatus(r.out) === "unavailable").length;
  const skipped = total - correct - wrong - pending - unavailable;
  const graded = correct + wrong;
  const scoreTotal = pending ? graded : total - unavailable;
  const acc = scoreTotal ? Math.round(correct / scoreTotal * 100) : 0;
  const grade = quiz.reportMode === "interview" && !pending && scoreTotal
    ? (acc >= 80 ? "优秀" : acc >= 60 ? "良好" : "需加强")
    : null;

  // 统计
  let html = "<div class='report'>";
  if (quiz.reportMode === "interview") {
    html += "<h3>🎤 模拟面试报告</h3>";
    html += pending
      ? "<div class='rp-score'>评分未完成：" + pending + " 题待判，暂不评级</div>"
      : scoreTotal ? "<div class='rp-score'>得分 <b>" + acc + "</b> 分 · 评级 <b>" + grade + "</b> · 答对 " + correct + " / " + scoreTotal + "</div>"
      : "<div class='rp-score'>无可计分题目</div>";
  } else {
    html += "<h3>🎯 智能组卷复盘</h3>";
    html += "<div class='rp-score'>答对 <b>" + correct + "</b> / " + total +
      " · 答错 " + wrong + " · 未作答 " + skipped + " · 待判 " + pending +
      (scoreTotal ? " · " + (pending ? "已判正确率" : "正确率") + " <b>" + acc + "%</b>" : "") + "</div>";
  }
  if (pending) html += "<p class='muted' role='status'>判题服务恢复后会在后台重试。</p>";
  if (unavailable) html += "<p class='muted'>无法评分 " + unavailable + " 题，已从计分题数中扣除。</p>";

  // 薄弱点统计
  const weakCats = {};
  results.filter(r => r.out.is_correct === false).forEach(r => {
    const c = (r.q && r.q.category) || "未分类";
    weakCats[c] = (weakCats[c] || 0) + 1;
  });
  const catList = Object.entries(weakCats).sort((a, b) => b[1] - a[1]);
  if (catList.length) {
    html += "<div class='rp-sec'><div class='ref-title'>薄弱点（建议重点复习）</div>";
    html += catList.map(([c, n]) => "<span class='tag company'>" + escapeHtml(c) + " ×" + n + "</span>").join(" ");
    html += "</div>";
  }

  // 导航条（复盘用）
  const nav = results.map((r, i) => {
    const cls = r.out.is_correct === true ? "ok"
              : r.out.is_correct === false ? "bad"
              : "skip";
    return "<a class='qnav-chip " + cls + "' href='#qr-" + r.q.id + "'>" + (i + 1) + "</a>";
  }).join("");
  html += "<div class='qnav'>" + nav + "</div>";

  // 逐题详情
  html += "<div class='rp-sec'><div class='ref-title'>逐题复盘</div>";
  results.forEach((r, i) => {
    const o = r.out;
    const tag = o.is_correct === true ? "✅ 答对"
              : o.is_correct === false ? "❌ 答错"
              : quizResultStatus(o) === "unavailable" ? "无法评分" : quizResultStatus(o) === "pending" ? "⏳ 待判题" : "⚠️ 未作答";
    const tagCls = o.is_correct === true ? "ok" : o.is_correct === false ? "bad" : "skip";
    html += "<div class='rp-wrong' id='qr-" + r.q.id + "'>"
      + "<div class='rt'>"
      +   "<span class='pill'>第 " + (i + 1) + " 题</span>"
      +   "<span class='badge " + tagCls + "'>" + tag + "</span>"
      +   judgmentButton(o)
      +   (r.q.category ? "<span class='pill'>" + escapeHtml(r.q.category) + "</span>" : "")
      + "</div>"
      + "<div class='qtext' style='margin-top:6px'>" + renderMarkdown(r.q.question_text || "") + "</div>"
      + "<div class='ref-answer'>"
      +   "<div class='ref-title'>我的答案</div>"
      +   "<div class='md'>"
      +     (o.user_answer && o.user_answer.trim()
            ? ("<pre style='white-space:pre-wrap;margin:0'>" + escapeHtml(o.user_answer) + "</pre>")
            : "<span class='muted'>（未作答）</span>")
      +   "</div>"
      + "</div>";
    if (o.explanation) {
      html += "<div class='ref-answer'>"
        +   "<div class='ref-title'>判官评语</div>"
        +   "<div class='md'>" + escapeHtml(o.explanation) + "</div>"
        + "</div>";
    }
    if (o.error_reason) {
      html += "<div class='muted' style='margin-top:4px'>错误原因：" + escapeHtml(o.error_reason) + "</div>";
    }
    html += "<div class='ref-answer'>"
      +   "<div class='ref-title'>参考答案</div>"
      +   "<div class='md'>" + renderMarkdown(o.reference_answer || "（暂无参考答案）") + "</div>"
      + "</div>"
      + "</div>";
  });
  html += "</div>";

  html += "<div style='margin-top:12px'>"
        +   "<button class='btn' id='qAgain'>再来一组</button>"
        +   "<button class='btn ghost' id='qBackCfg' style='margin-left:8px'>返回配置</button>"
        + "</div>";

  box.innerHTML = html;
  document.getElementById("qProgress").textContent = "本轮已结束";
  document.getElementById("qAgain").onclick = qStart;
  document.getElementById("qBackCfg").onclick = () => { quiz.generation++; box.innerHTML = ""; document.getElementById("qProgress").textContent = ""; };

  const generation = quiz.generation;
  box.querySelectorAll("[data-judgment]").forEach(button => {
    const item = results.find(r => r.out.submission_id === Number(button.dataset.judgment));
    button.onclick = () => refreshJudgment(item.out, button, () => quiz.generation === generation, qShowReport);
  });

  // 复盘 chip 平滑滚动
  box.querySelectorAll(".qnav-chip").forEach(chip => {
    chip.addEventListener("click", (e) => {
      e.preventDefault();
      const href = chip.getAttribute("href") || "";
      const m = href.match(/^#qr-(\d+)$/);
      if (!m) return;
      const target = document.getElementById("qr-" + m[1]);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
}

// ---------------- 面经社区 ----------------
let experienceRequest = 0;
async function loadExperiences() {
  const request = ++experienceRequest;
  const company = document.getElementById("expCompany").value.trim();
  let url = "/api/experiences";
  if (company) url += "?company=" + encodeURIComponent(company);
  const list = document.getElementById("expList");
  if (!list) return;
  let data;
  try {
    data = await requestJson(url);
  } catch (e) {
    if (request !== experienceRequest) return;
    list.innerHTML = "<div class='empty' role='alert'>面经加载失败：" + escapeHtml(e.message) + "。请重新筛选或进入本页重试。</div>";
    return;
  }
  if (request !== experienceRequest) return;
  list.innerHTML = "";
  if (!data.length) {
    list.innerHTML = "<div class='empty'>还没有面经，点击「+ 添加面经」分享一条吧。</div>";
    return;
  }
  data.forEach(e => {
    const el = document.createElement("div");
    el.className = "exp-card";
    let head = "<span class='exp-company'>" + escapeHtml(e.company || "") + "</span>";
    if (e.role) head += "<span class='tag'>" + escapeHtml(e.role) + "</span>";
    if (e.offer_result) head += "<span class='tag company'>" + escapeHtml(e.offer_result) + "</span>";
    head += "<span class='muted'>" + (e.created_at ? e.created_at.slice(0, 10) : "") + "</span>";
    let body = "<div class='exp-head'>" + head + "</div>";
    if (e.position) body += "<div class='muted'>" + escapeHtml(e.position) + "</div>";
    body += "<div class='exp-content'>" + escapeHtml(e.content || "") + "</div>";
    if (e.questions) body += "<div class='exp-q'><b>被问到的题：</b>" + escapeHtml(e.questions).replace(/\n/g, "<br>") + "</div>";
    el.innerHTML = body;
    list.appendChild(el);
  });
}

async function addExperience() {
  const button = document.getElementById("expSave");
  if (button.disabled) return;
  const fields = {
    company: "expCompanyIn", role: "expRoleIn", position: "expPosIn",
    offer_result: "expResultIn", content: "expContentIn", questions: "expQIn",
  };
  const inputs = Object.entries(fields).map(([key, id]) => [key, document.getElementById(id)]);
  const payload = Object.fromEntries(inputs.map(([key, input]) => [key, input.value.trim()]));
  if (!payload.company || !payload.content) { alert("公司和经历描述必填"); return; }
  const source = memSync.sourceVersion;
  button.disabled = true;
  try {
    const r = await fetch("/api/experiences", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
    });
    if (source !== memSync.sourceVersion) return;
    if (!r.ok) throw new Error("HTTP " + r.status);
    if (inputs.every(([key, input]) => input.value.trim() === payload[key])) {
      document.getElementById("expForm").style.display = "none";
      inputs.forEach(([, input]) => { input.value = ""; });
    }
    loadExperiences();
  } catch (e) { if (source === memSync.sourceVersion) alert("提交失败：" + e.message); }
  finally { if (source === memSync.sourceVersion) button.disabled = false; }
}

// 手动添加题目
document.getElementById("addQuestionBtn").onclick = openAddModal;
document.getElementById("addClose").onclick = closeAddModal;
document.getElementById("addCancel").onclick = closeAddModal;
document.getElementById("addMask").onclick = closeAddModal;
document.getElementById("addSave").onclick = addSave;
document.addEventListener("keydown", (e) => {
  const mc = document.getElementById("mobileConnectModal");
  const add = document.getElementById("addModal");
  const drawer = document.getElementById("detailDrawer");
  const modal = (mc && (mc.classList.contains("show") || mc.style.display === "flex"))
    ? mc
    : add.style.display === "flex" ? add : drawer.classList.contains("show") ? drawer : null;
  if (!modal) return;
  if (e.key === "Escape") {
    e.preventDefault();
    if (modal === mc) {
      if (typeof closeMobileConnectModal === "function") closeMobileConnectModal();
    } else {
      modal === add ? closeAddModal() : closeDetail();
    }
  } else if (e.key === "Tab") {
    const controls = [...modal.querySelectorAll("button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), a[href]")]
      .filter(el => el.getClientRects().length);
    const first = controls[0], last = controls[controls.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  }
});

// ---------------- 初始化 ----------------
document.querySelectorAll("button[data-view]").forEach(b => b.onclick = () => switchView(b.dataset.view));
// 刷题模式
document.getElementById("pmModeRandom").onclick = () => setPracticeMode("random");
document.getElementById("pmModeSeq").onclick = () => setPracticeMode("sequential");
document.getElementById("pmScopeSingle").onclick = () => setPracticeScope("single");
document.getElementById("pmScopeMulti").onclick = () => setPracticeScope("multi");
document.getElementById("pmStart").onclick = pmStart;
document.getElementById("pmNext2").onclick = pmNext;
document.getElementById("pmPrev").onclick = pmPrev;
document.getElementById("pmSubmit").onclick = pmSubmit;
document.getElementById("pmExit").onclick = exitPracticeSession;
document.getElementById("saveSettings").onclick = saveSettings;
document.getElementById("wbRefresh").onclick = loadWrongBook;
document.getElementById("wbExport").onclick = exportWrongBookPDF;
document.getElementById("wbExportMd").onclick = exportWrongBookMD;
document.getElementById("wbCategory").addEventListener("input", debounce(loadWrongBook, 300));
document.getElementById("wbOnlyReviewing").addEventListener("change", loadWrongBook);
document.getElementById("wbGroupReason").addEventListener("change", loadWrongBook);
document.getElementById("bankSearch").addEventListener("input", debounce(() => {
  bank.keyword = document.getElementById("bankSearch").value.trim();
  bank.offset = 0;
  bank.inList = true;
  loadCategoryGrid();
  loadBank();
}, 300));
document.getElementById("diffFilter").addEventListener("change", () => {
  bank.level = parseInt(document.getElementById("diffFilter").value, 10) || 0;
  bank.offset = 0;
  bank.inList = true;
  loadCategoryGrid();
  loadBank();
});
// 背题模式
setupMemCategoryPicker();
document.getElementById("memCat").addEventListener("change", memStart);
document.getElementById("memDiff").addEventListener("change", memStart);
const _memSourceBar = document.getElementById("memSourceBar");
if (_memSourceBar && typeof _memSourceBar.querySelectorAll === "function") {
  _memSourceBar.querySelectorAll(".mem-source-pill").forEach(btn => {
    btn.onclick = () => {
      const nextSrc = btn.dataset.source || "unmastered";
      if (nextSrc === mem.source) return;
      recordCurrentTopicCursor();
      mem.source = nextSrc;
      const _panel = document.getElementById("memFilterPanel");
      if (_panel) _panel.classList.toggle("is-expanded", nextSrc === "mastered");
      syncSourceBarUI();
      memStart({ skipSyncSave: nextSrc === "mastered" });
    };
  });
}
const _memFilterToggle = document.getElementById("memFilterToggle");
if (_memFilterToggle) {
  _memFilterToggle.onclick = () => {
    const panel = document.getElementById("memFilterPanel");
    if (!panel) return;
    panel.classList.toggle("is-expanded");
    syncSourceBarUI();
  };
}
const _memRestoreCatBtn = document.getElementById("memRestoreCatBtn");
if (_memRestoreCatBtn) _memRestoreCatBtn.onclick = () => restoreMasteredBatch(mem.category);
document.getElementById("memPrev").onclick = memPrev;
document.getElementById("memNext").onclick = memNext;
document.addEventListener("keydown", (e) => {
  const memView = document.getElementById("memorize");
  if (!memView || !memView.classList.contains("active")) return;
  const t = e.target;
  if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT")) return;
  if (e.key === "ArrowLeft") { e.preventDefault(); memPrev(); }
  else if (e.key === "ArrowRight") { e.preventDefault(); memNext(); }
});
document.getElementById("drawerClose").onclick = closeDetail;
document.getElementById("drawerMask").onclick = closeDetail;
document.getElementById("dqReveal").onclick = revealAnswer;
const _dqCopyAiHandler = () => {
  if (!currentDetail) return;
  const ansEl = document.getElementById("dqAnswer");
  const revealed = Boolean(ansEl && ansEl.style.display !== "none");
  copyQuestionForAi(currentDetail, document.getElementById("dqCopyAi"), { includeAnswer: revealed });
};
if (document.getElementById("dqCopyAi")) document.getElementById("dqCopyAi").onclick = _dqCopyAiHandler;
if (document.getElementById("dqText")) document.getElementById("dqText").onclick = () => { if (!hasTextSelection()) _dqCopyAiHandler(); };
const _dqMasterBtn = document.getElementById("dqMasterBtn");
if (_dqMasterBtn) {
  _dqMasterBtn.onclick = async () => {
    if (!currentDetailId || !currentDetail) return;
    const qid = currentDetailId;
    const wasMastered = Boolean(currentDetail.is_mastered);
    _dqMasterBtn.disabled = true;
    try {
      if (wasMastered) {
        await unmasterQuestion(qid);
        showActionToast("已恢复到练习池");
      } else {
        await masterQuestion(qid);
        showActionToast("已斩题（移出练习池）", "撤销", () => unmasterQuestion(qid), 3500);
      }
      if (typeof loadCategoryGrid === "function") loadCategoryGrid();
    } catch (e) {
      alert("操作失败：" + (e.message || e));
    } finally {
      _dqMasterBtn.disabled = false;
    }
  };
}
document.getElementById("dqPractice").onclick = () => { const id = currentDetailId; closeDetail(); startPractice(id); };
document.getElementById("dqEditBtn").onclick = enterEditMode;
document.getElementById("dqSave").onclick = saveAnswerEdit;
document.getElementById("dqCancel").onclick = exitEditMode;
document.getElementById("dqImgBtn").onclick = () => document.getElementById("dqImgFile").click();
document.getElementById("dqImgFile").onchange = uploadAnswerImage;
document.getElementById("hmRange").addEventListener("change", loadHeatmap);

// 残缺链接兜底：data-q 是链接原文，点击后用百度搜索（URL 源数据丢失，
// 至少保证用户能点开看到原文资料）
document.addEventListener("click", (e) => {
  const link = e.target.closest("a.md-link-broken");
  if (!link) return;
  e.preventDefault();
  const q = link.dataset.q;
  if (!q) return;
  window.open("https://www.baidu.com/s?wd=" + encodeURIComponent(q), "_blank", "noopener");
});

// 智能组卷 / 模拟面试
document.querySelectorAll(".qmode").forEach(b => b.onclick = () => setQuizMode(b.dataset.qmode));
document.getElementById("qStart").onclick = qStart;
// 面经社区
document.getElementById("expAddBtn").onclick = () => {
  const f = document.getElementById("expForm");
  f.style.display = f.style.display === "none" ? "" : "none";
};
document.getElementById("expSave").onclick = addExperience;
document.getElementById("expCancel").onclick = () => { document.getElementById("expForm").style.display = "none"; };
document.getElementById("expCompany").addEventListener("input", debounce(loadExperiences, 300));

function openSharedQuestionFromUrl() {
  const rawId = new URLSearchParams(window.location.search).get("q");
  if (!rawId || !/^\d+$/.test(rawId)) return;
  const id = Number(rawId);
  if (!Number.isSafeInteger(id) || id <= 0) return;
  openDetail(id);
}

switchView("bank");
openSharedQuestionFromUrl();

// ==================== 番茄待办（抽象自番茄Todo：待办清单 + 番茄钟 + 专注统计） ====================
const pom = {
  mode: "focus",                 // focus | short | long（用户选择的模式）
  durations: { focus: 25, short: 5, long: 15 },
  longInterval: 4,               // 每完成 N 个专注后进入长休
  focusDone: 0,                  // 本轮已完成专注数（用于决定长休）
  phase: "focus",                // 当前计时阶段 focus | break
  remaining: 25 * 60,            // 秒
  total: 25 * 60,
  running: false,
  timerId: null,
  deadline: null,
  todoId: null,
  filterCat: "",
  _bound: false,
  initialized: false,
};

function pomClampInt(v, lo, hi, dflt) {
  const n = parseInt(v, 10);
  if (isNaN(n)) return dflt;
  return Math.max(lo, Math.min(hi, n));
}
function pomFormat(s) {
  s = Math.max(0, Math.round(s));
  const m = Math.floor(s / 60), ss = s % 60;
  return String(m).padStart(2, "0") + ":" + String(ss).padStart(2, "0");
}
function pomLevel(m) {
  if (m <= 0) return 0;
  if (m < 25) return 1;
  if (m < 50) return 2;
  if (m < 90) return 3;
  return 4;
}
function pomToast(msg) {
  let t = document.getElementById("pomToast");
  if (!t) {
    t = document.createElement("div");
    t.id = "pomToast";
    t.className = "pom-toast";
    document.body.appendChild(t);
  }
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._tid);
  t._tid = setTimeout(() => t.classList.remove("show"), 2200);
}

async function loadPomodoro() {
  pom.durations.focus = pomClampInt(document.getElementById("cfgFocus").value, 1, 120, 25);
  pom.durations.short = pomClampInt(document.getElementById("cfgShort").value, 1, 60, 5);
  pom.durations.long = pomClampInt(document.getElementById("cfgLong").value, 1, 60, 15);
  pom.longInterval = pomClampInt(document.getElementById("cfgInterval").value, 1, 12, 4);
  pomBindOnce();
  // 仅首次进入初始化。之后切换视图时保留正在运行或已暂停的剩余时间。
  if (!pom.initialized) {
    pom.initialized = true;
    pomSetMode("focus", false);
  } else {
    pomRenderTimer();
  }
  await Promise.all([pomLoadCats(), pomLoadTodos(), pomLoadStats()]);
}

function pomBindOnce() {
  if (pom._bound) return;
  pom._bound = true;
  document.getElementById("pomAddForm").addEventListener("submit", (e) => {
    e.preventDefault();
    pomAdd();
  });
  document.getElementById("pomStart").onclick = pomToggle;   // 开始 / 暂停 合一
  document.getElementById("pomReset").onclick = () => pomReset(true);
  document.getElementById("pomTodoSel").onchange = (e) => { pom.todoId = e.target.value ? parseInt(e.target.value, 10) : null; };
  // 模式切换 tab
  document.querySelectorAll("#pomModes .pomo-mode").forEach(b => {
    b.onclick = () => pomSetMode(b.dataset.mode, true);
  });
  // 时长设置
  const onCfg = () => {
    pom.durations.focus = pomClampInt(document.getElementById("cfgFocus").value, 1, 120, 25);
    pom.durations.short = pomClampInt(document.getElementById("cfgShort").value, 1, 60, 5);
    pom.durations.long = pomClampInt(document.getElementById("cfgLong").value, 1, 60, 15);
    pom.longInterval = pomClampInt(document.getElementById("cfgInterval").value, 1, 12, 4);
    if (!pom.running) pomSetMode(pom.mode, false);
  };
  ["cfgFocus", "cfgShort", "cfgLong", "cfgInterval"].forEach(id => {
    document.getElementById(id).onchange = onCfg;
  });
}

let todoCategoriesRequest = 0;
async function pomLoadCats() {
  const request = ++todoCategoriesRequest;
  let cats = [];
  try { cats = await requestJson("/api/todo/categories"); } catch (_) { return; }
  if (request !== todoCategoriesRequest) return;
  const wrap = document.getElementById("pomCats");
  const sel = document.getElementById("pomCat");
  const chips = [{ name: "", count: 0 }].concat(cats);
  wrap.innerHTML = chips.map(c => {
    const active = (c.name === pom.filterCat) ? " active" : "";
    const label = c.name === "" ? "全部" : c.name;
    const cnt = c.name === "" ? "" : ` <i>${c.count}</i>`;
    return `<button class="pom-chip${active}" data-cat="${escapeHtml(c.name)}">${escapeHtml(label)}${cnt}</button>`;
  }).join("");
  wrap.querySelectorAll(".pom-chip").forEach(b => b.onclick = () => {
    pom.filterCat = b.dataset.cat;
    wrap.querySelectorAll(".pom-chip").forEach(chip => chip.classList.toggle("active", chip === b));
    pomLoadTodos();
  });
  const cur = sel.value;
  sel.innerHTML = ['<option>默认</option>'].concat(
    cats.map(c => `<option>${escapeHtml(c.name)}</option>`)
  ).join("");
  if ([...sel.options].some(o => o.value === cur)) sel.value = cur;
}

let todoListRequest = 0;
async function pomLoadTodos() {
  const request = ++todoListRequest;
  let list = [];
  try {
    const q = pom.filterCat ? `?category=${encodeURIComponent(pom.filterCat)}` : "";
    list = await requestJson("/api/todos" + q);
  } catch (e) {
    if (request !== todoListRequest) return;
    document.getElementById("pomList").innerHTML = "<li class='pomo-empty' role='alert'>待办加载失败：" + escapeHtml(e.message) + "。请重新进入本页重试。</li>";
    return;
  }
  if (request !== todoListRequest) return;
  const ul = document.getElementById("pomList");
  if (!list.length) {
    ul.innerHTML = `<li class="pomo-empty">还没有待办，添加第一个吧 🍅</li>`;
  } else {
    ul.innerHTML = list.map(t => {
      const pri = t.priority;
      const due = t.due_date ? new Date(t.due_date + "T00:00:00") : null;
      let dueHtml = "";
      if (due) {
        const today = new Date(); today.setHours(0, 0, 0, 0);
        const overdue = !t.done && due < today;
        dueHtml = `<span class="pomo-due${overdue ? " overdue" : ""}">📅 ${t.due_date.slice(5)}</span>`;
      }
      const noteHtml = t.note ? `<div class="pomo-note">${escapeHtml(t.note)}</div>` : "";
      return `<li class="pomo-item${t.done ? " done" : ""}" data-id="${t.id}">
        <input type="checkbox" class="pomo-check" aria-label="${escapeHtml('完成待办：' + t.title)}" ${t.done ? "checked" : ""}>
        <div class="pomo-main">
          <div class="pomo-title">${escapeHtml(t.title)}</div>
          ${noteHtml}
          <div class="pomo-meta">
            <span class="p-pri p-pri-${pri}">P${pri}</span>
            <span class="pomo-cat">${escapeHtml(t.category)}</span>
            ${dueHtml}
          </div>
        </div>
        <button class="pomo-del" title="删除">🗑</button>
      </li>`;
    }).join("");
    ul.querySelectorAll(".pomo-item").forEach(li => {
      const id = parseInt(li.dataset.id, 10);
      li.querySelector(".pomo-check").onchange = (e) => pomToggleTodo(id, e.target.checked, e.target);
      li.querySelector(".pomo-del").onclick = () => pomDelete(id);
    });
  }
  // 关联待办下拉：仅未完成的
  const sel = document.getElementById("pomTodoSel");
  const curTodo = sel.value;
  const open = list.filter(t => !t.done);
  sel.innerHTML = '<option value="">自由专注（不关联待办）</option>' +
    open.map(t => `<option value="${t.id}">${escapeHtml(t.title.slice(0, 24))}</option>`).join("");
  if ([...sel.options].some(o => o.value === curTodo)) sel.value = curTodo;
  else pom.todoId = null;
}

async function pomAdd() {
  const button = document.getElementById("pomAddBtn");
  if (button.disabled) return;
  const titleInput = document.getElementById("pomTitle");
  const dueInput = document.getElementById("pomDue");
  const title = titleInput.value.trim();
  if (!title) return;
  const body = {
    title,
    category: document.getElementById("pomCat").value || "默认",
    priority: parseInt(document.getElementById("pomPri").value, 10) || 2,
    due_date: dueInput.value || "",
  };
  const source = memSync.sourceVersion;
  button.disabled = true;
  try {
    await requestJson("/api/todos", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (source !== memSync.sourceVersion) return;
    if (titleInput.value.trim() === title && dueInput.value === body.due_date) {
      titleInput.value = "";
      dueInput.value = "";
    }
  } catch (e) {
    if (source === memSync.sourceVersion) pomToast("添加失败：" + e.message);
    return;
  } finally { if (source === memSync.sourceVersion) button.disabled = false; }
  await Promise.all([pomLoadCats(), pomLoadTodos()]);
}

async function pomToggleTodo(id, done, checkbox) {
  if (checkbox) checkbox.disabled = true;
  try {
    await requestJson(`/api/todos/${id}`, {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ done }),
    });
    await pomLoadTodos();
  } catch (e) {
    if (checkbox) checkbox.checked = !done;
    pomToast("更新失败：" + e.message);
  } finally { if (checkbox) checkbox.disabled = false; }
}

async function pomDelete(id) {
  try {
    await requestJson(`/api/todos/${id}`, { method: "DELETE" });
    await Promise.all([pomLoadCats(), pomLoadTodos()]);
  } catch (e) { pomToast("删除失败"); }
}

// ----------------- 番茄钟计时（Pomotroid 风格：模式 tab + 开始/暂停合一） -----------------
function pomModeMinutes(mode) {
  if (mode === "short") return pom.durations.short;
  if (mode === "long") return pom.durations.long;
  return pom.durations.focus;
}
function pomApplyModeTheme() {
  const card = document.querySelector(".pomo-timer");
  if (!card) return;
  card.classList.remove("mode-focus", "mode-short", "mode-long");
  card.classList.add("mode-" + pom.mode);
}
function pomSetMode(mode, notify) {
  pom.mode = mode;
  pom.phase = mode === "focus" ? "focus" : "break";
  const mins = pomModeMinutes(mode);
  pom.total = mins * 60;
  pom.remaining = pom.total;
  pom.running = false;
  clearInterval(pom.timerId);
  pom.timerId = null;
  pom.deadline = null;
  pomApplyModeTheme();
  document.querySelectorAll("#pomModes .pomo-mode").forEach(b => {
    b.classList.toggle("active", b.dataset.mode === mode);
  });
  pomRenderTimer();
  if (notify) pomToast(mode === "focus" ? "专注模式 🍅" : (mode === "short" ? "短休模式 ☕" : "长休模式 💤"));
}
function pomRenderTimer() {
  document.getElementById("pomTime").textContent = pomFormat(pom.remaining);
  const phaseLabel = pom.phase === "focus"
    ? (pom.mode === "focus" ? "专注" : (pom.mode === "short" ? "短休" : "长休"))
    : "休息中";
  document.getElementById("pomPhase").textContent = phaseLabel;
  document.getElementById("pomRound").textContent =
    pom.phase === "focus" ? `已完成 ${pom.focusDone} / ${pom.longInterval} 个后长休` : "休息一下 ☕";
  const arc = document.getElementById("pomArc");
  const r = 52, C = 2 * Math.PI * r;
  const elapsed = pom.total - pom.remaining;
  const frac = pom.total > 0 ? Math.max(0, Math.min(1, elapsed / pom.total)) : 0;
  arc.style.strokeDasharray = C;
  arc.style.strokeDashoffset = C * (1 - frac);
  arc.classList.toggle("break", pom.phase !== "focus");
  const btn = document.getElementById("pomStart");
  if (btn) btn.textContent = pom.running ? "暂停" : (pom.remaining < pom.total ? "继续" : "开始");
}
function pomToggle() {
  if (pom.running) pomPause(); else pomStart();
}
function pomStart() {
  if (pom.running) return;
  pom.running = true;
  pom.deadline = Date.now() + pom.remaining * 1000;
  pom.timerId = setInterval(pomTick, 1000);
  pomRenderTimer();
  pomToast(pom.phase === "focus"
    ? (pom.mode === "focus" ? "开始专注 🍅" : "开始休息 ☕") : "继续 ⏱");
}
function pomPause() {
  if (pom.running && pom.deadline != null) {
    pom.remaining = Math.max(0, Math.ceil((pom.deadline - Date.now()) / 1000));
  }
  pom.running = false;
  clearInterval(pom.timerId);
  pom.timerId = null;
  pom.deadline = null;
  pomRenderTimer();
}
function pomReset(notify) {
  pomSetMode(pom.mode, false);
  if (notify) pomToast("已重置");
}
function pomTick() {
  if (!pom.running || pom.deadline == null) return;
  pom.remaining = Math.max(0, Math.ceil((pom.deadline - Date.now()) / 1000));
  if (pom.remaining <= 0) {
    pom.remaining = 0;
    pomRenderTimer();
    pomPhaseDone();
    return;
  }
  pomRenderTimer();
}
async function pomPhaseDone() {
  pomPause();
  const kind = pom.phase;
  const minutes = pom.total / 60;
  const todoId = pom.todoId;
  if (pom.phase === "focus") {
    pom.focusDone++;
    // 达到长休间隔 → 长休，否则短休
    const nextMode = (pom.focusDone % pom.longInterval === 0) ? "long" : "short";
    pom.phase = "break";
    pom.mode = nextMode;
    pom.total = pomModeMinutes(nextMode) * 60;
    pom.remaining = pom.total;
    pomApplyModeTheme();
    document.querySelectorAll("#pomModes .pomo-mode").forEach(b => b.classList.toggle("active", b.dataset.mode === nextMode));
    pomRenderTimer();
    pomBeep();
    pomToast(nextMode === "long" ? "🍅 专注达成，来个长休 💤" : "🍅 专注完成，短休一下 ☕");
  } else {
    pomSetMode("focus", false);
    pomToast("休息结束，继续加油 💪");
  }
  try { globalThis.InterviewMobile?.notifyPomodoroDone?.(kind, minutes); } catch (_) {}
  // Advance the clock immediately; a slow save must not overwrite a newer user action.
  await pomRecord(kind, minutes, true, todoId);
  await pomLoadStats();
}
async function pomRecord(kind, minutes, completed, todoId = pom.todoId) {
  try {
    await requestJson("/api/pomodoro/complete", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ todo_id: todoId || null, kind, minutes, completed }),
    });
  } catch (e) { pomToast("计时已完成，但记录保存失败：" + e.message); }
}
function pomBeep() {
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    const ctx = new Ctx();
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.connect(g); g.connect(ctx.destination);
    o.type = "sine"; o.frequency.value = 880;
    g.gain.setValueAtTime(0.001, ctx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.25, ctx.currentTime + 0.02);
    g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.5);
    o.start(); o.stop(ctx.currentTime + 0.5);
    setTimeout(() => ctx.close(), 600);
  } catch (e) {}
}

// ----------------- 专注统计 -----------------
async function pomLoadStats() {
  let s = null;
  try { s = await requestJson("/api/pomodoro/stats"); } catch (e) { s = null; }
  if (!s) return;
  document.getElementById("stTodayMin").textContent = s.today.minutes;
  document.getElementById("stWeekMin").textContent = s.week.minutes;
  document.getElementById("stMonthMin").textContent = s.month.minutes;
  document.getElementById("pomTodayCount").textContent = s.today.count;
  // 热力图（17 周 × 7 天，列优先）
  const heat = document.getElementById("pomHeat");
  heat.innerHTML = (s.heatmap || []).map(d => {
    const lv = pomLevel(d.minutes);
    const tip = `${d.day} · ${d.minutes} 分钟`;
    return `<span class="h l${lv}" title="${tip}"></span>`;
  }).join("");
  // 本周纵览（周一~周日）
  const wk = document.getElementById("pomWeek");
  const maxMin = Math.max(1, ...(s.week_overview || []).map(d => d.minutes));
  const wd = ["一", "二", "三", "四", "五", "六", "日"];
  wk.innerHTML = (s.week_overview || []).map((d, i) => {
    const h = d.minutes > 0 ? Math.max(6, Math.round(d.minutes / maxMin * 64)) : 2;
    return `<div class="wbar">
      <div class="wbar-fill" style="height:${h}px" title="${d.minutes} 分钟"></div>
      <div class="wbar-lab">${wd[i] || ""}</div>
      <div class="wbar-num">${d.minutes || ""}</div>
    </div>`;
  }).join("");
}

// ----------------- 成长中心 -----------------
const gr = { _bound: false };
async function loadGrowth() {
  grBindOnce();
  let data = null;
  try { data = await requestJson("/api/growth/summary"); } catch (e) { data = null; }
  if (!data) { document.getElementById("grBadgeGrid").innerHTML = `<div class="muted">加载失败</div>`; return; }

  // Hero：连胜
  document.getElementById("grStreak").textContent = data.streak;
  document.getElementById("grLongest").textContent = data.longest_streak;
  document.getElementById("grTotal").textContent = data.total_submissions;
  document.getElementById("grFocus").textContent = data.focus_minutes_total;
  document.getElementById("grBadges").textContent = data.badges_unlocked + "/" + data.badges_total;
  const flame = document.getElementById("grFlame");
  flame.classList.toggle("off", data.streak === 0);
  flame.textContent = data.streak === 0 ? "💤" : "🔥";

  // 本月目标
  const g = data.goal;
  document.getElementById("grGoalText").textContent = `${g.current} / ${g.target} 题`;
  document.getElementById("grGoalPct").textContent = g.percent + "%";
  const fill = document.getElementById("grGoalFill");
  fill.style.width = Math.min(100, g.percent) + "%";
  fill.classList.toggle("done", g.percent >= 100);

  // 学习报告
  const w = data.report.week, m = data.report.month;
  document.getElementById("grWeekAns").textContent = w.answered;
  document.getElementById("grWeekAcc").textContent = w.correct + w.wrong ? w.accuracy + "%" : "—";
  document.getElementById("grWeekFocus").textContent = w.focus_minutes;
  document.getElementById("grMonthAns").textContent = m.answered;
  document.getElementById("grMonthAcc").textContent = m.correct + m.wrong ? m.accuracy + "%" : "—";
  document.getElementById("grMonthFocus").textContent = m.focus_minutes;

  // 成就徽章
  document.getElementById("grBadgeCount").textContent = data.badges_unlocked + "/" + data.badges_total;
  document.getElementById("grBadgeGrid").innerHTML = data.badges.map(b => {
    const pct = b.target > 0 ? Math.round(b.progress / b.target * 100) : (b.unlocked ? 100 : 0);
    return `<div class="badge-card${b.unlocked ? " unlocked" : ""}" title="${escapeHtml(b.desc)}">
      <div class="badge-ic">${b.icon}</div>
      <div class="badge-name">${escapeHtml(b.name)}</div>
      <div class="badge-desc">${escapeHtml(b.desc)}</div>
      <div class="badge-bar"><div class="badge-fill" style="width:${pct}%"></div></div>
      <div class="badge-pct">${b.unlocked ? "已解锁 ✔" : b.progress + "/" + b.target}</div>
    </div>`;
  }).join("");
}

function grBindOnce() {
  if (gr._bound) return;
  gr._bound = true;
  document.getElementById("grGoalEdit").onclick = () => {
    const box = document.getElementById("grGoalEditBox");
    box.style.display = box.style.display === "none" ? "block" : "none";
    if (box.style.display === "block") document.getElementById("grGoalInput").focus();
  };
  document.getElementById("grGoalSave").onclick = async () => {
    const button = document.getElementById("grGoalSave");
    if (button.disabled) return;
    const target = Number(document.getElementById("grGoalInput").value);
    if (!Number.isInteger(target) || target < 1) { alert("请输入大于 0 的整数目标"); return; }
    button.disabled = true;
    try {
      await requestJson("/api/growth/goal", {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target }),
      });
      document.getElementById("grGoalEditBox").style.display = "none";
      await loadGrowth();
    } catch (e) { alert("保存失败：" + e.message); }
    finally { button.disabled = false; }
  };
}

// ================ 技术文章 iframe 宽度 override ================
// lianglianglee 模板的 .book-content 在 HTML 里写了 inline style="max-width:960px"，
// 而 .off-canvas-content 的 margin-left:12rem + padding:2.2rem + .book-content
// padding:0 4rem 三层一起把正文挤到 ~360px。后端 ArticleRewriteMiddleware 已注入
// CSS !important，但部分浏览器对 inline style + !important 的优先级处理不一致，
// 这里走 DOM API 直接改写 .book-content 的 style 属性（最高优先级），并把侧栏
// 压窄一截以换取正文宽度。
const _ART_OVERRIDE_CSS = `
  html, body { overflow-x: auto !important; }
  .book-sidebar { width: 12rem !important; }
  .off-canvas-content { margin-left: 12rem !important; padding: 1rem 1rem !important; overflow-y: auto !important; overflow-x: hidden !important; }
  .off-canvas-content .book-content { margin-left: 0 !important; padding: 0 0.75rem !important; max-width: none !important; width: 100% !important; box-sizing: border-box !important; overflow-x: hidden !important; overflow-y: auto !important; }
  .off-canvas-content .book-content .book-post { max-width: none !important; width: 100% !important; }
  .off-canvas-content .book-content .book-post pre { max-width: 100% !important; overflow-x: auto !important; }
  .book-content img, .book-content video, .book-content canvas, .book-content svg, .book-content table { max-width: 100% !important; height: auto !important; box-sizing: border-box !important; display: block !important; }
  .book-content-inner, .book-content > * { max-width: none !important; width: 100% !important; }
  @media (max-width: 820px) {
    .book-sidebar { display: none !important; }
    .off-canvas-content { margin-left: 0 !important; padding-left: 0.5rem !important; padding-right: 0.5rem !important; }
    .off-canvas-content .book-content { padding-left: 0 !important; padding-right: 0 !important; }
  }
`;
function _applyArticleOverride() {
  const f = document.querySelector(".art-frame");
  if (!f) return false;
  let doc;
  try { doc = f.contentDocument; } catch (_) { return false; }
  if (!doc || !doc.head || !doc.body) return false;
  // 1) 注入 <style>（双保险，覆盖非 inline CSS）
  if (!doc.getElementById("im-art-override")) {
    const s = doc.createElement("style");
    s.id = "im-art-override";
    s.textContent = _ART_OVERRIDE_CSS;
    doc.head.appendChild(s);
  }
  // 2) DOM API 直接改写 .book-content inline style —— 比 CSS !important 优先级更高
  //    注意：lianglianglee 文章页在 .book-content 上有 inline style="overflow-y:hidden"，
  //    不覆盖这一项会导致正文超长时直接被切、不出滚动条（用户报"底部没滑动条"）
  const contents = doc.querySelectorAll(".book-content");
  contents.forEach(c => {
    c.style.maxWidth = "none";
    c.style.width = "100%";
    c.style.marginLeft = "0";
    c.style.marginRight = "0";
    c.style.paddingLeft = "0.5rem";
    c.style.paddingRight = "0.5rem";
    c.style.boxSizing = "border-box";
    c.style.overflowX = "hidden";
    c.style.overflowY = "auto";
  });
  // 3) 兜底改父级 off-canvas-content —— 万一某篇文档 .book-content 找不到，父级至少能滚
  const off = doc.querySelectorAll(".off-canvas-content");
  off.forEach(o => {
    o.style.overflowY = "auto";
    o.style.overflowX = "hidden";
  });
  // 4) 兜底改所有正文容器：book-content-inner / book-post，确保渲染层不限宽
  doc.querySelectorAll(".book-content-inner, .book-post, .book-content > *").forEach(el => {
    el.style.maxWidth = "none";
    el.style.width = "100%";
  });
  // 5) 兜底：所有正文内可能过宽的元素（流程图/表格/代码块/图片/视频）强制自适应
  //    不让它撑爆 iframe 视口产生横滚
  doc.querySelectorAll(".book-content img, .book-content video, .book-content canvas, .book-content svg, .book-content table, .book-content pre").forEach(el => {
    el.style.maxWidth = "100%";
    el.style.height = "auto";
    el.style.boxSizing = "border-box";
  });
  return true;
}

async function loadArticles() {
  const frame = document.querySelector(".art-frame");
  const unavailable = document.getElementById("articlesUnavailable");
  if (!frame || !unavailable) return;
  const articleUrl = _resolveAssetUrl("/articles/");
  if (frame.getAttribute("src") !== articleUrl && frame.src !== articleUrl) {
    frame.src = articleUrl;
  }
  const openLink = document.querySelector("#articles .art-open");
  if (openLink) openLink.setAttribute("href", articleUrl);
  // 新版后端会显式说明文章资源是否已配置；旧版/网络失败时保留原 iframe，保证兼容。
  try {
    const response = await fetch("/api/articles/status");
    if (!response.ok) return;
    const status = await response.json();
    if (status && status.available === false) {
      unavailable.textContent = status.message || "技术文章资源尚未配置，暂时无法打开。";
      unavailable.hidden = false;
      frame.hidden = true;
      if (openLink) openLink.hidden = true;
      return;
    }
    unavailable.hidden = true;
    frame.hidden = false;
    if (openLink) openLink.hidden = false;
  } catch (e) {}
}
function installArticleFrameHooks() {
  const f = document.querySelector(".art-frame");
  if (!f || f.__imHooked) return;
  f.__imHooked = true;
  // iframe 内每次跳转文档（点目录切换文章）都会触发 load
  f.addEventListener("load", () => {
    // 偶尔 contentDocument 还没就绪，重试 3 次
    let tries = 0;
    const tick = () => {
      if (_applyArticleOverride() || ++tries >= 3) return;
      setTimeout(tick, 60);
    };
    tick();
  });
  // 首次如果已加载，立即补一次
  if (f.contentDocument && f.contentDocument.readyState === "complete") {
    setTimeout(_applyArticleOverride, 0);
  }
}
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", installArticleFrameHooks);
} else {
  installArticleFrameHooks();
}
// 也兜底切到 articles 视图时跑一次（switchView 调用前 iframe 可能未加载）
(function () {
  const orig = window.switchView;
  if (typeof orig === "function") {
    window.switchView = function (name) {
      const r = orig.apply(this, arguments);
      if (name === "articles") setTimeout(_applyArticleOverride, 30);
      return r;
    };
  }
})();

// ==================== 多端同步、连接管理与移动端手势 ====================
const syncUiState = {
  status: "idle",
  lastSyncAt: "",
  lastHealth: null,
  syncingVersion: null,
  connecting: false,
  connectionVersion: 0,
};

function formatSyncTime(value) {
  if (!value) return "尚未同步";
  const d = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(d.getTime())) return String(value);
  return d.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function setSyncStatusUI(status, customLabel, ts) {
  if (usingOfflineBank() && (status === "synced" || status === "offline")) {
    status = "offline";
    customLabel = "离线题库";
    ts = null;
  }
  syncUiState.status = status || "idle";
  if (ts) syncUiState.lastSyncAt = ts;
  const btn = document.getElementById("syncStatusBtn");
  const txt = document.getElementById("syncStatusText");
  const badge = document.getElementById("syncCardBadge");
  const labels = {
    synced: "已同步",
    syncing: "同步中…",
    offline: "离线",
    auth: "需登录",
    idle: "同源就绪",
  };
  const label = customLabel || labels[syncUiState.status] || "同步";
  if (btn) {
    btn.classList.remove("is-synced", "is-syncing", "is-offline", "is-auth");
    if (syncUiState.status !== "idle") btn.classList.add("is-" + syncUiState.status);
  }
  if (txt) txt.textContent = label;
  if (badge) {
    badge.className = "sync-badge" + (syncUiState.status !== "idle" ? " is-" + syncUiState.status : "");
    badge.textContent = label;
  }
}

function renderSyncHealthInfo(health, errorMsg) {
  const box = document.getElementById("syncHealthInfo");
  if (!box) return;
  if (errorMsg) {
    box.innerHTML = "<div class='sync-health-err'>" + escapeHtml(errorMsg) + "</div>";
    return;
  }
  if (!health) {
    box.innerHTML = "<div class='muted'>尚未获取服务器状态，点击「测试连接并保存」检测连接。</div>";
    return;
  }
  const c = health.counts || {};
  const bridge = globalThis.InterviewMobile;
  const serverLabel = (bridge && bridge.getServerUrl()) || "当前同源 (" + window.location.origin + ")";
  const syncTime = formatSyncTime(syncUiState.lastSyncAt || health.server_time);
  const items = [
    ["题库总数", c.questions ?? "—"],
    ["错题本", c.wrong_book ?? "—"],
    ["待复习", c.review_due ?? "—"],
    ["累计作答", c.submissions ?? "—"],
    ["我的笔记", c.notes ?? "—"],
    ["待办事项", c.todos_open ?? "—"],
  ];
  box.innerHTML =
    "<div class='sync-health-meta'>" +
      "<span><strong>服务地址：</strong>" + escapeHtml(serverLabel) + "</span>" +
      "<span><strong>后端：</strong>" + escapeHtml((health.db_backend || "unknown") + (health.version ? " · v" + health.version : "")) + "</span>" +
      "<span><strong>文章站：</strong>" + (health.articles_available ? "可用" : "未配置") + "</span>" +
      "<span><strong>最近同步：</strong>" + escapeHtml(syncTime) + "</span>" +
    "</div>" +
    "<div class='sync-health-grid'>" +
      items.map(([k, v]) =>
        "<div class='sync-stat'><b>" + escapeHtml(String(v)) + "</b><span>" + escapeHtml(k) + "</span></div>"
      ).join("") +
    "</div>";
}

async function refreshSyncSettingsUI() {
  const bridge = globalThis.InterviewMobile;
  if (!bridge || syncUiState.connecting) return;
  const version = syncUiState.connectionVersion;
  const urlIn = document.getElementById("syncServerUrl");
  const devIn = document.getElementById("syncDeviceName");
  if (urlIn && document.activeElement !== urlIn) {
    urlIn.value = bridge.isNative() ? bridge.getServerUrl() : bridge.getStoredServerUrl();
  }
  if (devIn && document.activeElement !== devIn) {
    devIn.value = bridge.getDeviceName();
  }
  const notifySec = document.getElementById("mobileNotifySection");
  if (notifySec) {
    const showNotify = bridge.isNative();
    notifySec.hidden = !showNotify;
    if (showNotify) {
      const cfg = bridge.getReminderConfig();
      const toggle = document.getElementById("mobileNotifyToggle");
      const timeEl = document.getElementById("mobileNotifyTime");
      if (toggle) toggle.checked = cfg.enabled;
      if (timeEl) timeEl.value = cfg.time;
    }
  }
  if (syncUiState.lastHealth) {
    renderSyncHealthInfo(syncUiState.lastHealth);
  } else {
    try {
      const health = await bridge.checkHealth();
      if (version !== syncUiState.connectionVersion) return;
      syncUiState.lastHealth = health;
      setSyncStatusUI("synced", "已同步", health && health.server_time);
      renderSyncHealthInfo(health);
    } catch (e) {
      if (version !== syncUiState.connectionVersion) return;
      if (e && e.status === 401) {
        setSyncStatusUI("auth", "需登录");
        renderSyncHealthInfo(null, "当前服务需要登录鉴权，请输入账号密码后点击「测试连接并保存」。");
      } else if (e && e.status === 404) {
        renderSyncHealthInfo(null, "当前后端尚未开启移动端同步健康接口，基础题库功能仍可正常使用。");
      }
    }
  }
}

async function performServerConnectAndSave({ url, deviceName, username, password, msgEl, errEl, btnEl }) {
  const bridge = globalThis.InterviewMobile;
  if (!bridge || syncUiState.connecting) return { ok: false };
  const rawUrl = String(url || "").trim();
  const normalized = rawUrl ? bridge.normalizeServerUrl(rawUrl) : "";
  if (rawUrl && !normalized) {
    const msg = "服务地址格式不正确，请输入 http:// 或 https:// 开头的地址";
    if (errEl) errEl.textContent = msg;
    if (msgEl) msgEl.textContent = msg;
    return { ok: false };
  }
  if (bridge.isNative() && !normalized) {
    const msg = "手机 App 必须填写后端服务地址，例如 http://127.0.0.1:8000";
    if (errEl) errEl.textContent = msg;
    if (msgEl) msgEl.textContent = msg;
    return { ok: false };
  }

  syncUiState.connecting = true;
  syncUiState.connectionVersion++;
  const previousStatus = syncUiState.status;
  if (errEl) errEl.textContent = "";
  if (msgEl) msgEl.textContent = "正在测试连接…";
  if (btnEl) btnEl.disabled = true;
  setSyncStatusUI("syncing", "连接中…");

  try {
    await bridge.ready;
    // Test the candidate with its own credentials. Keep all other requests on
    // the current server until the authenticated health check succeeds.
    const previousUrl = bridge.getServerUrl();
    let token = normalized === previousUrl ? bridge.getAuthToken() : "";
    const ping = await bridge.pingServer(normalized);
    if (username || password) {
      const login = await bridge.login(normalized, username, password, { persist: false, deviceName });
      token = login.token || "";
    } else if (ping.auth_required && !token) {
      throw new Error("该后端开启了鉴权，请填写账号和密码后重试");
    }

    const health = await bridge.checkHealth(normalized, token);
    if ((previousUrl !== normalized || usingOfflineBank()) && !allowSourceChange(true)) {
      setSyncStatusUI(previousStatus);
      if (msgEl) msgEl.textContent = "已取消切换，原连接和草稿已保留。";
      if (errEl) errEl.textContent = "已取消切换，原连接和草稿已保留。";
      return { ok: false, cancelled: true };
    }
    bridge.saveConnection(normalized, token);
    if (deviceName) bridge.setDeviceName(deviceName);
    resumeServerBank(previousUrl);
    bridge._connected = true;
    syncUiState.lastHealth = health;
    syncUiState.lastSyncAt = (health && health.server_time) || new Date().toISOString();
    setSyncStatusUI("synced", "已同步", syncUiState.lastSyncAt);
    renderSyncHealthInfo(health);
    if (msgEl) msgEl.textContent = "连接成功，配置已保存";
    bridge.showToast("已连接服务器并保存配置");
    return { ok: true, ping, health };
  } catch (e) {
    const detail = (e && e.message) || "无法连接到后端服务";
    if (bridge._connected && bridge.getServerUrl() !== normalized) {
      setSyncStatusUI("synced", "已同步");
    } else if (e && e.status === 401) {
      setSyncStatusUI("auth", "需登录");
    } else {
      setSyncStatusUI("offline", "离线");
    }
    const hint = detail.includes("Failed to fetch") || detail.includes("NetworkError")
      ? "无法连接服务器，请检查后端是否已启动、地址/端口是否正确或 USB 端口转发是否生效"
      : detail;
    if (errEl) errEl.textContent = hint;
    if (msgEl) msgEl.textContent = "连接失败：" + hint;
    renderSyncHealthInfo(null, "连接失败：" + hint);
    return { ok: false, error: e };
  } finally {
    syncUiState.connecting = false;
    if (btnEl) btnEl.disabled = false;
  }
}

function openMobileConnectModal(options = {}) {
  const modal = document.getElementById("mobileConnectModal");
  const mask = document.getElementById("mcMask");
  if (!modal || !mask) return;
  const bridge = globalThis.InterviewMobile;
  const { reason = "", dismissible = true } = options;
  modal.dataset.dismissible = dismissible ? "true" : "false";

  const intro = document.getElementById("mcIntro");
  if (intro) {
    if (reason === "auth") {
      intro.textContent = "当前后端服务需要登录鉴权（401），请输入账号和密码完成认证。";
    } else if (reason === "offline") {
      intro.textContent = "暂未连接到后端服务，请确认电脑端或云端服务已启动，并核对下方连接地址。";
    } else {
      intro.textContent = "连接到你的面试八股文后端服务，手机与电脑将实时共享题库、背题进度、错题与复习记录。";
    }
  }
  const urlIn = document.getElementById("mcServerUrl");
  const devIn = document.getElementById("mcDeviceName");
  const errEl = document.getElementById("mcErr");
  if (urlIn && bridge) urlIn.value = bridge.getServerUrl() || bridge.DEFAULT_NATIVE_SERVER_URL;
  if (devIn && bridge) devIn.value = bridge.getDeviceName();
  if (errEl) errEl.textContent = "";

  mask.classList.add("show");
  modal.classList.add("show");
  modal.style.display = "flex";
  if (typeof focusOverlay === "function") {
    focusOverlay(reason === "auth" ? (document.getElementById("mcUser") || urlIn || modal) : (urlIn || modal));
  }
}

function closeMobileConnectModal() {
  const modal = document.getElementById("mobileConnectModal");
  const mask = document.getElementById("mcMask");
  if (!modal || !mask) return;
  mask.classList.remove("show");
  modal.classList.remove("show");
  modal.style.display = "none";
  if (typeof releaseOverlay === "function") releaseOverlay();
}

async function refreshActiveViewData(options = {}) {
  const active = document.querySelector(".view.active");
  const id = active ? active.id : "bank";
  if (id === "bank") {
    loadCategoryGrid();
    if (bank.inList) loadBank();
  } else if (id === "memorize") {
    if (mem.items.length) await syncPullMemorizeProgress({ force: Boolean(options.forceMemorize), silent: true });
    else await loadMemorize();
  } else if (id === "wrong") {
    loadWrongBook();
  } else if (id === "quiz") {
    loadQuizCats();
  } else if (id === "exp") {
    loadExperiences();
  } else if (id === "review") {
    loadReview();
  } else if (id === "heatmap") {
    loadHeatmap();
  } else if (id === "pomodoro") {
    pomLoadCats();
    pomLoadTodos();
    pomLoadStats();
  } else if (id === "growth") {
    loadGrowth();
  } else if (id === "settings") {
    refreshSyncSettingsUI();
  }
}

async function syncNow(options = {}) {
  const bridge = globalThis.InterviewMobile;
  const version = syncUiState.connectionVersion;
  if (!bridge || syncUiState.syncingVersion === version || syncUiState.connecting) return;
  const { notify = false, forceMemorize = false } = options;
  syncUiState.syncingVersion = version;
  setSyncStatusUI("syncing", "同步中…");
  try {
    let health = null;
    try {
      health = await bridge.checkHealth();
    } catch (he) {
      if (he && he.status === 401) throw he;
      if (!he || he.status !== 404) throw he;
    }
    if (version !== syncUiState.connectionVersion) return;
    const progress = await bridge.fetchSyncProgress();
    if (version !== syncUiState.connectionVersion) return;
    if (!progress || !progress.scopes) throw new Error("未收到服务器学习进度");
    if (usingOfflineBank() && !allowSourceChange(notify)) {
      setSyncStatusUI("offline");
      return;
    }
    resumeServerBank();
    bridge._connected = true;
    syncUiState.lastHealth = health;
    const ts = (progress && progress.server_time) || (health && health.server_time) || new Date().toISOString();
    syncUiState.lastSyncAt = ts;
    setSyncStatusUI("synced", "已同步", ts);
    if (health) renderSyncHealthInfo(health);
    await refreshActiveViewData({ forceMemorize });
    if (notify && version === syncUiState.connectionVersion) bridge.showToast("已完成多端进度同步");
  } catch (e) {
    if (version !== syncUiState.connectionVersion) return;
    if (e && e.status === 401) {
      setSyncStatusUI("auth", "需登录");
      if (bridge.isNative()) {
        openMobileConnectModal({ reason: "auth", dismissible: false });
      } else if (notify) {
        bridge.showToast("服务需要登录，请在「设置」中输入账号密码");
      }
    } else {
      setSyncStatusUI("offline", "离线");
      if (notify) bridge.showToast("同步失败，请检查网络连接");
    }
  } finally {
    if (syncUiState.syncingVersion === version) syncUiState.syncingVersion = null;
  }
}

function setupMemSwipeGesture() {
  const card = document.getElementById("memorize") || document.getElementById("memCard");
  if (!card || card.__imSwipeBound) return;
  card.__imSwipeBound = true;
  let startX = 0;
  let startY = 0;
  let startTime = 0;
  let tracking = false;
  let cancelled = false;

  card.addEventListener(
    "touchstart",
    (e) => {
      if (!e.touches || e.touches.length !== 1) {
        tracking = false;
        return;
      }
      const target = e.target;
      if (target && typeof target.closest === "function") {
        if (target.closest("pre, code, table, textarea, input, select, button, a")) {
          tracking = false;
          return;
        }
      }
      const sel = window.getSelection && window.getSelection();
      if (sel && sel.toString()) {
        tracking = false;
        return;
      }
      startX = e.touches[0].clientX;
      startY = e.touches[0].clientY;
      startTime = Date.now();
      tracking = true;
      cancelled = false;
    },
    { passive: true }
  );

  card.addEventListener(
    "touchmove",
    (e) => {
      if (!tracking || cancelled) return;
      if (!e.touches || e.touches.length !== 1) {
        cancelled = true;
        return;
      }
      const dx = e.touches[0].clientX - startX;
      const dy = e.touches[0].clientY - startY;
      if (Math.abs(dy) > Math.abs(dx) && Math.abs(dy) > 12) {
        cancelled = true;
      }
    },
    { passive: true }
  );

  card.addEventListener(
    "touchend",
    (e) => {
      if (!tracking || cancelled) return;
      tracking = false;
      const touch = e.changedTouches && e.changedTouches[0];
      if (!touch) return;
      const dx = touch.clientX - startX;
      const dy = touch.clientY - startY;
      const dt = Date.now() - startTime;
      if (Math.abs(dx) < 60 || Math.abs(dx) < Math.abs(dy) * 1.4 || dt > 700) return;

      const bridge = globalThis.InterviewMobile;
      if (dx < 0) {
        if (mem.idx + 1 < mem.total) memNext();
        else if (bridge) bridge.showToast("已经是最后一题了", 1500);
      } else {
        if (mem.idx > 0) memPrev();
        else if (bridge) bridge.showToast("已经是第一题了", 1500);
      }
    },
    { passive: true }
  );

  card.addEventListener(
    "touchcancel",
    () => {
      tracking = false;
      cancelled = true;
    },
    { passive: true }
  );
}

async function initMobileSyncBridge() {
  const bridge = globalThis.InterviewMobile;
  if (!bridge) return;
  const version = syncUiState.connectionVersion;

  setupMemSwipeGesture();

  const statusBtn = document.getElementById("syncStatusBtn");
  if (statusBtn) {
    statusBtn.onclick = () => {
      if (syncUiState.status === "offline" || syncUiState.status === "auth" || globalThis.InterviewOffline?.isOfflineMode?.()) {
        if (bridge.isNative()) {
          openMobileConnectModal({ reason: syncUiState.status, dismissible: true });
        } else {
          switchView("settings");
          const card = document.getElementById("syncSettingsCard");
          if (card && typeof card.scrollIntoView === "function") {
            setTimeout(() => card.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
          }
        }
      } else {
        syncNow({ notify: true, forceMemorize: true });
      }
    };
  }

  document.querySelectorAll("#syncPresetChips [data-preset]").forEach((chip) => {
    chip.onclick = () => {
      const input = document.getElementById("syncServerUrl");
      if (input) input.value = chip.dataset.preset || "";
    };
  });

  document.querySelectorAll("#mcPresetChips [data-mc-preset]").forEach((chip) => {
    chip.onclick = () => {
      const input = document.getElementById("mcServerUrl");
      if (input) input.value = chip.dataset.mcPreset || "";
    };
  });

  const testSaveBtn = document.getElementById("syncTestSaveBtn");
  if (testSaveBtn) {
    testSaveBtn.onclick = async () => {
      const res = await performServerConnectAndSave({
        url: document.getElementById("syncServerUrl")?.value,
        deviceName: document.getElementById("syncDeviceName")?.value,
        username: document.getElementById("syncAuthUser")?.value,
        password: document.getElementById("syncAuthPass")?.value,
        msgEl: document.getElementById("syncActionMsg"),
        btnEl: testSaveBtn,
      });
      if (res.ok) {
        const passEl = document.getElementById("syncAuthPass");
        if (passEl) passEl.value = "";
        await refreshActiveViewData();
      }
    };
  }

  const syncNowBtn = document.getElementById("syncNowBtn");
  if (syncNowBtn) {
    syncNowBtn.onclick = () => syncNow({ notify: true, forceMemorize: true });
  }

  const notifyToggle = document.getElementById("mobileNotifyToggle");
  const notifyTime = document.getElementById("mobileNotifyTime");
  const onNotifyChange = async () => {
    if (!notifyToggle || !notifyTime) return;
    const msgEl = document.getElementById("mobileNotifyMsg");
    const due = syncUiState.lastHealth?.counts?.review_due || 0;
    const out = await bridge.scheduleDailyReminder(notifyToggle.checked, notifyTime.value || "20:00", due);
    if (out.denied) {
      notifyToggle.checked = false;
      if (msgEl) msgEl.textContent = "未授予通知权限";
    } else if (out.enabled) {
      if (msgEl) msgEl.textContent = "已开启每日 " + out.time + " 提醒";
    } else {
      if (msgEl) msgEl.textContent = "已关闭每日提醒";
    }
  };
  if (notifyToggle) notifyToggle.onchange = onNotifyChange;
  if (notifyTime) notifyTime.onchange = () => {
    if (notifyToggle && notifyToggle.checked) onNotifyChange();
    else bridge.setReminderConfig(false, notifyTime.value || "20:00");
  };

  const mcClose = document.getElementById("mcClose");
  const mcLater = document.getElementById("mcLater");
  const mcMask = document.getElementById("mcMask");
  const mcConnectBtn = document.getElementById("mcConnectBtn");
  if (mcClose) mcClose.onclick = closeMobileConnectModal;
  if (mcLater) mcLater.onclick = closeMobileConnectModal;
  if (mcMask) mcMask.onclick = () => {
    const modal = document.getElementById("mobileConnectModal");
    if (!modal || modal.dataset.dismissible !== "false") closeMobileConnectModal();
  };
  if (mcConnectBtn) {
    mcConnectBtn.onclick = async () => {
      const res = await performServerConnectAndSave({
        url: document.getElementById("mcServerUrl")?.value,
        deviceName: document.getElementById("mcDeviceName")?.value,
        username: document.getElementById("mcUser")?.value,
        password: document.getElementById("mcPass")?.value,
        errEl: document.getElementById("mcErr"),
        btnEl: mcConnectBtn,
      });
      if (res.ok) {
        const passEl = document.getElementById("mcPass");
        if (passEl) passEl.value = "";
        closeMobileConnectModal();
        await syncNow({ notify: false, forceMemorize: false });
      }
    };
  }

  window.addEventListener("im:sync-refresh", () => {
    syncNow({ notify: false, forceMemorize: false });
  });

  window.addEventListener("im:auth-required", () => {
    setSyncStatusUI("auth", "需登录");
    if (bridge.isNative()) {
      openMobileConnectModal({ reason: "auth", dismissible: false });
    }
  });

  if (bridge.isNative()) {
    await bridge.ready;
    if (version !== syncUiState.connectionVersion) return;
    setSyncStatusUI("syncing", "连接中…");
    try {
      const ping = await bridge.pingServer();
      if (version !== syncUiState.connectionVersion) return;
      if (ping && ping.auth_required && !bridge.getAuthToken()) {
        setSyncStatusUI("auth", "需登录");
        openMobileConnectModal({ reason: "auth", dismissible: false });
        return;
      }
      const health = await bridge.checkHealth();
      if (version !== syncUiState.connectionVersion) return;
      if (usingOfflineBank() && !allowSourceChange(false)) {
        setSyncStatusUI("offline");
        return;
      }
      resumeServerBank();
      bridge._connected = true;
      syncUiState.lastHealth = health;
      syncUiState.lastSyncAt = (health && health.server_time) || new Date().toISOString();
      setSyncStatusUI("synced", "已同步", syncUiState.lastSyncAt);
      await refreshActiveViewData();
      const rem = bridge.getReminderConfig();
      if (rem.enabled) {
        bridge.scheduleDailyReminder(true, rem.time, health?.counts?.review_due || 0).catch(() => {});
      }
    } catch (e) {
      if (version !== syncUiState.connectionVersion) return;
      bridge._connected = false;
      if (e && e.status === 401) {
        setSyncStatusUI("auth", "需登录");
        openMobileConnectModal({ reason: "auth", dismissible: false });
      } else {
        const offline = globalThis.InterviewOffline;
        let offlineOk = false;
        if (offline && typeof offline.ensureBundle === "function") {
          try {
            const b = await offline.ensureBundle();
            if (version !== syncUiState.connectionVersion) return;
            offline.setOfflineMode(true);
            setSyncStatusUI("offline", "离线题库");
            await refreshActiveViewData();
            bridge.showToast("已启用内置离线题库（" + b.questions.length + " 题）", 2600);
            offlineOk = true;
          } catch (_) {}
        }
        if (!offlineOk && version === syncUiState.connectionVersion) {
          setSyncStatusUI("offline", "离线");
          openMobileConnectModal({ reason: "offline", dismissible: false });
        }
      }
    }
  } else {
    // 桌面浏览器静默探测，若新版后端支持同步接口则更新顶部状态胶囊
    try {
      const health = await bridge.checkHealth();
      if (version !== syncUiState.connectionVersion) return;
      if (health && health.ok) {
        bridge._connected = true;
        syncUiState.lastHealth = health;
        syncUiState.lastSyncAt = health.server_time || new Date().toISOString();
        setSyncStatusUI("synced", "已同步", syncUiState.lastSyncAt);
      }
    } catch (e) {
      if (version !== syncUiState.connectionVersion) return;
      if (e && e.status === 401) {
        setSyncStatusUI("auth", "需登录");
      }
    }
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initMobileSyncBridge);
} else {
  initMobileSyncBridge();
}
