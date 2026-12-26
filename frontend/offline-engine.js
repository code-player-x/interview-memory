// 面试八股文 · 移动端内置离线题库引擎
// 仅在移动端（Capacitor）无法连接后端服务时自动接管 /api/* 请求，
// 从安装包加载题库。离线作答、进度和笔记仅保存在本机。
(function () {
  "use strict";

  const BUNDLE_URL = "./offline-bank.json";
  const LS_PREFIX = "im_offline_v1_";
  let bundlePromise = null;
  let bundleData = null;
  let byIdMap = null;
  let offlineActive = false;

  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(LS_PREFIX + key);
      if (raw) return JSON.parse(raw);
    } catch (_) {}
    return fallback;
  }

  function saveJson(key, val) {
    try {
      localStorage.setItem(LS_PREFIX + key, JSON.stringify(val));
    } catch (_) {}
  }

  function todayStr(d = new Date()) {
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return d.getFullYear() + "-" + m + "-" + day;
  }

  function jsonResponse(data, status = 200) {
    const body = JSON.stringify(data);
    if (typeof Response !== "undefined") {
      return new Response(body, {
        status,
        headers: { "Content-Type": "application/json; charset=utf-8", "X-Offline-Mode": "1" },
      });
    }
    return {
      ok: status >= 200 && status < 300,
      status,
      headers: { get: () => "application/json" },
      json: async () => data,
      text: async () => body,
    };
  }

  async function ensureBundle(rawFetch) {
    if (bundleData) return bundleData;
    if (!bundlePromise) {
      const fn = rawFetch || (typeof window !== "undefined" && window.fetch.bind(window)) || globalThis.fetch;
      bundlePromise = Promise.resolve()
        .then(() => fn(BUNDLE_URL))
        .then(async (res) => {
          if (!res || !res.ok) throw new Error("offline bundle unavailable");
          const data = await res.json();
          if (!data || !Array.isArray(data.questions)) throw new Error("invalid offline bundle");
          bundleData = data;
          byIdMap = new Map();
          for (const q of data.questions) byIdMap.set(Number(q.id), q);
          return bundleData;
        })
        .catch((err) => {
          bundlePromise = null;
          throw err;
        });
    }
    return bundlePromise;
  }

  function filterQuestions(questions, params) {
    const cat = (params.get("category") || "").trim();
    const kw = (params.get("keyword") || "").trim().toLowerCase();
    const diff = parseInt(params.get("difficulty") || "0", 10) || 0;
    const level = Number(params.get("level"));
    const tagStr = (params.get("tags") || "").trim();
    const reqTags = tagStr
      ? tagStr.split(",").map((t) => t.trim().toLowerCase()).filter(Boolean)
      : [];

    return questions.filter((q) => {
      if (cat && q.category !== cat) return false;
      if (diff && q.difficulty !== diff) return false;
      if (level === 1 && q.difficulty > 2) return false;
      if (level === 2 && q.difficulty !== 3) return false;
      if (level === 3 && q.difficulty < 4) return false;
      if (reqTags.length) {
        const qTags = String(q.tags || "").split(",").map((t) => t.trim().toLowerCase());
        for (const rt of reqTags) {
          if (!qTags.includes(rt)) return false;
        }
      }
      if (kw) {
        const hay = [q.question_text, q.reference_answer, q.category, q.tags, q.keywords].join(" ").toLowerCase();
        if (!hay.includes(kw)) return false;
      }
      return true;
    });
  }

  function parseBody(init) {
    if (!init || !init.body) return {};
    if (typeof init.body === "string") {
      try { return JSON.parse(init.body); } catch (_) { return {}; }
    }
    return {};
  }

  function dueReviews() {
    const now = Date.now();
    return Object.values(loadJson("review", {}))
      .filter(r => r.status === "pending" && Date.parse(r.next_review_at) <= now);
  }

  function selectQuiz(questions, params, count) {
    const category = (params.get("category") || "").trim();
    const company = (params.get("company") || "").trim().toLowerCase();
    const mode = params.get("mode") || "weak";
    const pool = questions.filter(q => (!category || q.category === category)
      && (!company || (q.platform || "").toLowerCase().includes(company)));
    const wrong = loadJson("wrong", {});
    const quota = mode === "weak" ? count : mode === "mixed" ? Math.floor(count / 2) : 0;
    const picked = pool.filter(q => wrong[q.id] && wrong[q.id].mastery !== "mastered")
      .sort((a, b) => wrong[b.id].wrong_count - wrong[a.id].wrong_count).slice(0, quota);
    const chosen = new Set(picked);
    const rest = pool.filter(q => !chosen.has(q));
    while (picked.length < count && rest.length) {
      const i = Math.floor(Math.random() * rest.length);
      picked.push(rest[i]);
      rest[i] = rest[rest.length - 1];
      rest.pop();
    }
    return picked.map(({ id, category, platform, tags, question_text, difficulty }) =>
      ({ id, category, platform, tags, question_text, difficulty }));
  }

  // A retry of the current attempt should not increment the local counters again.
  const lastAttempt = new Map();
  function submitAnswers(items, requestId, quiz) {
    const previous = lastAttempt.get(quiz);
    const fingerprint = JSON.stringify(items);
    if (requestId && requestId === previous?.requestId) {
      if (previous.fingerprint !== fingerprint) return jsonResponse({ detail: "请求编号已用于其他答案" }, 409);
      return jsonResponse(previous.response);
    }
    const nowIso = new Date().toISOString();
    const day = todayStr();
    const activity = loadJson("activity", {});
    const stats = activity[day] || { day, answered: 0, correct: 0, wrong: 0 };
    const categories = new Set(loadJson("answeredCategories", []));
    const wrong = loadJson("wrong", {});
    const review = loadJson("review", {});
    const results = items.map((item, idx) => {
      const question_id = Number(item.question_id);
      const q = byIdMap.get(question_id);
      const user_answer = String(item.user_answer || "");
      const result = {
        question_id, user_answer, submission_id: null, is_correct: null, judge_by: "",
        reference_answer: q?.reference_answer || "", error_reason: "", explanation: "未作答",
      };
      if (!q) return { ...result, explanation: "题目不存在", error_reason: "question_missing" };
      const ua = user_answer.trim();
      if (!ua) return result;
      // Both single questions and quizzes use the same offline self-assessment.
      const kws = String(q.keywords || "").split(/[,，、\s]+/).map(s => s.toLowerCase()).filter(s => s.length >= 2);
      const lower = ua.toLowerCase();
      const hits = kws.filter(k => lower.includes(k)).length;
      const correct = ua.length >= 25 && (!kws.length || hits >= Math.ceil(kws.length * 0.35));
      stats.answered++;
      stats[correct ? "correct" : "wrong"]++;
      if (q.category) categories.add(q.category);
      if (!correct) {
        const prev = wrong[q.id];
        const wrong_count = (prev?.wrong_count || 0) + 1;
        const info = { question_id, question_text: q.question_text, category: q.category, wrong_count };
        result.error_reason = "离线自测未完整覆盖要点";
        wrong[q.id] = {
          ...info, first_wrong_at: prev?.first_wrong_at || nowIso, last_user_answer: ua,
          error_reason: result.error_reason, mastery: "reviewing", updated_at: nowIso,
        };
        review[q.id] = {
          ...info, stage: 0, review_count: review[q.id]?.review_count || 0, status: "pending",
          version: (review[q.id]?.version || 0) + 1, next_review_at: nowIso,
        };
      }
      return {
        ...result, submission_id: Date.now() + idx, is_correct: correct, judge_by: "offline", source: "offline",
        explanation: correct
          ? "离线模式：已通过关键词自测，请对照参考解析复核细节。"
          : "离线模式：回答偏简略或未命中核心关键词，已加入本地错题本与待复习。",
      };
    });
    if (results.some(r => r.is_correct !== null)) {
      activity[day] = stats;
      saveJson("activity", activity);
      saveJson("answeredCategories", Array.from(categories));
      saveJson("wrong", wrong);
      saveJson("review", review);
    }
    const response = quiz ? { results } : results[0];
    if (requestId) lastAttempt.set(quiz, { requestId, fingerprint, response });
    return jsonResponse(response);
  }

  // Local calendar arithmetic avoids UTC midnight and DST boundary errors.
  function shiftDay(day, delta) {
    const date = new Date(day + "T12:00:00");
    date.setDate(date.getDate() + delta);
    return todayStr(date);
  }

  function monthGoal(month) {
    const goal = loadJson("goal", null);
    if (goal && !goal.month) {
      goal.month = month;
      saveJson("goal", goal);
    }
    return goal?.month === month ? goal : { month, target: 100 };
  }

  function studyCalendar() {
    const now = new Date();
    const today = todayStr(now);
    const monday = shiftDay(today, -((now.getDay() + 6) % 7));
    const monthStart = today.slice(0, 7) + "-01";
    const focus = loadJson("focus", []).filter(f => f.completed && ["focus", "pomodoro"].includes(f.kind));
    const minutes = start => focus.reduce((sum, f) =>
      sum + (f.day >= start && f.day <= today ? f.minutes : 0), 0);
    return { today, monday, monthStart, focus, minutes };
  }

  function growthSummary(questions) {
    const { today, monday, monthStart, focus, minutes } = studyCalendar();
    const activity = Object.values(loadJson("activity", {})).filter(a => a.day <= today);
    function report(start) {
      let answered = 0, correct = 0, wrong = 0;
      for (const a of activity) {
        if (a.day < start) continue;
        answered += a.answered;
        correct += a.correct;
        wrong += a.wrong;
      }
      const accuracy = correct + wrong ? Math.round(1000 * correct / (correct + wrong)) / 10 : 0;
      return { answered, correct, wrong, accuracy, focus_minutes: minutes(start) };
    }
    const active = activity.filter(a => a.answered > 0).map(a => a.day).sort();
    let previous, streak = 0, longest = 0;
    for (const day of active) {
      streak = previous && shiftDay(previous, 1) === day ? streak + 1 : 1;
      longest = Math.max(streak, longest);
      previous = day;
    }
    if (previous && previous < shiftDay(today, -1)) streak = 0;
    const total = report("");
    const month = report(monthStart);
    const goal = monthGoal(today.slice(0, 7));
    const wrongBook = Object.values(loadJson("wrong", {}));
    const practiced = new Set(loadJson("answeredCategories", []));
    for (const q of wrongBook) practiced.add(q.category);
    const categories = new Set(questions.map(q => q.category).filter(Boolean));
    const categoryCount = Array.from(categories).filter(c => practiced.has(c)).length;
    const reviews = Object.values(loadJson("review", {})).reduce((n, r) => n + (r.review_count || 0), 0);
    function badge(id, name, icon, desc, value, target) {
      return { id, name, icon, desc, unlocked: value >= target, progress: Math.min(value, target), target };
    }
    const badges = [
      badge("first_step", "初心者", "🌱", "完成第一次作答", total.answered, 1),
      badge("streak_7", "七日筑基", "🔥", "连续学习 7 天", streak, 7),
      badge("streak_30", "月半如锋", "⚔️", "连续学习 30 天", streak, 30),
      badge("streak_100", "百日磨剑", "🗡️", "连续学习 100 天", streak, 100),
      badge("hundred", "百题斩", "💯", "累计答对 100 题", total.correct, 100),
      badge("thousand", "千题斩", "🏆", "累计答对 1000 题", total.correct, 1000),
      badge("all_cats", "全分类通关", "🧭", "每个分类都练过", categoryCount, categories.size || 1),
      badge("reviewer", "复习大师", "🔁", "完成 100 次复习", reviews, 100),
      badge("focus50", "番茄达人", "🍅", "完成 50 个番茄", focus.length, 50),
      badge("focus10h", "专注十时", "⏳", "累计专注 600 分钟", total.focus_minutes, 600),
      badge("exp_sharer", "面经贡献", "📝", "记录 1 篇面经", loadJson("exp", []).length, 1),
      badge("goal_keeper", "目标达成", "🎯", "本月达成目标题数", month.answered, goal.target),
    ];
    return {
      streak, longest_streak: longest, total_submissions: total.answered, correct: total.correct,
      wrong_book: wrongBook.length, focus_minutes_total: total.focus_minutes,
      badges, badges_unlocked: badges.filter(b => b.unlocked).length, badges_total: badges.length,
      report: { week: report(monday), month },
      goal: { ...goal, current: month.answered, percent: Math.round(1000 * month.answered / goal.target) / 10 },
    };
  }

  async function handle(matchedPath, init, rawFetch) {
    const bundle = await ensureBundle(rawFetch);
    const method = ((init && init.method) || "GET").toUpperCase();
    const qIdx = matchedPath.indexOf("?");
    const pathname = qIdx >= 0 ? matchedPath.slice(0, qIdx) : matchedPath;
    const params = new URLSearchParams(qIdx >= 0 ? matchedPath.slice(qIdx + 1) : "");
    const nowIso = new Date().toISOString();

    // 1. Mobile Ping & Health
    if (pathname === "/api/mobile/ping" && method === "GET") {
      return jsonResponse({
        ok: true,
        service: "interview-memory",
        version: bundle.version || "1.1.0",
        auth_required: false,
        offline: true,
        server_time: nowIso,
      });
    }
    if (pathname === "/api/mobile/health" && method === "GET") {
      const wrong = loadJson("wrong", {});
      const todos = loadJson("todos", []);
      const notes = loadJson("notes", {});
      const masteredMap = loadJson("mastered", {});
      const dueCount = dueReviews().length;
      const notesCount = Object.values(notes).reduce((s, arr) => s + (Array.isArray(arr) ? arr.length : 0), 0);
      return jsonResponse({
        ok: true,
        service: "interview-memory",
        version: bundle.version || "1.1.0",
        auth_required: false,
        offline: true,
        server_time: nowIso,
        db_backend: "offline-bundle",
        articles_available: false,
        counts: {
          questions: bundle.questions.length,
          wrong_book: Object.keys(wrong).length,
          review_due: dueCount,
          submissions: Object.values(loadJson("activity", {})).reduce((s, a) => s + (a.answered || 0), 0),
          notes: notesCount,
          mastered: Object.keys(masteredMap).length,
          todos_open: todos.filter((t) => !t.deleted && !t.done).length,
        },
      });
    }

    // 2. Categories & Tags
    if (pathname === "/api/categories" && method === "GET") {
      return jsonResponse(bundle.categories.map((c) => c.name));
    }
    if ((pathname === "/api/categories/detail" || pathname === "/api/categories/meta") && method === "GET") {
      const masteredMap = loadJson("mastered", {});
      const mCounts = {};
      for (const idStr of Object.keys(masteredMap)) {
        const q = byIdMap.get(Number(idStr));
        if (q && q.category) mCounts[q.category] = (mCounts[q.category] || 0) + 1;
      }
      return jsonResponse(bundle.categories.map((c) => Object.assign({}, c, { mastered_count: mCounts[c.name] || 0 })));
    }
    if (pathname === "/api/tags" && method === "GET") {
      const s = new Set();
      for (const q of bundle.questions) {
        String(q.tags || "").split(",").forEach((t) => { const v = t.trim(); if (v) s.add(v); });
      }
      return jsonResponse(Array.from(s).sort());
    }

    // 2.5 Mastery (斩题)
    if (pathname === "/api/mastered" && method === "GET") {
      const masteredMap = loadJson("mastered", {});
      const cat = (params.get("category") || "").trim();
      const items = Object.keys(masteredMap)
        .map((idStr) => {
          const q = byIdMap.get(Number(idStr));
          if (!q) return null;
          if (cat && q.category !== cat) return null;
          return {
            id: q.id,
            category: q.category || "",
            difficulty: q.difficulty || 3,
            question_text: q.question_text,
            mastered_at: masteredMap[idStr],
          };
        })
        .filter(Boolean)
        .sort((a, b) => String(b.mastered_at || "").localeCompare(String(a.mastered_at || "")));
      const offset = Math.max(0, parseInt(params.get("offset") || "0", 10) || 0);
      const limit = Math.min(500, Math.max(1, parseInt(params.get("limit") || "100", 10) || 100));
      return jsonResponse({ total: items.length, ids: items.map((x) => x.id), items: items.slice(offset, offset + limit) });
    }
    if (pathname === "/api/mastered/restore" && method === "POST") {
      const body = parseBody(init);
      const masteredMap = loadJson("mastered", {});
      const cat = String(body.category || "").trim();
      const days = Math.max(0, parseInt(body.older_than_days || "0", 10) || 0);
      const cutoff = days > 0 ? Date.now() - days * 86400000 : null;
      let restored = 0;
      for (const idStr of Object.keys(masteredMap)) {
        const q = byIdMap.get(Number(idStr));
        if (cat && (!q || q.category !== cat)) continue;
        if (cutoff !== null && Date.parse(masteredMap[idStr]) > cutoff) continue;
        delete masteredMap[idStr];
        restored += 1;
      }
      saveJson("mastered", masteredMap);
      return jsonResponse({ ok: true, restored, mastered_count: Object.keys(masteredMap).length });
    }
    const mastMatch = pathname.match(/^\/api\/mastered\/(\d+)$/);
    if (mastMatch) {
      const qid = Number(mastMatch[1]);
      const masteredMap = loadJson("mastered", {});
      if (method === "POST") {
        if (!byIdMap.get(qid)) return jsonResponse({ detail: "题目不存在" }, 404);
        if (!masteredMap[qid]) masteredMap[qid] = nowIso;
        saveJson("mastered", masteredMap);
        return jsonResponse({ ok: true, question_id: qid, mastered: true, mastered_at: masteredMap[qid], mastered_count: Object.keys(masteredMap).length });
      }
      if (method === "DELETE") {
        delete masteredMap[qid];
        saveJson("mastered", masteredMap);
        return jsonResponse({ ok: true, question_id: qid, mastered: false, mastered_count: Object.keys(masteredMap).length });
      }
    }

    // 3. Questions list / detail / random
    if (pathname === "/api/questions" && method === "GET") {
      const masteredMap = loadJson("mastered", {});
      const wrongMap = loadJson("wrong", {});
      const mastery = (params.get("mastery") || "all").trim().toLowerCase();
      let matched = filterQuestions(bundle.questions, params);
      if (mastery === "unmastered") matched = matched.filter((q) => !masteredMap[q.id]);
      else if (mastery === "mastered") matched = matched.filter((q) => Boolean(masteredMap[q.id]));
      else if (mastery === "wrong") matched = matched.filter((q) => Boolean(wrongMap[q.id]));
      const offset = Math.max(0, parseInt(params.get("offset") || "0", 10) || 0);
      const limit = Math.min(200, Math.max(1, parseInt(params.get("limit") || "20", 10) || 20));
      return jsonResponse({
        total: matched.length,
        items: matched.slice(offset, offset + limit).map((q) => Object.assign({}, q, { is_mastered: Boolean(masteredMap[q.id]) })),
      });
    }
    const qMatch = pathname.match(/^\/api\/question\/(\d+)$/);
    if (qMatch && method === "GET") {
      const q = byIdMap.get(Number(qMatch[1]));
      if (!q) return jsonResponse({ detail: "题目不存在" }, 404);
      const masteredMap = loadJson("mastered", {});
      return jsonResponse(Object.assign({}, q, { is_mastered: Boolean(masteredMap[q.id]) }));
    }
    if (pathname === "/api/questions/random" && method === "GET") {
      const q = bundle.questions[Math.floor(Math.random() * bundle.questions.length)];
      return jsonResponse(q || null);
    }

    // 4. Practice next (GET or POST)
    if (pathname === "/api/practice/next" && (method === "GET" || method === "POST")) {
      const body = method === "POST" ? parseBody(init) : {};
      const cat = (body.category || params.get("category") || "").trim();
      const catsParam = body.categories || (params.get("categories") ? params.get("categories").split(",") : []);
      const catSet = new Set(Array.isArray(catsParam) ? catsParam.map((c) => c.trim()).filter(Boolean) : []);
      if (cat) catSet.add(cat);
      const mode = (body.mode || params.get("mode") || "random").trim();
      const seenRaw = body.seen_ids || (params.get("seen_ids") || "").split(",");
      const seenSet = new Set((Array.isArray(seenRaw) ? seenRaw : []).map((x) => Number(x)).filter((n) => n > 0));
      const offset = Math.max(0, parseInt(body.offset ?? params.get("offset") ?? "0", 10) || 0);

      const excludeMastered = String(body.exclude_mastered ?? params.get("exclude_mastered") ?? "true").toLowerCase() !== "false";
      const masteredMap = loadJson("mastered", {});
      const basePool = catSet.size ? bundle.questions.filter((q) => catSet.has(q.category)) : bundle.questions;
      const pool = excludeMastered ? basePool.filter((q) => !masteredMap[q.id]) : basePool;
      if (!pool.length) {
        return jsonResponse({ detail: excludeMastered && basePool.length ? "该范围内题目已全部斩完，可在「已斩题」中恢复" : "该分类下暂无题目" }, 404);
      }

      let chosen = null;
      let roundComplete = false;
      let remaining = 0;
      if (mode === "sequential") {
        const idx = offset % pool.length;
        chosen = pool[idx];
        remaining = Math.max(0, pool.length - idx - 1);
      } else {
        let unseen = pool.filter((q) => !seenSet.has(q.id));
        if (!unseen.length) {
          unseen = pool;
          roundComplete = true;
        }
        chosen = unseen[Math.floor(Math.random() * unseen.length)];
        remaining = Math.max(0, unseen.length - 1);
      }
      return jsonResponse(Object.assign({}, chosen, {
        total: pool.length,
        remaining,
        round_complete: roundComplete,
      }));
    }

    // 5. Answer submission (offline self-practice with reference answer)
    if (pathname === "/api/answer" && method === "POST") {
      const body = parseBody(init);
      if (!byIdMap.has(Number(body.question_id))) return jsonResponse({ detail: "题目不存在" }, 404);
      if (!String(body.user_answer || "").trim()) return jsonResponse({ detail: "答案不能为空" }, 422);
      return submitAnswers([body], body.request_id, false);
    }

    // 6. Notes (localStorage persisted)
    const noteListMatch = pathname.match(/^\/api\/questions\/(\d+)\/notes$/);
    if (noteListMatch) {
      const qid = noteListMatch[1];
      const allNotes = loadJson("notes", {});
      if (method === "GET") {
        return jsonResponse(allNotes[qid] || []);
      }
      if (method === "POST") {
        const body = parseBody(init);
        const content = String(body.content || "").trim();
        if (!content) return jsonResponse({ detail: "笔记内容不能为空" }, 422);
        const item = { id: Date.now(), question_id: Number(qid), content, created_at: nowIso, updated_at: nowIso };
        allNotes[qid] = [item, ...(allNotes[qid] || [])];
        saveJson("notes", allNotes);
        return jsonResponse(item, 200);
      }
    }
    const noteDelMatch = pathname.match(/^\/api\/questions\/(\d+)\/notes\/(\d+)$/);
    if (noteDelMatch && method === "DELETE") {
      const qid = noteDelMatch[1];
      const nid = Number(noteDelMatch[2]);
      const allNotes = loadJson("notes", {});
      allNotes[qid] = (allNotes[qid] || []).filter((n) => n.id !== nid);
      saveJson("notes", allNotes);
      return jsonResponse({ ok: true });
    }

    // 7. Wrong book & Review
    if (pathname === "/api/wrong-book" && method === "GET") {
      const wrong = Object.values(loadJson("wrong", {}));
      const cat = (params.get("category") || "").trim().toLowerCase();
      const only = params.get("only_reviewing") === "true";
      const filtered = wrong.filter((w) => {
        if (cat && !String(w.category || "").toLowerCase().includes(cat)) return false;
        if (only && w.mastery === "mastered") return false;
        return true;
      });
      if (params.get("group_by_reason") === "true") {
        const map = {};
        for (const w of filtered) {
          const r = w.error_reason || "未归类";
          if (!map[r]) map[r] = [];
          map[r].push(w);
        }
        return jsonResponse({ groups: Object.keys(map).map((reason) => ({ reason, items: map[reason] })) });
      }
      return jsonResponse(filtered);
    }
    const wbMaster = pathname.match(/^\/api\/wrong-book\/(\d+)\/master$/);
    if (wbMaster && method === "POST") {
      const wrong = loadJson("wrong", {});
      if (wrong[wbMaster[1]]) {
        wrong[wbMaster[1]].mastery = "mastered";
        saveJson("wrong", wrong);
      }
      const rev = loadJson("review", {});
      if (rev[wbMaster[1]]) {
        rev[wbMaster[1]].status = "mastered";
        saveJson("review", rev);
      }
      return jsonResponse({ ok: true });
    }
    if (pathname === "/api/review/due" && method === "GET") {
      const limit = Math.max(0, parseInt(params.get("limit") || "0", 10) || 0);
      const rev = dueReviews()
        .sort((a, b) => (a.stage || 0) - (b.stage || 0) || Date.parse(a.next_review_at) - Date.parse(b.next_review_at));
      const totalDue = rev.length;
      const sliced = limit > 0 ? rev.slice(0, limit) : rev;
      const resp = jsonResponse(sliced);
      if (resp.headers && typeof resp.headers.set === "function") {
        resp.headers.set("X-Review-Total-Due", String(totalDue));
      }
      return resp;
    }
    const revPost = pathname.match(/^\/api\/review\/(\d+)$/);
    if (revPost && method === "POST") {
      const body = parseBody(init);
      const rev = loadJson("review", {});
      const item = rev[revPost[1]];
      let suggestMaster = false;
      if (item) {
        const steps = [1, 2, 4, 7, 15, 30];
        item.review_count = (item.review_count || 0) + 1;
        if (body.remembered) {
          item.stage = (item.stage || 0) + 1;
          suggestMaster = item.stage >= 4;
          if (item.stage >= steps.length) {
            item.status = "mastered";
          } else {
            item.next_review_at = new Date(Date.now() + steps[item.stage] * 86400000).toISOString();
          }
        } else {
          item.stage = 0;
          item.next_review_at = new Date(Date.now() + 86400000).toISOString();
          const masteredMap = loadJson("mastered", {});
          if (masteredMap[revPost[1]]) {
            delete masteredMap[revPost[1]];
            saveJson("mastered", masteredMap);
          }
        }
        item.version = (item.version || 0) + 1;
        saveJson("review", rev);
      }
      return jsonResponse({ ok: true, suggest_master: suggestMaster });
    }

    // 8. Activity & Growth
    if (pathname === "/api/activity" && method === "GET") {
      const act = loadJson("activity", {});
      return jsonResponse(Object.values(act));
    }
    if (pathname === "/api/growth/summary" && method === "GET") {
      return jsonResponse(growthSummary(bundle.questions));
    }
    if (pathname === "/api/growth/goal") {
      const month = todayStr().slice(0, 7);
      if (method === "PUT") {
        const target = Number(parseBody(init).target ?? 100);
        if (!Number.isInteger(target)) return jsonResponse({ detail: "目标题数应为整数" }, 422);
        const goal = { month, target: Math.max(1, target) };
        saveJson("goal", goal);
        return jsonResponse(goal);
      }
      return jsonResponse(monthGoal(month));
    }

    // 9. Smart Quiz
    if (pathname === "/api/quiz/generate" && method === "GET") {
      const count = Number(params.get("count") ?? 10);
      if (!Number.isInteger(count)) return jsonResponse({ detail: "组卷题数应为整数" }, 422);
      const picked = selectQuiz(bundle.questions, params, Math.min(50, Math.max(1, count)));
      return picked.length ? jsonResponse(picked) : jsonResponse({ detail: "该范围内没有题目，换个分类或公司试试" }, 404);
    }
    if (pathname === "/api/quiz/submit" && method === "POST") {
      const body = parseBody(init);
      const items = body.items;
      if (!Array.isArray(items) || items.length > 50 || items.some(it => !Number.isInteger(it?.question_id))) {
        return jsonResponse({ detail: "请提交包含有效题号的试卷，最多 50 道题" }, 422);
      }
      if (new Set(items.map(it => it.question_id)).size !== items.length) {
        return jsonResponse({ detail: "同一份试卷不能重复提交同一道题" }, 422);
      }
      return submitAnswers(items, body.request_id, true);
    }

    // 10. Todos & Pomodoro
    if (pathname === "/api/todos") {
      let todos = loadJson("todos", []);
      if (method === "GET") {
        return jsonResponse(todos.filter((t) => !t.deleted));
      }
      if (method === "POST") {
        const body = parseBody(init);
        const item = {
          id: Date.now(),
          title: String(body.title || "").trim(),
          note: body.note || "",
          category: body.category || "默认",
          priority: body.priority || 1,
          due_date: body.due_date || null,
          done: false,
          deleted: false,
          created_at: nowIso,
        };
        todos.unshift(item);
        saveJson("todos", todos);
        return jsonResponse(item);
      }
    }
    const todoMatch = pathname.match(/^\/api\/todos\/(\d+)$/);
    if (todoMatch) {
      const tid = Number(todoMatch[1]);
      let todos = loadJson("todos", []);
      const idx = todos.findIndex((t) => t.id === tid);
      if (idx >= 0) {
        if (method === "PUT") {
          Object.assign(todos[idx], parseBody(init));
          saveJson("todos", todos);
          return jsonResponse(todos[idx]);
        }
        if (method === "DELETE") {
          todos[idx].deleted = true;
          saveJson("todos", todos);
          return jsonResponse({ ok: true });
        }
      }
      return jsonResponse({ ok: true });
    }
    if (pathname === "/api/todo/categories" && method === "GET") {
      const todos = loadJson("todos", []).filter((t) => !t.deleted);
      const map = {};
      for (const t of todos) {
        if (t.category) map[t.category] = (map[t.category] || 0) + 1;
      }
      return jsonResponse(Object.keys(map).map((name) => ({ name, count: map[name] })));
    }
    if (pathname === "/api/pomodoro/complete" && method === "POST") {
      const body = parseBody(init);
      const focus = loadJson("focus", []);
      const minutes = Number(body.minutes ?? 25);
      const kind = body.kind ?? "focus";
      if (!Number.isInteger(minutes) || minutes < 1 || minutes > 1440 || !["focus", "break"].includes(kind)) {
        return jsonResponse({ detail: "番茄类型或时长无效" }, 422);
      }
      const item = {
        id: Date.now(), day: todayStr(new Date(Date.now() - minutes * 60000)),
        kind, minutes, completed: body.completed !== false,
      };
      focus.push(item);
      saveJson("focus", focus);
      return jsonResponse(item);
    }
    if (pathname === "/api/pomodoro/stats" && method === "GET") {
      const { today, monday, monthStart, focus, minutes } = studyCalendar();
      const daily = new Map();
      for (const f of focus) daily.set(f.day, (daily.get(f.day) || 0) + f.minutes);
      const heatmap = Array.from({ length: 17 * 7 }, (_, i) => {
        const day = shiftDay(monday, i - 16 * 7);
        return { day, minutes: daily.get(day) || 0 };
      });
      return jsonResponse({
        today: { minutes: daily.get(today) || 0, count: focus.filter(f => f.day === today).length },
        week: { minutes: minutes(monday) },
        month: { minutes: minutes(monthStart) },
        heatmap,
        week_overview: heatmap.slice(-7).map(({ minutes }) => ({ minutes })),
      });
    }

    // 11. Progress Sync (offline local persistence)
    if (pathname === "/api/sync/progress" && method === "GET") {
      const scopes = loadJson("progress", {});
      return jsonResponse({
        server_time: nowIso,
        scopes,
        summary: {
          questions: bundle.questions.length,
          wrong_book: Object.keys(loadJson("wrong", {})).length,
          review_due: dueReviews().length,
          answered_today: (loadJson("activity", {})[todayStr()] || {}).answered || 0,
        },
      });
    }
    const progMatch = pathname.match(/^\/api\/sync\/progress\/([a-z0-9_-]+)$/);
    if (progMatch) {
      const scope = progMatch[1];
      const scopes = loadJson("progress", {});
      if (method === "PUT") {
        const body = parseBody(init);
        scopes[scope] = {
          scope_key: scope,
          payload: body.payload || {},
          device_name: body.device_name || "Android 离线",
          version: ((scopes[scope] && scopes[scope].version) || 0) + 1,
          updated_at: nowIso,
        };
        saveJson("progress", scopes);
        return jsonResponse(scopes[scope]);
      }
      if (method === "DELETE") {
        delete scopes[scope];
        saveJson("progress", scopes);
        return jsonResponse({ ok: true, scope_key: scope });
      }
    }

    // 12. Settings / Experiences / Articles
    if (pathname === "/api/settings") {
      if (method === "POST") {
        const s = Object.assign(loadJson("settings", {}), parseBody(init));
        saveJson("settings", s);
        return jsonResponse(s);
      }
      return jsonResponse(loadJson("settings", { email: "", push_time: "09:00", ebbinghaus_steps: "1,2,4,7,15,30", schedule_mode: "ebbinghaus" }));
    }
    if (pathname === "/api/experiences") {
      const exps = loadJson("exp", []);
      if (method === "POST") {
        const item = Object.assign({ id: Date.now(), created_at: nowIso }, parseBody(init));
        exps.unshift(item);
        saveJson("exp", exps);
        return jsonResponse(item);
      }
      return jsonResponse(exps);
    }
    if (pathname === "/api/articles/status" && method === "GET") {
      return jsonResponse({ available: false, message: "当前为离线题库模式；连回电脑或云端服务器后可浏览技术文章摘抄。" });
    }

    return jsonResponse({ detail: "当前为离线模式，该操作需连接电脑或云端后端服务" }, 503);
  }

  const api = {
    isOfflineMode: () => offlineActive,
    setOfflineMode: (v) => { offlineActive = Boolean(v); },
    ensureBundle,
    handle,
  };

  if (typeof window !== "undefined") window.InterviewOffline = api;
  globalThis.InterviewOffline = api;
})();
