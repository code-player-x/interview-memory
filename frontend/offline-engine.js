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
  class StorageError extends Error {}

  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(LS_PREFIX + key);
      if (raw !== null) return JSON.parse(raw);
    } catch (_) {
      throw new StorageError("无法读取本机学习记录，请检查存储权限或数据是否损坏");
    }
    return fallback;
  }

  function saveJson(key, val) {
    try {
      localStorage.setItem(LS_PREFIX + key, JSON.stringify(val));
    } catch (cause) {
      const err = new StorageError("本机保存失败，请检查存储空间和权限后重试");
      err.quota = cause?.name === "QuotaExceededError";
      throw err;
    }
  }

  // One setItem commits the attempt, counters and card state together. Read
  // pre-upgrade keys until the first successful commit, including after a crash.
  const rowKeys = ["activity", "wrong", "review", "mastered"];
  const legacyKeys = [...rowKeys, "answeredCategories"];
  function loadLegacy() {
    const state = { attempts: [], legacy: true };
    for (const key of legacyKeys) state[key] = loadJson(key, key === "answeredCategories" ? [] : {});
    for (const card of Object.values(state.review)) {
      card.stage = (card.stage || 0) + 1; // Older offline stages were zero-based.
      if (card.status === "mastered") card.status = "done";
      card.schedule_mode = "ebbinghaus";
    }
    return state;
  }

  // A nearly full WebView may lack room for a second copy of the entire
  // history. In that case keep the old keys read-only and commit only changes.
  function loadLearning() {
    const saved = loadJson("learning", null);
    if (!saved) return loadLegacy();
    if (!saved.overlay) return saved;
    const state = loadLegacy();
    state.legacy = "overlay";
    state.attempts = saved.attempts;
    state.answeredCategories = saved.answeredCategories;
    for (const key of rowKeys) {
      for (const [id, row] of Object.entries(saved[key])) {
        if (row === null) delete state[key][id];
        else state[key][id] = row;
      }
    }
    return state;
  }

  function saveOverlay(state) {
    const base = loadLegacy();
    const changes = { overlay: true, attempts: state.attempts, answeredCategories: state.answeredCategories };
    for (const key of rowKeys) {
      changes[key] = {};
      for (const [id, row] of Object.entries(state[key])) {
        if (JSON.stringify(base[key][id]) !== JSON.stringify(row)) changes[key][id] = row;
      }
      for (const id of Object.keys(base[key])) {
        if (!(id in state[key])) changes[key][id] = null; // restored/unmastered
      }
    }
    saveJson("learning", changes);
  }

  function saveLearning(state) {
    const legacy = state.legacy;
    delete state.legacy;
    if (legacy === "overlay") return saveOverlay(state);
    try {
      saveJson("learning", state);
    } catch (err) {
      if (legacy && err.quota) return saveOverlay(state);
      throw err;
    }
    if (legacy) {
      for (const key of legacyKeys) {
        try { localStorage.removeItem(LS_PREFIX + key); } catch (_) {}
      }
    }
  }

  function todayStr(d = new Date()) {
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return d.getFullYear() + "-" + m + "-" + day;
  }

  function nextRecordId(records) {
    return records.reduce((next, record) =>
      Number.isSafeInteger(record.id) ? Math.max(next, record.id + 1) : next, Date.now());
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

  function dueReviews(state) {
    const now = Date.now();
    return Object.values(state.review)
      .filter(r => r.status === "pending" && Date.parse(r.next_review_at) <= now);
  }

  function reviewWrongCount(state, card) {
    return state.wrong[card.question_id]?.wrong_count ?? card.wrong_count ?? 0;
  }

  const defaultSettings = {
    email: "", push_time: "09:00", ebbinghaus_steps: "1,2,4,7,15,30,60", schedule_mode: "ebbinghaus",
  };

  function parseSteps(value) {
    const steps = String(value).split(",").map(Number);
    return steps.length <= 100 && steps.every((n, i) =>
      Number.isInteger(n) && n >= 1 && n <= 36500 && (!i || n > steps[i - 1])) ? steps : null;
  }

  function reviewSettings() {
    const settings = loadJson("settings", defaultSettings);
    return {
      schedule_mode: settings.schedule_mode === "sm2" ? "sm2" : "ebbinghaus",
      steps: parseSteps(settings.ebbinghaus_steps) || parseSteps(defaultSettings.ebbinghaus_steps),
    };
  }

  function reviewCard(state, id, body) {
    const card = state.review[id];
    if (!card) return jsonResponse({ detail: "无复习计划" }, 404);
    const { schedule_mode, steps } = reviewSettings();
    const current = { ...card, schedule_mode, wrong_count: reviewWrongCount(state, card) };
    for (const key of ["stage", "review_count", "status", "version", "schedule_mode", "wrong_count"]) {
      const expected = body["expected_" + key];
      if (expected != null && expected !== (current[key] ?? 0)) {
        return jsonResponse({ detail: "复习记录或调度策略已更新，请刷新后重试" }, 409);
      }
    }
    const quality = body.quality ?? (body.remembered === false ? 1 : 4);
    if (!Number.isInteger(quality) || quality < 0 || quality > 5) {
      return jsonResponse({ detail: "复习评分应为 0 到 5 的整数" }, 422);
    }
    const remembered = quality >= 3;
    const done = card.status === "done";
    const restart = done || card.schedule_mode !== schedule_mode;
    if (!done || !remembered) {
      let days;
      if (schedule_mode === "sm2") {
        // Keep the same SM-2 progression and day limits as backend/ebbinghaus.py.
        const ef = restart ? 2.5 : card.ease_factor || 2.5;
        const missed = 5 - quality;
        card.ease_factor = Number(Math.max(1.3, ef + 0.1 - missed * (0.08 + missed * 0.02)).toFixed(4));
        const reps = remembered ? 1 + (restart ? 0 : card.sm2_repetitions || 0) : 0;
        card.sm2_repetitions = reps;
        const interval = (card.interval_days || 1) * card.ease_factor;
        // Python round() breaks exact ties toward the even integer.
        const rounded = interval % 2 === 0.5 ? Math.floor(interval) : Math.round(interval);
        days = reps < 2 ? 1 : reps === 2 ? 6 : Math.min(36500, rounded);
        card.interval_days = days;
        card.stage = reps + 1;
        card.status = "pending";
      } else {
        const stage = restart ? 1 : card.stage;
        card.stage = remembered ? Math.min(stage + 1, steps.length + 1) : 1;
        card.status = card.stage > steps.length ? "done" : "pending";
        days = steps[card.stage - 1];
        card.sm2_repetitions = card.interval_days = 0;
        card.ease_factor = 2.5;
      }
      card.schedule_mode = schedule_mode;
      if (days) card.next_review_at = new Date(Date.now() + days * 86400000).toISOString();
    }
    card.review_count = (card.review_count || 0) + 1;
    card.version = (card.version || 0) + 1;
    card.last_reviewed_at = new Date().toISOString();
    if (state.wrong[id]) {
      state.wrong[id].mastery = card.status === "done" ? "mastered" : "reviewing";
      state.wrong[id].updated_at = card.last_reviewed_at;
    }
    if (!remembered) delete state.mastered[id];
    saveLearning(state);
    return jsonResponse({ ...card, ok: true, suggest_master: remembered && (card.stage >= 4 || card.status === "done") });
  }

  function selectQuiz(questions, params, count) {
    const category = (params.get("category") || "").trim();
    const company = (params.get("company") || "").trim().toLowerCase();
    const mode = params.get("mode") || "weak";
    const pool = questions.filter(q => (!category || q.category === category)
      && (!company || (q.platform || "").toLowerCase().includes(company)));
    const { wrong } = loadLearning();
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

  function submitAnswers(items, requestId, quiz) {
    if (requestId != null && (typeof requestId !== "string" || !requestId || requestId.length > 128)) {
      return jsonResponse({ detail: "请求编号应为 1 至 128 个字符" }, 422);
    }
    const state = loadLearning();
    const { activity, wrong, review, attempts } = state;
    const previous = requestId && attempts.find(a => a.quiz === quiz && a.requestId === requestId);
    if (previous) {
      if (items.length !== previous.results.length || items.some((item, i) =>
        Number(item.question_id) !== previous.results[i].question_id ||
        String(item.user_answer || "") !== previous.results[i].user_answer)) {
        return jsonResponse({ detail: "请求编号已用于其他答案" }, 409);
      }
      const results = previous.results.map(r => ({
        ...r, reference_answer: byIdMap.get(r.question_id)?.reference_answer || "",
      }));
      return jsonResponse(quiz ? { results } : results[0]);
    }
    const nowIso = new Date().toISOString();
    const day = todayStr();
    const stats = activity[day] || { day, answered: 0, correct: 0, wrong: 0 };
    const categories = new Set(state.answeredCategories);
    const { schedule_mode } = reviewSettings();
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
          ...info, stage: 1, schedule_mode, review_count: review[q.id]?.review_count || 0, status: "pending",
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
    const answered = results.some(r => r.is_correct !== null);
    if (answered) {
      activity[day] = stats;
      state.answeredCategories = Array.from(categories);
    }
    if (requestId) {
      // Bound retry history by count and size. Don't duplicate bundled references.
      const receipt = { requestId, quiz, results: results.map(({ reference_answer, ...r }) => r) };
      receipt.size = JSON.stringify(receipt).length;
      attempts.unshift(receipt);
      let size = 0;
      const cut = attempts.findIndex((a, i) => (size += a.size) > 131072 || i >= 64);
      if (cut >= 0) attempts.length = Math.max(1, cut);
    }
    if (answered || requestId) saveLearning(state);
    return jsonResponse(quiz ? { results } : results[0]);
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

  function growthSummary(questions, state) {
    const { today, monday, monthStart, focus, minutes } = studyCalendar();
    const activity = Object.values(state.activity).filter(a => a.day <= today);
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
    const wrongBook = Object.values(state.wrong);
    const practiced = new Set(state.answeredCategories);
    for (const q of wrongBook) practiced.add(q.category);
    const categories = new Set(questions.map(q => q.category).filter(Boolean));
    const categoryCount = Array.from(categories).filter(c => practiced.has(c)).length;
    const reviews = Object.values(state.review).reduce((n, r) => n + (r.review_count || 0), 0);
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
    try {
      return dispatch(matchedPath, init, bundle);
    } catch (err) {
      if (err instanceof StorageError) return jsonResponse({ detail: err.message }, 507);
      throw err;
    }
  }

  function dispatch(matchedPath, init, bundle) {
    let state;
    const learning = () => state || (state = loadLearning());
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
      const { wrong, mastered: masteredMap, activity } = learning();
      const todos = loadJson("todos", []);
      const notes = loadJson("notes", {});
      const dueCount = dueReviews(learning()).length;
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
          submissions: Object.values(activity).reduce((s, a) => s + (a.answered || 0), 0),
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
      const masteredMap = learning().mastered;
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
      const masteredMap = learning().mastered;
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
      const masteredMap = learning().mastered;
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
      saveLearning(learning());
      return jsonResponse({ ok: true, restored, mastered_count: Object.keys(masteredMap).length });
    }
    const mastMatch = pathname.match(/^\/api\/mastered\/(\d+)$/);
    if (mastMatch) {
      const qid = Number(mastMatch[1]);
      const masteredMap = learning().mastered;
      if (method === "POST") {
        if (!byIdMap.get(qid)) return jsonResponse({ detail: "题目不存在" }, 404);
        if (!masteredMap[qid]) masteredMap[qid] = nowIso;
        saveLearning(learning());
        return jsonResponse({ ok: true, question_id: qid, mastered: true, mastered_at: masteredMap[qid], mastered_count: Object.keys(masteredMap).length });
      }
      if (method === "DELETE") {
        delete masteredMap[qid];
        saveLearning(learning());
        return jsonResponse({ ok: true, question_id: qid, mastered: false, mastered_count: Object.keys(masteredMap).length });
      }
    }

    // 3. Questions list / detail / random
    if (pathname === "/api/questions" && method === "GET") {
      const { mastered: masteredMap, wrong: wrongMap } = learning();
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
      const masteredMap = learning().mastered;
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
      const masteredMap = learning().mastered;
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
        const item = { id: nextRecordId(allNotes[qid] || []), question_id: Number(qid), content, created_at: nowIso, updated_at: nowIso };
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
      const index = allNotes[qid]?.findIndex(n => n.id === nid) ?? -1;
      if (index < 0) return jsonResponse({ detail: "笔记不存在" }, 404);
      allNotes[qid].splice(index, 1);
      saveJson("notes", allNotes);
      return jsonResponse({ ok: true });
    }

    // 7. Wrong book & Review
    if (pathname === "/api/wrong-book" && method === "GET") {
      const wrong = Object.values(learning().wrong);
      const cat = (params.get("category") || "").trim().toLowerCase();
      const only = params.get("only_reviewing") === "true";
      const filtered = wrong.filter((w) => {
        if (cat && String(w.category || "").toLowerCase() !== cat) return false;
        if (only && w.mastery === "mastered") return false;
        return true;
      }).sort((a, b) => b.wrong_count - a.wrong_count);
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
      const { wrong, review } = learning();
      const id = wbMaster[1];
      if (!wrong[id]) return jsonResponse({ detail: "错题不存在" }, 404);
      wrong[id].mastery = "mastered";
      wrong[id].updated_at = nowIso;
      const card = review[id];
      if (card) {
        card.status = "done";
        if (card.schedule_mode !== "sm2") card.stage = reviewSettings().steps.length + 1;
        card.version = (card.version || 0) + 1;
      }
      saveLearning(learning());
      return jsonResponse({ ok: true, status: "mastered" });
    }
    if (pathname === "/api/review/due" && method === "GET") {
      const limit = Math.max(0, parseInt(params.get("limit") || "0", 10) || 0);
      const rev = dueReviews(learning())
        .sort((a, b) => (a.stage || 0) - (b.stage || 0) || Date.parse(a.next_review_at) - Date.parse(b.next_review_at));
      const totalDue = rev.length;
      const sliced = limit > 0 ? rev.slice(0, limit) : rev;
      const active_schedule_mode = reviewSettings().schedule_mode;
      const resp = jsonResponse(sliced.map(r => ({
        ...r, active_schedule_mode, wrong_count: reviewWrongCount(learning(), r),
      })));
      if (resp.headers && typeof resp.headers.set === "function") {
        resp.headers.set("X-Review-Total-Due", String(totalDue));
      }
      return resp;
    }
    const revPost = pathname.match(/^\/api\/review\/(\d+)$/);
    if (revPost && method === "POST") {
      return reviewCard(learning(), revPost[1], parseBody(init));
    }

    // 8. Activity & Growth
    if (pathname === "/api/activity" && method === "GET") {
      return jsonResponse(Object.values(learning().activity));
    }
    if (pathname === "/api/growth/summary" && method === "GET") {
      return jsonResponse(growthSummary(bundle.questions, learning()));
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
      const todos = loadJson("todos", []);
      if (method === "GET") {
        const category = (params.get("category") || "").trim();
        const done = params.has("done") ? ["true", "1"].includes(params.get("done")) : null;
        return jsonResponse(todos.filter(t => !t.deleted && (!category || t.category === category)
          && (done === null || t.done === done)));
      }
      if (method === "POST") {
        const body = parseBody(init);
        const title = String(body.title || "").trim();
        if (!title) return jsonResponse({ detail: "待办标题不能为空" }, 422);
        const item = {
          id: nextRecordId(todos),
          title,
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
      const todos = loadJson("todos", []);
      const item = todos.find(t => t.id === tid && !t.deleted);
      if (!item) return jsonResponse({ detail: "待办不存在" }, 404);
      if (method === "PUT") {
        const body = parseBody(init);
        for (const key of ["title", "note", "category", "priority", "due_date", "done"]) {
          if (body[key] != null) item[key] = body[key];
        }
        item.title = String(item.title).trim();
        if (!item.title) return jsonResponse({ detail: "待办标题不能为空" }, 422);
        if (body.done != null) item.done_at = item.done ? nowIso : "";
        saveJson("todos", todos);
        return jsonResponse(item);
      }
      if (method === "DELETE") {
        item.deleted = true;
        saveJson("todos", todos);
        return jsonResponse({ ok: true });
      }
    }
    if (pathname === "/api/todo/categories" && method === "GET") {
      const todos = loadJson("todos", []).filter((t) => !t.deleted);
      const map = Object.create(null);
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
          wrong_book: Object.keys(learning().wrong).length,
          review_due: dueReviews(learning()).length,
          answered_today: (learning().activity[todayStr()] || {}).answered || 0,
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
        const s = { ...defaultSettings, ...loadJson("settings", {}), ...parseBody(init) };
        const steps = parseSteps(s.ebbinghaus_steps);
        if (!steps || !["ebbinghaus", "sm2"].includes(s.schedule_mode)) {
          return jsonResponse({ detail: "复习模式无效或复习间隔不是严格递增的正整数" }, 422);
        }
        s.ebbinghaus_steps = steps.join(",");
        saveJson("settings", s);
        return jsonResponse(s);
      }
      return jsonResponse({ ...defaultSettings, ...loadJson("settings", {}) });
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
