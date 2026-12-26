// 面试八股文 · 移动端内置离线题库引擎
// 仅在移动端（Capacitor）无法连接后端服务时自动接管 /api/* 请求，
// 提供 3,494 道内置题库的完整离线浏览、搜索、背题、刷题、错题本、复习、笔记、番茄待办与热力图能力；
// 一旦连上电脑或云端服务器，自动切回在线实时同步模式。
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

  function todayStr() {
    const d = new Date();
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
    const tagStr = (params.get("tags") || "").trim();
    const reqTags = tagStr
      ? tagStr.split(",").map((t) => t.trim().toLowerCase()).filter(Boolean)
      : [];

    return questions.filter((q) => {
      if (cat && q.category !== cat) return false;
      if (diff > 0) {
        if (diff === 1 && q.difficulty > 2) return false;
        if (diff === 2 && q.difficulty !== 3) return false;
        if (diff === 3 && q.difficulty < 4) return false;
      }
      if (reqTags.length) {
        const qTags = String(q.tags || "").split(",").map((t) => t.trim().toLowerCase());
        for (const rt of reqTags) {
          if (!qTags.includes(rt)) return false;
        }
      }
      if (kw) {
        const hay = (q.question_text + " " + q.category + " " + q.tags + " " + q.keywords).toLowerCase();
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
      const review = loadJson("review", {});
      const todos = loadJson("todos", []);
      const notes = loadJson("notes", {});
      const masteredMap = loadJson("mastered", {});
      const nowMs = Date.now();
      const dueCount = Object.values(review).filter((r) => r.status === "pending" && Date.parse(r.next_review_at) <= nowMs).length;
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
      const q = byIdMap.get(Number(body.question_id));
      if (!q) return jsonResponse({ detail: "题目不存在" }, 404);
      const ua = String(body.user_answer || "").trim();
      // Simple keyword overlap heuristic for offline mode
      const kws = String(q.keywords || "").split(/[,，、\s]+/).map((s) => s.trim().toLowerCase()).filter((s) => s.length >= 2);
      const uaLow = ua.toLowerCase();
      const hits = kws.filter((k) => uaLow.includes(k)).length;
      const isCorrect = ua.length >= 25 && (kws.length === 0 || hits >= Math.max(1, Math.ceil(kws.length * 0.35)));
      const day = todayStr();
      const act = loadJson("activity", {});
      if (!act[day]) act[day] = { day, answered: 0, correct: 0, wrong: 0 };
      act[day].answered += 1;
      if (isCorrect) act[day].correct += 1;
      else act[day].wrong += 1;
      saveJson("activity", act);

      if (!isCorrect) {
        const wrong = loadJson("wrong", {});
        const prev = wrong[q.id];
        wrong[q.id] = {
          question_id: q.id,
          question_text: q.question_text,
          category: q.category,
          first_wrong_at: prev ? prev.first_wrong_at : nowIso,
          wrong_count: prev ? prev.wrong_count + 1 : 1,
          last_user_answer: ua,
          error_reason: "离线自测未完整覆盖要点",
          mastery: "reviewing",
          updated_at: nowIso,
        };
        saveJson("wrong", wrong);

        const rev = loadJson("review", {});
        rev[q.id] = {
          question_id: q.id,
          question_text: q.question_text,
          category: q.category,
          stage: 0,
          review_count: 0,
          wrong_count: wrong[q.id].wrong_count,
          status: "pending",
          version: (rev[q.id]?.version || 0) + 1,
          next_review_at: nowIso,
        };
        saveJson("review", rev);
      }

      return jsonResponse({
        submission_id: Date.now(),
        question_id: q.id,
        is_correct: isCorrect,
        judge_by: "offline",
        source: "offline",
        explanation: isCorrect
          ? "离线模式：已覆盖核心关键词。建议对照下方完整参考解析复核细节。"
          : "离线模式：回答偏简略或未命中核心关键词，已加入本地错题本与待复习，请对照下方参考解析巩固。",
        reference_answer: q.reference_answer,
      });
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
      const nowMs = Date.now();
      const limit = Math.max(0, parseInt(params.get("limit") || "0", 10) || 0);
      const rev = Object.values(loadJson("review", {}))
        .filter((r) => r.status === "pending" && Date.parse(r.next_review_at) <= nowMs)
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
        if (body.remembered) {
          item.stage = (item.stage || 0) + 1;
          item.review_count = (item.review_count || 0) + 1;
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
      const act = Object.values(loadJson("activity", {}));
      const totalAns = act.reduce((s, a) => s + (a.answered || 0), 0);
      const totalCor = act.reduce((s, a) => s + (a.correct || 0), 0);
      const focus = loadJson("focus", []);
      const totalFocus = focus.reduce((s, f) => s + (f.minutes || 0), 0);
      const goal = loadJson("goal", { target: 100 });
      return jsonResponse({
        streak: totalAns > 0 ? 1 : 0,
        longest_streak: totalAns > 0 ? 1 : 0,
        total_answered: totalAns,
        total_focus_minutes: totalFocus,
        month_answered: totalAns,
        month_goal: goal.target || 100,
        week: { answered: totalAns, accuracy: totalAns ? Math.round((totalCor * 100) / totalAns) : 0, focus_minutes: totalFocus },
        month: { answered: totalAns, accuracy: totalAns ? Math.round((totalCor * 100) / totalAns) : 0, focus_minutes: totalFocus },
        badges: [],
      });
    }
    if (pathname === "/api/growth/goal") {
      if (method === "PUT") {
        const body = parseBody(init);
        const target = Math.max(1, parseInt(body.target || "100", 10) || 100);
        saveJson("goal", { target });
        return jsonResponse({ target });
      }
      return jsonResponse(loadJson("goal", { target: 100 }));
    }

    // 9. Smart Quiz
    if (pathname === "/api/quiz/generate" && method === "GET") {
      const count = Math.min(50, Math.max(1, parseInt(params.get("count") || "10", 10) || 10));
      const cat = (params.get("category") || "").trim();
      const pool = cat ? bundle.questions.filter((q) => q.category === cat) : bundle.questions;
      const shuffled = pool.slice().sort(() => Math.random() - 0.5).slice(0, count);
      return jsonResponse({ count: shuffled.length, items: shuffled });
    }
    if (pathname === "/api/quiz/submit" && method === "POST") {
      const body = parseBody(init);
      const items = Array.isArray(body.items) ? body.items : [];
      const results = items.map((it) => {
        const q = byIdMap.get(Number(it.question_id)) || {};
        const ok = String(it.user_answer || "").trim().length >= 20;
        return {
          question_id: it.question_id,
          question_text: q.question_text || "",
          is_correct: ok,
          explanation: ok ? "离线模式自测通过，建议核对参考解析。" : "回答偏简略，请对照参考解析复盘。",
          reference_answer: q.reference_answer || "",
        };
      });
      const correct = results.filter((r) => r.is_correct).length;
      return jsonResponse({ total: results.length, correct, score: results.length ? Math.round((correct * 100) / results.length) : 0, results });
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
      const item = { id: Date.now(), day: todayStr(), kind: body.kind || "focus", minutes: Number(body.minutes) || 25, completed: true };
      focus.push(item);
      saveJson("focus", focus);
      return jsonResponse(item);
    }
    if (pathname === "/api/pomodoro/stats" && method === "GET") {
      const focus = loadJson("focus", []).filter((f) => f.kind === "focus");
      const td = todayStr();
      const todayRows = focus.filter((f) => f.day === td);
      const todayMins = todayRows.reduce((s, f) => s + f.minutes, 0);
      const totalMins = focus.reduce((s, f) => s + f.minutes, 0);
      return jsonResponse({
        today: { minutes: todayMins, count: todayRows.length },
        week: { minutes: totalMins },
        month: { minutes: totalMins },
        heatmap: [],
        week_overview: [0, 0, 0, 0, 0, 0, 0].map(() => ({ minutes: 0 })),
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
          review_due: 0,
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
