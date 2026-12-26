"use strict";

// Run with node scripts/verify_offline.cjs. All data lives in the test VM.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const engine = readFileSync(path.join(__dirname, "../frontend/offline-engine.js"), "utf8");
const bridge = readFileSync(path.join(__dirname, "../frontend/mobile-bridge.js"), "utf8");
const questions = [1, 2, 3, 4, 5].map(id => ({
  id, difficulty: id, category: id <= 3 ? "Go" : "SQL", platform: id === 1 ? "Acme" : "Beta",
  tags: "", question_text: "Question " + id, reference_answer: "Reference " + id, keywords: "test",
}));

function fixture() {
  const storage = new Map();
  let time;
  function date(day) { time = Date.parse(day + "T12:00:00"); }
  date("2026-03-03"); // Tuesday
  class Clock extends Date {
    constructor(...args) { super(...(args.length ? args : [time])); }
    static now() { return time; }
  }
  function boot() {
    const context = {
      Date: Clock, Response, URLSearchParams,
      localStorage: {
        getItem: key => storage.get(key) ?? null,
        setItem: (key, value) => storage.set(key, value),
        removeItem: key => storage.delete(key),
      },
      fetch: async url => {
        assert.equal(url, "./offline-bank.json");
        return Response.json({ questions, categories: [{ name: "Go" }, { name: "SQL" }] });
      },
    };
    vm.runInNewContext(engine, context);
    return async (url, body, method = body ? "POST" : "GET", expected = 200) => {
      const res = await context.InterviewOffline.handle("/api/" + url, { method, body: JSON.stringify(body) });
      assert.equal(res.status, expected, url);
      return res.json();
    };
  }
  return { api: boot(), date, boot, storage };
}

test("interleaved retries survive restart and reject reuse with a different answer", async () => {
  const { api, boot, date } = fixture();
  const first = { question_id: 1, user_answer: "short", request_id: "a" };
  const quiz = { items: [first], request_id: "a" };
  const a = await api("answer", first);
  const b = await api("quiz/submit", quiz);
  await api("answer", { ...first, request_id: "b" });
  await api("quiz/submit", { ...quiz, request_id: "b" });
  date("2026-03-04");
  const after = boot();
  assert.deepEqual(await after("answer", { request_id: "a", ...first }), a);
  assert.deepEqual(await after("quiz/submit", quiz), b);
  await after("answer", { ...first, user_answer: "changed" }, "POST", 409);
  assert.equal((await after("growth/summary")).total_submissions, 4);
  assert.equal((await after("wrong-book"))[0].wrong_count, 4);
});

test("failed local writes never acknowledge or partially count a submission", async () => {
  const { api, storage, boot } = fixture();
  const answer = { question_id: 1, user_answer: "short", request_id: "a" };
  storage.set("im_offline_v1_activity", JSON.stringify({
    "2026-03-01": { day: "2026-03-01", answered: 7, correct: 7, wrong: 0 },
  }));
  storage.set = () => { throw new Error("quota exceeded"); };
  await api("answer", answer, "POST", 507);
  await api("questions/1/notes", { content: "important" }, "POST", 507);
  assert.equal((await api("growth/summary")).total_submissions, 7);
  assert.deepEqual(await api("wrong-book"), []);
  delete storage.set;
  await api("answer", answer);
  assert.equal((await boot()("growth/summary")).total_submissions, 8);
  assert.equal((await api("wrong-book"))[0].wrong_count, 1);
});

test("stale feedback cannot advance or reopen a card, completion updates the wrong book", async () => {
  const { api, date } = fixture();
  await api("settings", { ebbinghaus_steps: "1,3" });
  await api("answer", { question_id: 1, user_answer: "short" });
  const [card] = await api("review/due");
  const expected = { remembered: true, expected_version: card.version, expected_stage: card.stage };
  const result = await api("review/1", expected);
  await api("review/1", expected, "POST", 409);
  await api("review/2", { remembered: true }, "POST", 404);
  date("2026-03-05");
  assert.deepEqual(await api("review/due"), []);
  date("2026-03-06");
  const [next] = await api("review/due");
  assert.equal(next.review_count, 1);
  assert.equal(next.version, result.version);
  await api("review/1", { remembered: true, expected_version: next.version });
  assert.deepEqual(await api("wrong-book?only_reviewing=true"), []);
  await api("answer", { question_id: 1, user_answer: "short" });
  const [again] = await api("review/due");
  await api("wrong-book/1/master", {});
  await api("review/1", { remembered: false, expected_version: again.version }, "POST", 409);
  assert.deepEqual(await api("review/due"), []);
  assert.equal((await api("growth/summary")).badges.find(b => b.id === "reviewer").progress, 2);
});

test("another wrong answer invalidates feedback even when the expected version matches", async () => {
  const { api, boot } = fixture();
  await api("answer", { question_id: 1, user_answer: "first" });
  const [old] = await api("review/due");
  assert.equal(old.wrong_count, 1);
  await api("answer", { question_id: 1, user_answer: "second" });
  const after = boot();
  const [current] = await after("review/due");
  assert.equal(current.wrong_count, 2);
  const feedback = { remembered: true, expected_version: current.version };
  await after("review/1", { ...feedback, expected_wrong_count: old.wrong_count }, "POST", 409);
  assert.deepEqual(await after("review/due"), [current]);
  const saved = await after("review/1", { ...feedback, expected_wrong_count: current.wrong_count });
  assert.equal(saved.review_count, 1);
});

test("changing review mode invalidates displayed cards and SM-2 uses its own intervals", async () => {
  const { api, date } = fixture();
  await api("answer", { question_id: 1, user_answer: "short" });
  const [card] = await api("review/due");
  await api("settings", { schedule_mode: "sm2" });
  await api("review/1", { remembered: true, expected_schedule_mode: card.active_schedule_mode }, "POST", 409);
  const first = await api("review/1", { remembered: true });
  assert.equal(first.interval_days, 1);
  date("2026-03-04");
  const second = await api("review/1", { remembered: true });
  assert.equal(second.interval_days, 6);
  date("2026-03-10");
  await api("mastered/1", {});
  const reset = await api("review/1", { remembered: false });
  assert.equal(reset.sm2_repetitions, 0);
  assert.equal((await api("mastered")).total, 0);
});

test("bank and memorize distinguish difficulty levels from exact difficulty", async () => {
  const { api } = fixture();
  for (const [query, ids] of [["level=1", [1, 2]], ["level=2", [3]], ["level=3", [4, 5]],
                              ["difficulty=2", [2]], ["level=2&difficulty=2", []]]) {
    assert.deepEqual((await api("questions?" + query)).items.map(q => q.id), ids, query);
  }
});

test("quiz selection and review match the browser contract", async () => {
  const { api } = fixture();
  const picked = await api("quiz/generate?category=Go&company=acme&count=5");
  assert.ok(Array.isArray(picked));
  assert.deepEqual(picked.map(q => q.id), [1]);
  assert.ok(!("reference_answer" in picked[0]));
  await api("quiz/generate?category=SQL&company=acme", null, "GET", 404);
  await api("quiz/generate?count=1.5", null, "GET", 422);
  const items = [
    { question_id: 2, user_answer: "short" },
    { question_id: 4, user_answer: "test answer covering the key points" },
    { question_id: 1, user_answer: " " },
    { question_id: 99, user_answer: "missing question" },
  ];
  const payload = { items, request_id: "attempt-1" };
  const out = await api("quiz/submit", payload);
  assert.deepEqual(out.results.map(r => r.is_correct), [false, true, null, null]);
  assert.deepEqual(out.results.map(r => r.user_answer), items.map(i => i.user_answer));
  assert.equal(out.results[2].reference_answer, "Reference 1");
  assert.equal(out.results[3].error_reason, "question_missing");
  assert.deepEqual(await api("quiz/submit", payload), out);
  await api("quiz/submit", { ...payload, items: [items[0]] }, "POST", 409);
  await api("quiz/submit", { items: [items[0], items[0]] }, "POST", 422);
  assert.deepEqual(await api("activity"), [{ day: "2026-03-03", answered: 2, correct: 1, wrong: 1 }]);
  assert.deepEqual((await api("review/due")).map(r => r.question_id), [2]);
  assert.equal((await api("sync/progress")).summary.review_due, 1);
  assert.equal((await api("quiz/generate?mode=weak&count=1"))[0].id, 2);
  const mixed = await api("quiz/generate?mode=mixed&count=4");
  assert.equal(mixed[0].id, 2);
  assert.equal(new Set(mixed.map(q => q.id)).size, 4);
  await api("review/2", { remembered: false });
  const { badges } = await api("growth/summary");
  assert.ok(badges.some(b => b.id === "all_cats" && b.unlocked));
  assert.equal(badges.find(b => b.id === "reviewer").progress, 1);
});

test("growth uses local calendar boundaries, completed sessions, goals and streaks", async () => {
  const { api, date } = fixture();
  const empty = await api("growth/summary");
  assert.equal(empty.goal.current, 0);
  assert.equal(empty.streak, 0);
  assert.equal(empty.badges_unlocked, 0);
  const correct = { question_id: 2, user_answer: "test answer covering the key points" };
  date("2026-02-28");
  await api("answer", correct);
  await api("pomodoro/complete", { minutes: 15, kind: "focus" });
  await api("growth/goal", { target: 9 }, "PUT");
  date("2026-03-01");
  assert.deepEqual(await api("growth/goal"), { month: "2026-03", target: 100 });
  await api("growth/goal", { target: 4 }, "PUT");
  await api("answer", { question_id: 2, user_answer: "short" });
  await api("pomodoro/complete", { minutes: 30, kind: "focus" });
  date("2026-03-02");
  await api("answer", correct);
  await api("pomodoro/complete", { minutes: 25, kind: "focus" });
  await api("pomodoro/complete", { minutes: 5, kind: "break" });
  await api("pomodoro/complete", { minutes: 10, kind: "focus", completed: false });
  await api("pomodoro/complete", { minutes: 0, kind: "focus" }, "POST", 422);
  date("2026-03-03");
  const s = await api("growth/summary");
  assert.equal(s.streak, 3);
  assert.equal(s.longest_streak, 3);
  assert.equal(s.total_submissions, 3);
  assert.equal(s.focus_minutes_total, 70);
  assert.deepEqual(s.goal, { month: "2026-03", current: 2, target: 4, percent: 50 });
  assert.deepEqual(s.report.week, { answered: 1, correct: 1, wrong: 0, accuracy: 100, focus_minutes: 25 });
  assert.deepEqual(s.report.month, { answered: 2, correct: 1, wrong: 1, accuracy: 50, focus_minutes: 55 });
  assert.equal(s.badges_total, s.badges.length);
  assert.equal(s.badges_unlocked, 1);
  const stats = await api("pomodoro/stats");
  assert.equal(stats.week.minutes, 25);
  assert.equal(stats.week_overview[0].minutes, 25);
  assert.equal(stats.month.minutes, 55);
  assert.equal(stats.heatmap.length, 119);
  date("2026-03-04");
  assert.equal((await api("growth/summary")).streak, 0);
});

test("progress remains local across app restarts", async () => {
  const { api, boot } = fixture();
  const payload = { topics: { Go: { qid: 2, idx: 1 } } };
  await api("sync/progress/memorize_topics", { payload }, "PUT");
  const afterRestart = boot();
  assert.deepEqual((await afterRestart("sync/progress")).scopes.memorize_topics.payload, payload);
});

function nativeFixture(fetch, plugins = {}, storage = new Map()) {
  const context = {
    fetch, URL, Headers, Response, Request, URLSearchParams, AbortController, DOMException, setTimeout, clearTimeout,
    Capacitor: { isNativePlatform: () => true, Plugins: plugins },
    localStorage: {
      getItem: key => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key),
    },
  };
  vm.runInNewContext(bridge, context);
  vm.runInNewContext(engine, context);
  return context;
}

test("failed online writes and aborted reads never replay against offline IDs", async () => {
  const ctx = nativeFixture(async (url, init) => {
    if (url === "./offline-bank.json") return Response.json({ questions, categories: [] });
    init?.signal?.throwIfAborted();
    throw new Error("disconnected");
  });
  const post = { method: "POST", body: JSON.stringify({ question_id: 1, user_answer: "short" }) };
  await assert.rejects(ctx.fetch("/api/answer", post), /disconnected/);
  await assert.rejects(ctx.fetch("/api/answer", { ...post, method: "PUT" }), /disconnected/);
  const read = "/api/categories";
  await assert.rejects(ctx.fetch(read, { signal: AbortSignal.abort() }), { name: "AbortError" });
  ctx.InterviewMobile._connected = true;
  await assert.rejects(ctx.fetch(read), /disconnected/);
  assert.equal(ctx.InterviewOffline.isOfflineMode(), false);
  ctx.InterviewMobile._connected = false;
  assert.ok((await ctx.fetch(read)).ok);
  assert.equal(ctx.InterviewOffline.isOfflineMode(), true);
  assert.deepEqual(await (await ctx.fetch("/api/activity")).json(), []);
  const request = new Request(ctx.InterviewMobile.resolveUrl("/api/answer"), post);
  assert.ok((await ctx.fetch(request)).ok);
  assert.equal((await (await ctx.fetch("/api/activity")).json())[0].answered, 1);
});

test("a pending bootstrap read cannot override a successful reconnect", async () => {
  let resolveBundle;
  let onLoad;
  const loading = new Promise(resolve => { onLoad = resolve; });
  const ctx = nativeFixture(async url => {
    if (url !== "./offline-bank.json") throw new Error("disconnected");
    onLoad();
    return new Promise(resolve => { resolveBundle = resolve; });
  });
  const read = ctx.fetch("/api/categories");
  await loading;
  ctx.InterviewMobile._connected = true;
  resolveBundle(Response.json({ questions, categories: [] }));
  await assert.rejects(read, /disconnected/);
  assert.equal(ctx.InterviewOffline.isOfflineMode(), false);
});

test("connection probes isolate server credentials and reject an unrelated 200 response", async () => {
  const calls = [];
  const ctx = nativeFixture(async (url, init) => {
    calls.push({ url, init });
    if (url.endsWith("/login")) return Response.json({ ok: true, token: "new" });
    if (url.includes("unrelated")) return Response.json({ ok: true });
    return Response.json({ ok: true, service: "interview-memory" });
  });
  const client = ctx.InterviewMobile;
  await client.ready;
  client.setServerUrl("https://old.example");
  client.setAuthToken("old");
  const candidate = "https://next.example";
  await client.checkHealth(candidate);
  assert.equal(calls.at(-1).init.headers.Authorization, undefined);
  const login = await client.login(candidate, "u", "p", { persist: false, deviceName: "new phone" });
  assert.equal(JSON.parse(calls.at(-1).init.body).device_name, "new phone");
  await client.checkHealth(candidate, login.token);
  assert.equal(calls.at(-1).init.headers.Authorization, "Bearer new");
  await assert.rejects(client.pingServer("https://unrelated.example"));
  await assert.rejects(client.checkHealth("https://unrelated.example"));
  assert.equal(client.getAuthToken(), "old");
  assert.equal(client.getServerUrl(), "https://old.example");
});

test("native preferences are restored before initial requests without undoing an explicit clear", async () => {
  const calls = [];
  const ctx = nativeFixture(async (url, init) => {
    calls.push({ url, init });
    return Response.json([]);
  }, {
    Preferences: {
      get: async ({ key }) => ({ value: { im_server_url: "https://server.example", im_auth_token: "expired" }[key] }),
    },
  });
  const first = ctx.fetch("/api/categories");
  await Promise.resolve();
  ctx.InterviewMobile.clearAuthToken();
  await first;
  assert.equal(calls[0].url, "https://server.example/api/categories");
  assert.equal(calls[0].init.headers.has("Authorization"), false);
  assert.equal(ctx.InterviewMobile.getAuthToken(), "");
});

test("desktop tabs share renewed credentials and block stale writes after a server switch", async () => {
  const storage = new Map();
  const sent = [];
  let release;
  function tab() {
    const events = {};
    const context = {
      URL, Headers, Request, Response, AbortController, setTimeout, clearTimeout,
      localStorage: {
        getItem: key => storage.get(key) ?? null,
        setItem: (key, value) => storage.set(key, value),
        removeItem: key => storage.delete(key),
      },
      addEventListener: (name, handler) => { events[name] = handler; },
      fetch: async (url, init) => {
        sent.push([url, new Headers(init.headers).get("Authorization")]);
        if (url.endsWith("/memorize")) await new Promise(resolve => { release = resolve; });
        return Response.json({});
      },
    };
    context.window = context;
    vm.runInNewContext(bridge, context);
    return { client: context.InterviewMobile, fetch: context.fetch, events };
  }
  const first = tab();
  first.client.saveConnection("https://old.example", "one");
  const second = tab();
  await Promise.all([first.client.ready, second.client.ready]);
  second.client.setAuthToken("two");
  first.events.storage?.({ key: "im_connection_v2" });
  assert.equal(first.client.getAuthToken(), "two");
  await first.fetch("/api/answer", { method: "POST" });
  const active = first.client.saveSyncProgress("memorize", { qid: 1 });
  const queued = assert.rejects(first.client.saveSyncProgress("memorize", { qid: 2 }), /刷新/);
  second.client.saveConnection("https://new.example", "three");
  // A click can race the browser's asynchronous storage event.
  await assert.rejects(first.fetch("/api/answer", { method: "POST" }), /刷新/);
  first.events.storage({ key: "im_connection_v2" });
  release();
  await Promise.all([active, queued]);
  await assert.rejects(first.client.saveSyncProgress("memorize_topics", {}), /刷新/);
  assert.throws(() => first.client.setAuthToken("obsolete"), /刷新/);
  await tab().fetch("/api/answer", { method: "POST" });
  assert.deepEqual(sent, [
    ["https://old.example/api/answer", "Bearer two"],
    ["https://old.example/api/sync/progress/memorize", "Bearer two"],
    ["https://new.example/api/answer", "Bearer three"],
  ]);
});

test("connection changes are atomic on quota failure, including across native restarts", async () => {
  const local = new Map([["im_server_url", "https://a.example"], ["im_auth_token", "short"]]);
  const preferences = new Map(local);
  const calls = [];
  const boot = async () => {
    const ctx = nativeFixture(async (url, init) => {
      calls.push([url, init.headers.get("Authorization")]);
      return Response.json({});
    }, { Preferences: {
      get: async ({key}) => ({value: preferences.get(key)}),
      set: async ({key, value}) => preferences.set(key, value),
      remove: async ({key}) => preferences.delete(key),
    } }, local);
    await ctx.InterviewMobile.ready;
    return ctx;
  };
  const first = await boot();
  assert.equal(local.has("im_auth_token"), false);
  assert.deepEqual(JSON.parse(local.get("im_connection_v2")), {serverUrl: "https://a.example", authToken: "short"});
  const capacity = local.get("im_connection_v2").length;
  local.set = (key, value) => {
    if (value.length > capacity) throw new DOMException("quota exceeded", "QuotaExceededError");
    Map.prototype.set.call(local, key, value);
  };
  assert.throws(() => first.InterviewMobile.saveConnection("https://b.example", "a-longer-token"), /存储空间/);
  await first.fetch("/api/settings");
  const afterFailure = await boot();
  await afterFailure.fetch("/api/settings");
  assert.deepEqual(calls, Array(2).fill(["https://a.example/api/settings", "Bearer short"]));
  assert.equal(preferences.get("im_connection_v2"), local.get("im_connection_v2"));
  delete local.set;
  afterFailure.InterviewMobile.saveConnection("https://b.example", "a-longer-token");
  const success = await boot();
  await success.fetch("/api/settings");
  assert.deepEqual(calls.at(-1), ["https://b.example/api/settings", "Bearer a-longer-token"]);
  success.InterviewMobile.setServerUrl("https://third.example");
  assert.equal(success.InterviewMobile.getAuthToken(), "");
});

test("legacy migration never assembles a server and token from different sources", async () => {
  const local = new Map([["im_server_url", "https://new.example"], ["im_auth_token", "old"]]);
  const backup = {im_server_url: "https://new.example", im_auth_token: "new"};
  const boot = async () => {
    const ctx = nativeFixture(async () => Response.json({}), {
      Preferences: {get: async ({key}) => ({value: backup[key]})},
    }, local);
    await ctx.InterviewMobile.ready;
    return ctx.InterviewMobile;
  };
  local.set = () => { throw new DOMException("full", "QuotaExceededError"); };
  const first = await boot();
  assert.equal(first.getServerUrl(), "https://new.example");
  assert.equal(first.getAuthToken(), "");
  assert.equal(local.get("im_auth_token"), "old", "failed migration leaves old keys intact");
  delete local.set;
  assert.equal((await boot()).getAuthToken(), "");
  assert.equal(local.has("im_auth_token"), false);
  assert.equal((await boot()).getAuthToken(), "");
});

test("native backup errors retain the last pair and cannot reorder subsequent switches", async () => {
  const prefs = new Map([["im_server_url", "https://old.example"], ["im_auth_token", "old"]]);
  let resume;
  const ctx = nativeFixture(async () => Response.json({}), {Preferences: {
    get: async ({key}) => ({value: prefs.get(key)}),
    set: async ({key, value}) => {
      const {authToken} = JSON.parse(value);
      if (authToken === "old") throw new Error("native storage unavailable");
      if (authToken === "first") await new Promise(resolve => { resume = resolve; });
      prefs.set(key, value);
    },
    remove: async ({key}) => prefs.delete(key),
  }});
  const client = ctx.InterviewMobile;
  await client.ready;
  assert.equal(prefs.get("im_auth_token"), "old");
  client.saveConnection("https://first.example", "first");
  client.saveConnection("https://second.example", "second");
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(prefs.has("im_connection_v2"), false);
  resume();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(JSON.parse(prefs.get("im_connection_v2")), {serverUrl: "https://second.example", authToken: "second"});
  assert.equal(prefs.has("im_auth_token"), false);
});

test("progress writes preserve order, skip obsolete cursors and stop at a credentials change", async () => {
  const sent = [];
  let finish;
  const ctx = nativeFixture(async (url, init) => {
    const { qid } = JSON.parse(init.body).payload;
    sent.push(qid);
    if (qid === 1 || qid === 5) await new Promise(resolve => { finish = resolve; });
    return Response.json({ scope_key: url.split("/").pop(), payload: { qid } });
  });
  const client = ctx.InterviewMobile;
  const save = qid => client.saveSyncProgress("memorize", { qid });
  const first = save(1);
  const stale = assert.rejects(save(2), /更新的学习进度/);
  const latest = save(3);
  await client.saveSyncProgress("other", { qid: 4 });
  assert.deepEqual(sent, [1, 4]);
  finish();
  await Promise.all([first, stale, latest]);
  assert.deepEqual(sent, [1, 4, 3]);
  const pending = save(5);
  const canceled = assert.rejects(save(6), /连接已切换/);
  client.setAuthToken("new");
  finish();
  await Promise.all([pending, canceled]);
  await save(7);
  assert.deepEqual(sent, [1, 4, 3, 5, 7]);
});

test("notes and todos created in one clock tick can be edited or removed independently", async () => {
  const { api, boot } = fixture();
  const note = await api("questions/2/notes", { content: "first" });
  await api("questions/2/notes", { content: "second" });
  await api("questions/2/notes/" + note.id, null, "DELETE");
  assert.deepEqual((await api("questions/2/notes")).map(n => n.content), ["second"]);
  const first = await api("todos", { title: "first", category: "A" });
  const second = await boot()("todos", { title: "second", category: "B" });
  await api("todos/" + first.id, { done: true, id: second.id }, "PUT");
  assert.deepEqual((await api("todos?category=A&done=true")).map(t => t.id), [first.id]);
  assert.deepEqual((await api("todos?done=false")).map(t => t.id), [second.id]);
  await api("todos/" + first.id, null, "DELETE");
  await api("todos/" + first.id, { done: false }, "PUT", 404);
  assert.equal((await api("todos")).length, 1);
});

test("legacy stages and mastery survive a failed migration followed by a restart", async () => {
  const { api, storage, boot } = fixture();
  storage.set("im_offline_v1_review", JSON.stringify({
    1: { question_id: 1, stage: 2, status: "pending", version: 3, review_count: 4, next_review_at: "2026-01-01" },
  }));
  storage.set("im_offline_v1_mastered", JSON.stringify({ 2: "2026-01-01" }));
  storage.set = () => { throw new Error("quota exceeded"); };
  await api("mastered/3", {}, "POST", 507);
  delete storage.set;
  const retry = boot();
  assert.equal((await retry("review/due"))[0].stage, 3);
  await retry("mastered/3", {});
  const after = boot();
  assert.equal((await after("review/due"))[0].stage, 3);
  assert.deepEqual((await after("mastered")).ids.sort(), [2, 3]);
});

test("migration needs space only for the changed records when a second full copy cannot fit", async () => {
  const { api, storage, boot } = fixture();
  const old = JSON.stringify({
    1: { question_id: 1, wrong_count: 2, last_user_answer: "x".repeat(12000), mastery: "reviewing" },
  });
  storage.set("im_offline_v1_wrong", old);
  storage.set("im_offline_v1_mastered", JSON.stringify({ 1: "2026-03-01", 2: "2026-03-02" }));
  storage.set = function (key, val) {
    const used = Array.from(this.values()).reduce((sum, value) => sum + value.length, 0);
    if (used + val.length - (this.get(key)?.length || 0) > 16000) {
      throw new DOMException("quota exceeded", "QuotaExceededError");
    }
    return Map.prototype.set.call(this, key, val);
  };
  const payload = { user_answer: "bad", question_id: 2, request_id: "near-limit" };
  const outcome = await api("answer", payload);
  await api("mastered/1", null, "DELETE");
  const after = boot();
  assert.deepEqual(await after("answer", payload), outcome);
  assert.equal((await after("growth/summary")).total_submissions, 1);
  assert.deepEqual((await after("mastered")).ids, [2]);
  assert.deepEqual((await after("wrong-book")).map(row => row.wrong_count), [2, 1]);
  assert.equal(storage.get("im_offline_v1_wrong"), old);
});

test("midnight reminder keeps hour zero", async () => {
  let scheduled;
  const ctx = nativeFixture(async () => {}, {
    LocalNotifications: { schedule: async data => { scheduled = data.notifications[0]; } },
  });
  await ctx.InterviewMobile.scheduleDailyReminder(true, "00:15");
  assert.equal(scheduled.schedule.on.hour, 0);
  assert.equal(scheduled.schedule.on.minute, 15);
});
