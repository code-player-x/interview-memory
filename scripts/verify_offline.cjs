"use strict";

// Run with node scripts/verify_offline.cjs. All data lives in the test VM.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const engine = readFileSync(path.join(__dirname, "../frontend/offline-engine.js"), "utf8");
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
  return { api: boot(), date, boot };
}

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
