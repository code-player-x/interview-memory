// Isolated behavior checks. No server, database, browser dependencies, or network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../frontend/app.js'), 'utf8');
const elements = new Map();
function element() {
  const classes = new Set();
  return {
    innerHTML: '', textContent: '', value: '', disabled: false, style: {}, dataset: {},
    classList: {
      add: name => classes.add(name), remove: name => classes.delete(name),
      toggle(name, forced = !classes.has(name)) { if (forced) classes.add(name); else classes.delete(name); },
      contains: name => classes.has(name),
    },
    querySelectorAll: () => [], appendChild() {}, append() {}, setAttribute() {}, focus() {},
    click() {}, remove() {},
    addEventListener(type, callback) { this["on" + type] = callback; },
  };
}
const sandbox = {
  document: {
    body: element(),
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, element());
      return elements.get(id);
    },
    querySelector: () => element(), querySelectorAll: () => [], createElement: element,
  },
  URL: {
    createObjectURL: () => 'blob:mock',
    revokeObjectURL() {},
  },
  setInterval: () => 1, clearInterval() {}, setTimeout() {}, clearTimeout() {},
  alert() {}, confirm: () => true, Date, console, AbortController,
  crypto: require('node:crypto').webcrypto,
  fetch: () => { throw new Error('Unexpected network access'); },
};
vm.createContext(sandbox);
// Exclude DOM event wiring/startup, but execute the production function definitions.
const pomStart = source.indexOf('const pom = {');
const pomEnd = source.indexOf('if (document.readyState === "loading")');
const syncStart = source.indexOf('const syncUiState = {');
const syncEnd = source.lastIndexOf('if (document.readyState === "loading")');
vm.runInContext(source.slice(0, source.indexOf('// 手动添加题目')) + source.slice(pomStart, pomEnd)
  + source.slice(syncStart, syncEnd), sandbox);
const run = code => vm.runInContext(code, sandbox);

async function check() {
  const rendered = run(`renderMarkdown('![diagram](/data/images/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.png) [docs](https://example.com?a=1&b=2) **缓存**', ['缓存', 'class', 'https'])`);
  assert.match(rendered, /src='\/data\/images\/a{32}\.png'/);
  assert.match(rendered, /href='https:\/\/example.com\?a=1&amp;b=2'/);
  assert.match(rendered, /<strong><mark class='kw'>缓存<\/mark><\/strong>/);
  assert.doesNotMatch(rendered, /src='[^']*<mark|href='[^']*<mark/);
  const malicious = run('renderInlineMarkdown("![` onerror=alert(1)`](https://example.com/x) <script>alert(1)</script>")');
  assert.match(malicious, /alt='` onerror=alert\(1\)`'/);
  assert.doesNotMatch(malicious, /<script>|class='md-code'/);
  assert.match(run(`renderInlineMarkdown('[bad](javascript:alert)')`), /href='#'/);
  assert.match(run(`renderInlineMarkdown('\`**literal**\`')`), /<code class='md-code'>\*\*literal\*\*<\/code>/);
  sandbox.codeAnswer = '```html\n<script>alert("x")</script>\n```';
  const code = run('renderMarkdown(codeAnswer, ["script"])');
  assert.match(code, /<pre class='md-pre'>/);
  assert.match(code, /&lt;script&gt;/);
  assert.doesNotMatch(code, /<script>|<mark/);
  sandbox.codeAnswer = '说明\n\n下一段\n```js\n    const a = 1;\n    const b = 2;\n```\n1) 一；2) 二；3) 三';
  const numbered = run('renderMarkdown(codeAnswer, ["0", "L", "K", "F"])');
  assert.equal((numbered.match(/<pre /g) || []).length, 1, 'an explicit fence must not be wrapped again');
  assert.match(numbered, /<p class='md-p'>说明<\/p><p class='md-p'>下一段/);
  assert.match(numbered, /const b = 2;/);
  assert.match(numbered, /<ol class='md-pretty'><li>/);
  assert.match(run("renderInlineMarkdown('[`name`](https://example.com)')"), /<a [^>]*><code class='md-code'>name<\/code><\/a>/);
  sandbox.codeAnswer = '`[literal]()`';
  assert.doesNotMatch(run('renderMarkdown(codeAnswer)'), /md-link-broken/);

  run('pomRenderTimer = () => {}; pomToast = () => {}; pomApplyModeTheme = () => {}; pomBeep = () => {}; pomLoadStats = async () => {}; pomLoadTodos = async () => {};');
  const calls = [];
  sandbox.fetch = async (url, opts) => {
    calls.push({ url, body: JSON.parse(opts.body) });
    return { ok: true, status: 200, json: async () => ({}) };
  };
  await run('pomToggleTodo(7, true)');
  assert.deepEqual(calls.shift(), { url: '/api/todos/7', body: { done: true } });
  assert.equal(run('pom.running'), false, 'toggling a todo must not start the timer');

  for (const mode of ['short', 'long']) {
    run(`pomSetMode('${mode}', false)`);
    await run('pomPhaseDone()');
    assert.equal(calls.shift().body.kind, 'break');
    assert.equal(run('pom.focusDone'), 0, 'manual breaks must not count as focus');
  }
  run('pomSetMode("focus", false); pom.durations.focus = 99;');
  await run('pomPhaseDone()');
  assert.equal(calls.shift().body.minutes, 25, 'record actual configured session duration');
  assert.equal(run('pom.focusDone'), 1);
  run('pomSetMode("focus", false); pomStart(); pom.deadline = Date.now() + 42000; pomTick();');
  assert.ok(run('pom.remaining') <= 42 && run('pom.remaining') >= 41, 'clock must catch up after throttled callbacks');
  run('pomPause()');

  const checkbox = { checked: true, disabled: false };
  sandbox.checkbox = checkbox;
  sandbox.fetch = async () => ({ ok: false, status: 500, json: async () => ({ detail: 'save failed' }) });
  await run('pomToggleTodo(7, true, checkbox)');
  assert.equal(checkbox.checked, false, 'failed writes must restore checkbox state');
  assert.equal(checkbox.disabled, false);

  await run('loadReview()');
  assert.match(elements.get('reviewList').innerHTML, /复习计划加载失败/);
  assert.doesNotMatch(elements.get('reviewList').innerHTML, /没有待复习/);
  await run('loadSettings()');
  assert.equal(elements.get('saveSettings').disabled, true, 'unloaded settings must not be overwritten with defaults');

  let reviewWrites = 0, completeReview;
  sandbox.fetch = () => {
    reviewWrites++;
    return new Promise(resolve => { completeReview = resolve; });
  };
  const firstReview = run('review(5, true)');
  await run('review(5, true)');
  assert.equal(reviewWrites, 1, 'double click must not advance a review twice');
  completeReview({ ok: false, status: 500, json: async () => ({ detail: 'save failed' }) });
  await firstReview;

  const waiting = [];
  sandbox.fetch = () => new Promise(resolve => waiting.push(resolve));
  const oldRequest = run('bank.keyword = "old"; loadBank()');
  const newRequest = run('bank.keyword = "new"; loadBank()');
  waiting[1]({ ok: true, status: 200, json: async () => ({ total: 12, items: [] }) });
  await newRequest;
  waiting[0]({ ok: true, status: 200, json: async () => ({ total: 99, items: [] }) });
  await oldRequest;
  assert.equal(run('bank.total'), 12, 'stale search response must not replace newer results');

  const oldMem = run('mem.category = "old"; memLoadPage()');
  run('memRequestId++; mem.category = "new"; mem.items = []; mem.offset = 0;');
  waiting[2]({ ok: true, status: 200, json: async () => ({ total: 1, items: [{ id: 99 }] }) });
  await oldMem;
  assert.equal(run('mem.items.length'), 0, 'stale memorization response must not mix categories');

  run('mem.items = [{id: 5}]; mem.idx = 1; mem.total = 2; mem.offset = 1;');
  const shrink = run('memLoadPage()');
  waiting[3]({ ok: true, status: 200, json: async () => ({total: 1, items: []}) });
  await shrink;
  assert.equal(run('mem.idx'), 0, 'shrinking question bank must leave the last cached question reachable');

  const response = payload => ({ ok: true, status: 200, json: async () => payload });
  const staleReview = run('loadReview()');
  sandbox.fetch = async () => response([]);
  await run('loadReview()');
  waiting.at(-1)({ok: false, status: 503});
  await staleReview;
  assert.match(elements.get('reviewList').innerHTML, /没有待复习/, 'stale error must not hide the refreshed list');

  const pendingAdds = [];
  sandbox.fetch = (url, options) => options?.method === 'POST'
    ? new Promise(resolve => pendingAdds.push({url, resolve})) : Promise.resolve(response([]));
  sandbox.document.getElementById('pomCat').options = [];
  for (const [submit, field, url] of [
    ['addExperience()', 'expContentIn', '/api/experiences'],
    ['pomAdd()', 'pomTitle', '/api/todos'],
  ]) {
    sandbox.document.getElementById('expCompanyIn').value = 'company';
    const input = sandbox.document.getElementById(field);
    input.value = 'first';
    const saving = run(submit);
    const duplicate = run(submit);
    input.value = 'next draft';
    assert.equal(pendingAdds.length, 1, 'rapid submits must send only one ' + url + ' write');
    assert.equal(pendingAdds[0].url, url);
    pendingAdds.shift().resolve(response({}));
    await Promise.all([saving, duplicate]);
    assert.equal(input.value, 'next draft', 'a late success must preserve subsequent edits');
    const retry = run(submit);
    pendingAdds.shift().resolve({ok: false, status: 503, json: async () => ({})});
    await retry;
    assert.equal(input.value, 'next draft');
    const saved = run(submit);
    pendingAdds.shift().resolve(response({}));
    await saved;
    assert.equal(input.value, '');
    sandbox.document.getElementById('expCompanyIn').value = 'company';
    input.value = 'same draft';
    const previousSave = run(submit);
    run('memSync.sourceVersion++; resetSourceViews()');
    sandbox.document.getElementById('expCompanyIn').value = 'company';
    input.value = 'same draft';
    const currentSave = run(submit);
    assert.equal(pendingAdds.length, 2);
    pendingAdds.shift().resolve(response({}));
    await previousSave;
    assert.equal(input.value, 'same draft', 'old server must not clear a new draft');
    const duplicateSave = run(submit);
    assert.equal(pendingAdds.length, 1, 'old server must not re-enable a pending form');
    pendingAdds.shift().resolve(response({}));
    await Promise.all([currentSave, duplicateSave]);
  }

  let finishSearch;
  sandbox.fetch = () => new Promise(resolve => { finishSearch = resolve; });
  const oldSearch = run('loadExperiences()');
  sandbox.fetch = async () => ({ok: false, status: 503, json: async () => ({})});
  await run('loadExperiences()');
  finishSearch(response([]));
  await oldSearch;
  assert.match(elements.get('expList').innerHTML, /加载失败/);
  const requests = [];
  sandbox.fetch = (url, options) => new Promise(resolve => requests.push({ url, options, resolve }));
  run('focusOverlay = () => {}; releaseOverlay = () => {};');
  const firstDetail = run('openDetail(1)');
  const secondDetail = run('openDetail(2)');
  requests[1].resolve(response({ id: 2, question_text: 'second', reference_answer: 'answer 2' }));
  await secondDetail;
  requests[0].resolve(response({ id: 1, question_text: 'first', reference_answer: 'answer 1' }));
  await firstDetail;
  assert.equal(run('currentDetailId'), 2, 'late detail response must not change the selected question');
  const closingDetail = run('openDetail(3)');
  run('closeDetail()');
  requests[2].resolve(response({ id: 3, question_text: 'closed' }));
  await closingDetail;
  assert.equal(run('currentDetailId'), null, 'closed drawer must not reopen on a late response');

  run('currentDetailId = 4; currentDetail = {id: 4, reference_answer: "old"}; enterEditMode();');
  elements.get('dqAnswerEdit').value = 'edited A';
  const save = run('saveAnswerEdit()');
  run('detailVersion++; currentDetailId = 5; currentDetail = {id: 5, reference_answer: "answer B"};');
  requests[3].resolve(response({ reference_answer: 'edited A' }));
  await save;
  assert.equal(run('currentDetail.reference_answer'), 'answer B', 'late edit response must not overwrite another question');

  requests.length = 0;
  run('practice.sessionId++; const firstEntry = {id: 10}; practice.current = firstEntry; practice.loading = false;');
  sandbox.document.getElementById('ua').value = 'answer A';
  const firstAnswer = run('pmSubmit()');
  await run('pmSubmit()');
  assert.equal(requests.length, 1, 'rapid answer clicks must send only one request');
  run('practice.current = {id: 10};'); // Same question in a new round.
  sandbox.document.getElementById('res').innerHTML = 'question B result';
  requests[0].resolve(response({ is_correct: true, explanation: 'A correct' }));
  await firstAnswer;
  assert.equal(elements.get('res').innerHTML, 'question B result');
  assert.equal(run('firstEntry.answered.result.is_correct'), true);

  const practiceButton = element();
  const defaultQuery = sandbox.document.querySelector;
  sandbox.document.querySelector = selector => selector === '#res [data-judgment]' ? practiceButton : defaultQuery(selector);
  run(`practice.current = firstEntry; firstEntry.answered.result = {submission_id: 100, source: "pending", is_correct: null};
       bindPracticeRefresh(firstEntry);`);
  const fetchJudgment = practiceButton.onclick();
  await practiceButton.onclick();
  assert.equal(requests.length, 2);
  assert.equal(requests[1].url, '/api/submissions/100/judgment');
  run('practice.current = {id: 10}');
  requests[1].resolve(response({submission_id: 100, source: 'agent', is_correct: true, explanation: 'first answer judged'}));
  await fetchJudgment;
  assert.equal(elements.get('res').innerHTML, 'question B result', 'refresh from another question must only update its cached result');
  assert.equal(run('firstEntry.answered.result.source'), 'agent');
  run(`firstEntry.answered.result = {submission_id: 101, source: "pending", is_correct: null};
       practice.history = [firstEntry]; practice.historyIdx = 0; renderSessionQuestion();`);
  const duringEdit = practiceButton.onclick();
  const draftInput = elements.get('ua');
  draftInput.value = 'different draft';
  draftInput.oninput();
  assert.equal(elements.get('res').innerHTML, '', 'editing hides the previous answer and its refresh button');
  requests.at(-1).resolve(response({submission_id: 101, source: 'agent', is_correct: false, explanation: 'old answer only'}));
  await duringEdit;
  assert.equal(elements.get('res').innerHTML, '', 'a late judgment must not be attached to a new draft');
  assert.equal(run('firstEntry.answered.result.source'), 'agent', 'refresh still updates the submitted answer');
  draftInput.value = 'answer A';
  draftInput.oninput();
  assert.match(elements.get('res').innerHTML, /old answer only/);
  const beforeReplay = requests.length;
  await run('pmSubmit()');
  assert.equal(requests.length, beforeReplay, 'restoring the submitted answer reuses the result');
  sandbox.document.querySelector = defaultQuery;

  const submitted = [];
  sandbox.fetch = async (url, opts) => {
    submitted.push(JSON.parse(opts.body));
    if (submitted.length === 1) throw new Error('response lost');
    if (submitted.length === 2) return {ok: true, json: async () => { throw new Error('truncated JSON'); }};
    return response({ is_correct: true });
  };
  run('practice.current = {id: 12};');
  await run('pmSubmit()');
  await run('pmSubmit()');
  await run('pmSubmit()');
  assert.equal(submitted[2].request_id, submitted[0].request_id, 'truncated success body must remain retryable');
  assert.equal(submitted[0].request_id, submitted[1].request_id, 'retry must reuse the same answer request id');
  assert.ok(submitted[0].request_id);

  for (const mode of ['random', 'sequential']) {
    const answers = [];
    sandbox.fetch = async (url, opts) => {
      if (url.startsWith('/api/practice/next?')) {
        return response({id: 50, total: 1, remaining: 0, round_complete: answers.length > 0});
      }
      assert.equal(url, '/api/answer');
      answers.push(JSON.parse(opts.body));
      return response({submission_id: answers.length, source: 'heuristic', is_correct: null, explanation: '参考答案无可判定关键词'});
    };
    run(`practice.mode = '${mode}'; practice.scope = 'single'; practice.singleCat = 'one question';`);
    await run('pmStart()');
    elements.get('ua').value = 'my answer';
    await run('pmSubmit()');
    assert.match(elements.get('res').innerHTML, /无法自动评分/);
    assert.doesNotMatch(elements.get('res').innerHTML, /待重试|刷新判题结果/);
    await run('pmNext()');
    assert.doesNotMatch(elements.get('sessionBox').innerHTML, /my answer|无法自动评分/);
    elements.get('ua').value = 'my answer';
    await run('pmSubmit()');
    await run('pmSubmit()');
    assert.equal(answers.length, 2, 'each new round accepts one submission even with unchanged text');
    assert.notEqual(answers[0].request_id, answers[1].request_id);
    run('pmPrev()');
    assert.equal(run('practice.current.answered.result.submission_id'), 1, 'history preserves the first result');
    assert.match(elements.get('sessionBox').innerHTML, /my answer/);
    const answerInput = elements.get('ua');
    answerInput.value = 'unsubmitted edit';
    answerInput.oninput();
    assert.equal(elements.get('res').innerHTML, '');
    await run('pmNext()');
    assert.doesNotMatch(elements.get('sessionBox').innerHTML, /unsubmitted edit/);
    run('pmPrev()');
    assert.match(elements.get('sessionBox').innerHTML, /unsubmitted edit/);
    assert.doesNotMatch(elements.get('sessionBox').innerHTML, /无法自动评分/);
    assert.equal(elements.get('res').innerHTML, '');
    assert.equal(run('practice.current.answered.user_answer'), 'my answer');
    answerInput.value = 'my answer';
    answerInput.oninput();
    assert.match(elements.get('res').innerHTML, /无法自动评分/);
    await run('pmSubmit()');
    assert.equal(answers.length, 2);
  }

  const loadedUrls = [];
  sandbox.fetch = async url => {
    loadedUrls.push(url);
    if (loadedUrls.length === 1) throw new Error('offline');
    return response({ id: 21, total: 5 });
  };
  run('practice.current = {id: 20}; practice.mode = "sequential"; practice.seqOffset = 0; practice.history = [practice.current]; practice.historyIdx = 0;');
  await run('pmLoadNext()');
  assert.equal(run('practice.seqOffset'), 0, 'failed load must not consume a sequential question');
  await run('pmLoadNext()');
  assert.equal(loadedUrls[0], loadedUrls[1]);
  assert.equal(run('practice.seqOffset'), 1);
  run('practice.history[0].total = 5; practice.history[0].remaining = 4; practice.history[0].attempt = {user_answer: "answer in flight"}; practice.history[0].submitting = true; pmPrev();');
  assert.equal(elements.get('pmSessionProgress').textContent, '1 / 5');
  assert.match(elements.get('sessionBox').innerHTML, /disabled [^>]*>answer in flight<\/textarea>/);

  let longRandomRequest;
  sandbox.fetch = async (url, options) => {
    longRandomRequest = { url, options };
    return response({ id: 1001, total: 2000 });
  };
  run('practice.mode = "random"; practice.seenIds = Array.from({length: 151}, (_, i) => i + 1);');
  await run('pmLoadNext()');
  assert.equal(longRandomRequest.options.method, 'POST', 'large random history must not overflow proxy URL limits');
  assert.doesNotMatch(longRandomRequest.url, /seen_ids=/);
  assert.ok(JSON.parse(longRandomRequest.options.body).seen_ids.length >= 151);

  requests.length = 0;
  sandbox.document.getElementById('qCount').value = '2';
  sandbox.document.getElementById('qCat').value = '';
  sandbox.document.getElementById('qCompany').value = '';
  sandbox.fetch = (url, options) => new Promise(resolve => requests.push({ url, options, resolve }));
  const oldQuiz = run('qStart()');
  const newQuiz = run('qStart()');
  requests[1].resolve(response([{ id: 31, question_text: 'new', difficulty: 1 }]));
  await newQuiz;
  requests[0].resolve(response([{ id: 30, question_text: 'old', difficulty: 1 }]));
  await oldQuiz;
  assert.equal(run('quiz.items[0].id'), 31);

  const quizInputs = [{ dataset: { qid: '31' }, value: 'answer 31', disabled: false }];
  elements.get('quizBox').querySelectorAll = selector => selector === '.qa-input' ? quizInputs : [];
  requests.length = 0;
  const grading = run('qSubmitAll()');
  await run('qSubmitAll()');
  await run('qStart()');
  assert.equal(requests.length, 1, 'submission must block duplicate submission and new generation');
  assert.equal(elements.get('qStart').disabled, true);
  assert.ok(JSON.parse(requests[0].options.body).request_id);
  // Even external state changes must not alter the captured submitted questions.
  run('quiz.items = [{id: 99, question_text: "unrelated"}]; quiz.mode = "interview";');
  requests[0].resolve(response({ results: [{ question_id: 31, user_answer: 'answer 31', is_correct: null, judge_by: 'pending' }] }));
  await grading;
  assert.equal(run('quiz.results[0].q.id'), 31);
  assert.equal(run('quiz.reportMode'), 'practice');
  assert.match(elements.get('quizBox').innerHTML, /待判 1/);
  assert.match(elements.get('quizBox').innerHTML, /未作答 0/);
  run('quiz.reportMode = "interview"; qShowReport();');
  assert.match(elements.get('quizBox').innerHTML, /暂不评级/);
  assert.doesNotMatch(elements.get('quizBox').innerHTML, /需加强/);

  run('quiz.results[0].out.judge_by = "heuristic"; qShowReport();');
  assert.match(elements.get('quizBox').innerHTML, /无法评分 1 题/);
  assert.match(elements.get('quizBox').innerHTML, /无可计分题目/);
  assert.doesNotMatch(elements.get('quizBox').innerHTML, /后台重试|待判题|暂不评级|刷新判题结果/);
  run('quiz.results[0].out.judge_by = "pending";');

  const quizButton = Object.assign(element(), {dataset: {judgment: '301'}});
  elements.get('quizBox').querySelectorAll = selector => selector === '[data-judgment]' &&
    elements.get('quizBox').innerHTML.includes("data-judgment='301'") ? [quizButton] : [];
  run('quiz.results[0].out.submission_id = 301; qShowReport()');
  const refreshQuiz = quizButton.onclick();
  assert.equal(requests.at(-1).url, '/api/submissions/301/judgment');
  requests.at(-1).resolve(response({submission_id: 301, source: 'agent', is_correct: false, explanation: 'retry complete'}));
  await refreshQuiz;
  assert.match(elements.get('quizBox').innerHTML, /需加强/);
  assert.doesNotMatch(elements.get('quizBox').innerHTML, /暂不评级|刷新判题结果/);
  run('quiz.results[0].out.is_correct = null; quiz.results[0].out.source = "pending"; qShowReport()');
  const cancelling = quizButton.onclick();
  requests.at(-1).resolve(response({submission_id: 301, source: 'cancelled', is_correct: null, explanation: '题目已删除'}));
  await cancelling;
  assert.match(elements.get('quizBox').innerHTML, /无可计分题目/);
  assert.doesNotMatch(elements.get('quizBox').innerHTML, /暂不评级|刷新判题结果/);
  run('quiz.results[0].out.source = "pending"; qShowReport()');
  const leaving = quizButton.onclick();
  elements.get('qBackCfg').onclick();
  requests.at(-1).resolve(response({submission_id: 301, source: 'agent', is_correct: true, explanation: 'late result'}));
  await leaving;
  assert.equal(elements.get('quizBox').innerHTML, '', 'refresh must not reopen an abandoned report');

  sandbox.fetch = async () => ({ ok: false, status: 500, json: async () => ({ detail: 'goal failed' }) });
  run('grBindOnce();');
  sandbox.document.getElementById('grGoalInput').value = '120';
  sandbox.document.getElementById('grGoalEditBox').style.display = 'block';
  await elements.get('grGoalSave').onclick();
  assert.equal(elements.get('grGoalEditBox').style.display, 'block', 'failed goal save must leave the editor open');
  assert.equal(elements.get('grGoalSave').disabled, false);

  let reviewPayload;
  sandbox.fetch = async (url, options) => {
    if (options?.method === 'POST') { reviewPayload = JSON.parse(options.body); return response({}); }
    return response([]);
  };
  await run('review(5, true, null, {stage: 2, review_count: 4, status: "pending", version: 3})');
  assert.equal(reviewPayload.expected_stage, 2);
  assert.equal(reviewPayload.expected_review_count, 4);
  assert.equal(reviewPayload.expected_status, 'pending');
  assert.equal(reviewPayload.expected_version, 3);
  assert.equal(Object.hasOwn(reviewPayload, 'expected_wrong_count'), false);
  await run('review(5, false, null, {stage: 1, wrong_count: 7, version: 3})');
  assert.equal(reviewPayload.expected_wrong_count, 7);

  const adminSource = fs.readFileSync(path.join(__dirname, '../frontend/admin/admin.js'), 'utf8');
  const adminElements = new Map();
  const adminDoc = {
    ...element(), body: element(),
    querySelector(sel) {
      if (!adminElements.has(sel)) adminElements.set(sel, element());
      return adminElements.get(sel);
    },
  };
  const admin = vm.createContext({document: adminDoc, URLSearchParams, console});
  const arun = code => vm.runInContext(code, admin);
  arun(adminSource.slice(0, adminSource.indexOf('(async function init()')));
  const adminRequests = [];
  admin.fetch = url => new Promise(resolve => adminRequests.push({url, resolve}));
  const adminResponse = payload => ({...response(payload), headers: {get: () => 'application/json'}});
  const staleOverview = arun('loadOverview()');
  const currentOverview = arun('loadOverview()');
  adminRequests[2].resolve(adminResponse({by_category: []}));
  adminRequests[3].resolve(adminResponse([]));
  await currentOverview;
  adminRequests[0].resolve(adminResponse({by_category: []}));
  adminRequests[1].resolve(adminResponse([{id: 1, company: 'deleted'}]));
  await staleOverview;
  assert.match(adminDoc.querySelector('#expBody').innerHTML, /暂无面经/);
  adminRequests.length = 0;
  const opening = arun('openEditModal(1)');
  arun('renameCat("newer dialog")');
  adminRequests.shift().resolve(adminResponse({id: 1}));
  await opening;
  assert.equal(adminDoc.querySelector('#modalTitle').textContent, '重命名分类');
  adminDoc.querySelector('#rNew').value = 'renamed';
  const savingCategory = adminDoc.querySelector('#rSave').onclick();
  await adminDoc.querySelector('#rSave').onclick();
  assert.equal(adminRequests.length, 1, 'rapid clicks must send only one category write');
  arun('closeModal(); editCatMeta("B", "icon", "description");');
  adminRequests.shift().resolve(adminResponse({}));
  // A completed write refreshes its table, even when another dialog is already open.
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(adminRequests[0].url, '/api/categories/meta');
  adminRequests.shift().resolve(adminResponse([]));
  await savingCategory;
  assert.equal(adminDoc.querySelector('#modalMask').classList.contains('hidden'), false, 'late save must leave the new dialog open');
  assert.equal(adminDoc.querySelector('#modalTitle').textContent, '设置图标/描述：B');
  assert.match(adminDoc.querySelector('#modalBody').innerHTML, /id="mDesc" value="description"/);

  const html = fs.readFileSync(path.join(__dirname, '../frontend/index.html'), 'utf8');
  assert.match(html, /sandbox="allow-same-origin"/);
  assert.doesNotMatch(html, /<script[^>]+src="https?:/);

  // Heatmap error handling, retry recovery, out-of-order sequencing, and yesterday-anchored streak consistency
  const yesterday = new Date();
  yesterday.setHours(0, 0, 0, 0);
  yesterday.setDate(yesterday.getDate() - 1);
  const yDay = yesterday.getFullYear() + '-' + String(yesterday.getMonth() + 1).padStart(2, '0') + '-' + String(yesterday.getDate()).padStart(2, '0');
  sandbox.document.getElementById('hmRange').value = '1';
  const hmNote = sandbox.document.getElementById('hmNote');
  const hmNoteChildren = [];
  hmNote.appendChild = node => hmNoteChildren.push(node);
  const hmGrid = sandbox.document.getElementById('heatmapGrid');
  hmGrid.innerHTML = '';

  // 1) Success -> Failure clears stale stats/grid & shows retry button -> Recovery restores values
  sandbox.fetch = async () => response([{ day: yDay, answered: 3, correct: 2, wrong: 1 }]);
  await run('loadHeatmap()');
  assert.equal(sandbox.document.getElementById('hmTotal').textContent, 3);
  assert.equal(sandbox.document.getElementById('hmAccuracy').textContent, '67%');
  assert.equal(sandbox.document.getElementById('hmStreak').textContent, 1, 'yesterday activity should preserve active streak');
  hmGrid.innerHTML = '<div class="week">stale</div>';

  hmNoteChildren.length = 0;
  sandbox.document.getElementById('tip').style.opacity = 1;
  sandbox.fetch = async () => ({ ok: false, status: 503, json: async () => ({ detail: 'activity unavailable' }) });
  await run('loadHeatmap()');
  assert.equal(sandbox.document.getElementById('hmTotal').textContent, '—');
  assert.equal(sandbox.document.getElementById('hmAccuracy').textContent, '—');
  assert.equal(sandbox.document.getElementById('hmStreak').textContent, '—');
  assert.equal(sandbox.document.getElementById('hmRangeInfo').textContent, '');
  assert.equal(sandbox.document.getElementById('heatmapDays').innerHTML, '');
  assert.equal(sandbox.document.getElementById('heatmapGrid').innerHTML, '');
  assert.equal(sandbox.document.getElementById('tip').style.opacity, 0, 'heatmap failure must hide stale tooltip');
  assert.match(hmNote.textContent, /热力图加载失败/);
  assert.equal(hmNoteChildren.length, 1, 'heatmap error state should render a retry button');
  assert.equal(typeof hmNoteChildren[0].onclick, 'function');

  sandbox.fetch = async () => response([{ day: yDay, answered: 3, correct: 2, wrong: 1 }]);
  await hmNoteChildren[0].onclick();
  assert.equal(sandbox.document.getElementById('hmTotal').textContent, 3);
  assert.equal(sandbox.document.getElementById('hmStreak').textContent, 1);
  assert.doesNotMatch(hmNote.textContent, /热力图加载失败/);

  // 2) Out-of-order: slow request A fails or succeeds after fast request B -> B's data stays intact
  const hmPending = [];
  sandbox.fetch = () => new Promise(resolve => hmPending.push(resolve));
  const slowHmA = run('loadHeatmap()');
  const fastHmB = run('loadHeatmap()');
  hmPending[1](response([{ day: yDay, answered: 5, correct: 4, wrong: 1 }]));
  await fastHmB;
  assert.equal(sandbox.document.getElementById('hmTotal').textContent, 5);
  assert.equal(sandbox.document.getElementById('hmStreak').textContent, 1);
  hmPending[0]({ ok: false, status: 500, json: async () => ({ detail: 'late failure' }) });
  await slowHmA;
  assert.equal(sandbox.document.getElementById('hmTotal').textContent, 5, 'stale heatmap error must not overwrite newer data');
  assert.equal(sandbox.document.getElementById('hmStreak').textContent, 1);
  assert.doesNotMatch(hmNote.textContent, /热力图加载失败/);

  hmPending.length = 0;
  const slowSuccessA = run('loadHeatmap()');
  const fastSuccessB = run('loadHeatmap()');
  hmPending[1](response([{ day: yDay, answered: 7, correct: 7, wrong: 0 }]));
  await fastSuccessB;
  assert.equal(sandbox.document.getElementById('hmTotal').textContent, 7);
  hmPending[0](response([{ day: yDay, answered: 1, correct: 0, wrong: 1 }]));
  await slowSuccessA;
  assert.equal(sandbox.document.getElementById('hmTotal').textContent, 7, 'late older heatmap success must not overwrite newer stats');

  // Settings: duplicate submit guard & read/save concurrency
  const settingsCalls = [];
  sandbox.fetch = (url, options) => new Promise(resolve => settingsCalls.push({ url, options, resolve }));
  sandbox.document.getElementById('setEmail').value = 'new@example.com';
  sandbox.document.getElementById('setPush').value = '08:30';
  sandbox.document.getElementById('setSteps').value = '1,2,4';
  sandbox.document.getElementById('setBase').value = 'http://localhost:8000';
  sandbox.document.getElementById('setScheduleMode').value = 'sm2';

  const firstSaveSettings = run('saveSettings()');
  await run('saveSettings()');
  assert.equal(settingsCalls.length, 1, 'rapid double saveSettings must send only 1 POST request');
  assert.equal(settingsCalls[0].options.method, 'POST');
  assert.equal(sandbox.document.getElementById('saveSettings').disabled, true);
  assert.equal(sandbox.document.getElementById('setEmail').disabled, true, 'form controls must be frozen during save');
  assert.equal(sandbox.document.getElementById('setScheduleMode').disabled, true);
  assert.equal(sandbox.document.getElementById('setMsg').textContent, '保存中…');

  // Re-entering settings tab while POST is in flight must not send stale GET or overwrite form
  await run('loadSettings()');
  assert.equal(settingsCalls.length, 1, 'concurrent loadSettings during save must not overwrite in-flight state');
  assert.equal(sandbox.document.getElementById('setEmail').value, 'new@example.com');

  settingsCalls[0].resolve(response({}));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(settingsCalls.length, 2, 'saveSettings should reload confirmed server settings after POST');
  assert.equal(settingsCalls[1].url, '/api/settings');
  assert.equal(sandbox.document.getElementById('setEmail').disabled, true, 'form controls stay frozen during confirm GET');
  settingsCalls[1].resolve(response({
    email: 'new@example.com', push_time: '08:30', ebbinghaus_steps: '1,2,4',
    app_base_url: 'http://localhost:8000', schedule_mode: 'sm2',
  }));
  await firstSaveSettings;
  assert.equal(sandbox.document.getElementById('setEmail').value, 'new@example.com');
  assert.equal(sandbox.document.getElementById('setMsg').textContent, '已保存');
  assert.equal(sandbox.document.getElementById('saveSettings').disabled, false);
  assert.equal(sandbox.document.getElementById('setEmail').disabled, false);

  // P2-01: POST succeeds, but confirmation GET fails (503) -> must NOT claim "已保存"
  settingsCalls.length = 0;
  sandbox.document.getElementById('setEmail').value = 'saved@example.com';
  const saveReloadFail = run('saveSettings()');
  assert.equal(settingsCalls.length, 1);
  assert.equal(sandbox.document.getElementById('setEmail').disabled, true);
  settingsCalls[0].resolve(response({}));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(settingsCalls.length, 2);
  settingsCalls[1].resolve({ ok: false, status: 503, json: async () => ({ detail: 'temporary outage' }) });
  await saveReloadFail;
  assert.notEqual(sandbox.document.getElementById('setMsg').textContent, '已保存', 'reload failure must not display 已保存');
  assert.match(sandbox.document.getElementById('setMsg').textContent, /重新加载确认失败/);
  assert.equal(sandbox.document.getElementById('saveSettings').disabled, false);
  assert.equal(sandbox.document.getElementById('setEmail').disabled, false);
  assert.equal(sandbox.document.getElementById('setEmail').value, 'saved@example.com');

  // Stale GET started before POST finishes late -> must not overwrite newer saved state
  settingsCalls.length = 0;
  const staleLoad = run('loadSettings()');
  sandbox.document.getElementById('setEmail').value = 'saved@example.com';
  const saveOverStale = run('saveSettings()');
  assert.equal(settingsCalls.length, 2);
  settingsCalls[1].resolve(response({}));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(settingsCalls.length, 3);
  settingsCalls[2].resolve(response({
    email: 'saved@example.com', push_time: '09:00', ebbinghaus_steps: '1,2,4',
    app_base_url: '', schedule_mode: 'ebbinghaus',
  }));
  await saveOverStale;
  settingsCalls[0].resolve(response({
    email: 'stale@example.com', push_time: '07:00', ebbinghaus_steps: '1',
    app_base_url: '', schedule_mode: 'ebbinghaus',
  }));
  await staleLoad;
  assert.equal(sandbox.document.getElementById('setEmail').value, 'saved@example.com', 'late pre-save GET must not overwrite saved settings');

  // Wrong book badge class deduplication & PDF export filters / binary download / error reporting
  const alerts = [];
  sandbox.alert = msg => alerts.push(String(msg));
  sandbox.document.getElementById('wbCategory').value = 'Redis';
  sandbox.document.getElementById('wbOnlyReviewing').checked = true;
  let pdfFetchUrl = '';
  let clickedAnchor = null;
  let revokedUrl = '';
  const origBodyAppend = sandbox.document.body.appendChild;
  sandbox.document.body.appendChild = node => {
    const origClick = node.click;
    node.click = () => { clickedAnchor = node; if (origClick) origClick.call(node); };
  };
  sandbox.URL = {
    createObjectURL: () => 'blob:wrong-book-pdf',
    revokeObjectURL: url => { revokedUrl = url; },
  };
  sandbox.fetch = async url => {
    pdfFetchUrl = url;
    return { ok: true, status: 200, blob: async () => new Uint8Array([0x25, 0x50, 0x44, 0x46]) };
  };
  await run('exportWrongBookPDF()');
  assert.match(pdfFetchUrl, /^\/api\/wrong-book\/export-pdf\?/);
  assert.match(pdfFetchUrl, /download=true/);
  assert.match(pdfFetchUrl, /category=Redis/);
  assert.match(pdfFetchUrl, /only_reviewing=true/);
  assert.equal(clickedAnchor?.download, 'wrong_book_export.pdf');
  assert.equal(revokedUrl, 'blob:wrong-book-pdf');
  sandbox.document.body.appendChild = origBodyAppend;

  sandbox.fetch = async () => ({ ok: false, status: 500, json: async () => ({ detail: '未找到可用的中文字体' }) });
  await run('exportWrongBookPDF()');
  assert.match(alerts.at(-1), /未找到可用的中文字体/);

  // P2-08: Empty filtered PDF export notifies user clearly and does not trigger a download.
  let emptyDownloadClicked = false;
  sandbox.document.body.appendChild = node => {
    node.click = () => { emptyDownloadClicked = true; };
  };
  sandbox.fetch = async () => ({
    ok: true,
    status: 200,
    headers: { get: name => name.toLowerCase() === 'x-export-count' ? '0' : null },
    blob: async () => new Uint8Array([0x25, 0x50, 0x44, 0x46]),
  });
  await run('exportWrongBookPDF()');
  assert.equal(emptyDownloadClicked, false, 'empty PDF export must not trigger download');
  assert.match(alerts.at(-1), /暂无错题可导出/);
  sandbox.document.body.appendChild = origBodyAppend;

  // P3-01: Old cached HTML without #setScheduleMode must omit schedule_mode so SM-2 is preserved.
  const origGetById = sandbox.document.getElementById;
  const legacySettingsBodies = [];
  sandbox.document.getElementById = id => (id === 'setScheduleMode' ? null : origGetById(id));
  sandbox.fetch = async (url, opts) => {
    if (url === '/api/settings' && opts?.method === 'POST') {
      legacySettingsBodies.push(JSON.parse(opts.body));
      return response({ status: 'updated' });
    }
    return response({ email: 'keep@example.com', push_time: '09:00', ebbinghaus_steps: '1,2,4', app_base_url: '', schedule_mode: 'sm2' });
  };
  try {
    await run('saveSettings()');
  } finally {
    sandbox.document.getElementById = origGetById;
  }
  assert.equal(legacySettingsBodies.length, 1);
  assert.equal('schedule_mode' in legacySettingsBodies[0], false, 'missing #setScheduleMode control must omit schedule_mode');

  // P1-04: Review feedback sends expected_schedule_mode and auto-reloads list on 409 conflict.
  const reviewFetchLog = [];
  sandbox.fetch = async (url, opts) => {
    reviewFetchLog.push({ url, opts });
    if (url === '/api/review/42') {
      return { ok: false, status: 409, json: async () => ({ detail: '复习记录或调度策略已更新，请刷新后重试' }) };
    }
    if (url.startsWith('/api/review/due')) {
      return response([]);
    }
    return response({});
  };
  await run('review(42, true, null, { stage: 8, review_count: 7, status: "pending", version: 7, schedule_mode: "sm2" })');
  assert.equal(reviewFetchLog[0].url, '/api/review/42');
  const reviewBody = JSON.parse(reviewFetchLog[0].opts.body);
  assert.equal(reviewBody.expected_schedule_mode, 'sm2');
  assert.equal(reviewBody.expected_version, 7);
  assert.ok(reviewFetchLog[1]?.url.startsWith('/api/review/due'), '409 conflict must trigger loadReview() reload');
  assert.match(alerts.at(-1), /已自动刷新/);

  const wbBody = sandbox.document.getElementById('wbBody');
  wbBody.parentElement = { style: {} };
  const appendedRows = [];
  wbBody.appendChild = node => appendedRows.push(node);
  const wbGroups = sandbox.document.getElementById('wbGroups');
  const appendedGroups = [];
  wbGroups.appendChild = node => appendedGroups.push(node);
  sandbox.document.getElementById('wbCategory').value = '';
  sandbox.document.getElementById('wbOnlyReviewing').checked = false;
  sandbox.document.getElementById('wbGroupReason').checked = false;
  sandbox.fetch = async () => response([
    { question_id: 1, question_text: 'Q', category: 'Redis', error_reason: '错因', wrong_count: 2, first_wrong_at: '2026-01-01', mastery: 'reviewing', last_user_answer: 'A' },
    { question_id: "2' onclick='alert(1)", question_text: 'Legacy', category: '', error_reason: '', wrong_count: null, first_wrong_at: '2026-01-02', mastery: '<img src=x onerror=alert(1)>', last_user_answer: '' },
  ]);
  await run('loadWrongBook()');
  assert.equal(appendedRows.length, 2);
  assert.doesNotMatch(appendedRows[0].innerHTML, /class='badge badge /);
  assert.match(appendedRows[0].innerHTML, /class='badge hard'/);
  assert.match(appendedRows[1].innerHTML, /<td>1<\/td>/, 'flat wrong-book must normalize legacy null wrong_count to 1');
  assert.doesNotMatch(appendedRows[1].innerHTML, /<td>null<\/td>/);
  assert.match(appendedRows[1].innerHTML, /&lt;img src=x onerror=alert\(1\)&gt;/, 'flat wrong-book must escape untrusted mastery');
  assert.doesNotMatch(appendedRows[1].innerHTML, /<img/);
  assert.match(appendedRows[1].innerHTML, /data-id='2&#39; onclick=&#39;alert\(1\)'/, 'flat wrong-book must escape data-id attribute');
  assert.doesNotMatch(appendedRows[1].innerHTML, /data-id='2' onclick=/);

  // Grouped wrong-book view: fallback category/wrong_count and escape untrusted mastery.
  appendedGroups.length = 0;
  sandbox.document.getElementById('wbGroupReason').checked = true;
  sandbox.fetch = async () => response({
    groups: [{
      reason: '概念混淆',
      items: [{
        question_id: 3,
        question_text: 'Grouped Q',
        category: '',
        wrong_count: null,
        mastery: '<img src=x onerror=alert(1)>',
      }],
    }],
  });
  await run('loadWrongBook()');
  assert.equal(appendedGroups.length, 1);
  assert.match(appendedGroups[0].innerHTML, /未分类/);
  assert.match(appendedGroups[0].innerHTML, /错 1 次/, 'grouped wrong-book must normalize legacy null wrong_count to 1');
  assert.doesNotMatch(appendedGroups[0].innerHTML, /错\s*null\s*次/);
  assert.match(appendedGroups[0].innerHTML, /&lt;img src=x onerror=alert\(1\)&gt;/, 'grouped wrong-book must escape untrusted mastery');
  assert.doesNotMatch(appendedGroups[0].innerHTML, /<img/);

  // HTML structure checks for mobile bridge & sync UI
  assert.match(html, /viewport-fit=cover/);
  const bridgeScriptIdx = html.indexOf('src="mobile-bridge.js');
  const offlineScriptIdx = html.indexOf('src="offline-engine.js');
  const appScriptIdx = html.indexOf('src="app.js');
  assert.ok(bridgeScriptIdx > 0 && offlineScriptIdx > bridgeScriptIdx && appScriptIdx > offlineScriptIdx);
  assert.match(html, /id="syncStatusBtn"/);
  assert.match(html, /id="syncSettingsCard"/);
  assert.match(html, /id="mobileConnectModal"/);

  // Mobile bridge unit checks (web mode + Capacitor native mode)
  const bridgeSource = fs.readFileSync(path.join(__dirname, '../frontend/mobile-bridge.js'), 'utf8');
  function createStorage() {
    const map = new Map();
    return {
      getItem: k => (map.has(k) ? map.get(k) : null),
      setItem: (k, v) => { map.set(k, String(v)); },
      removeItem: k => { map.delete(k); },
      _map: map,
    };
  }

  // 1) Web mode (non-native): empty default serverBaseUrl, same-origin paths preserved
  const webCalls = [];
  const webStorage = createStorage();
  const webWin = {
    location: { origin: 'http://localhost:8000' },
    fetch: async (url, init) => {
      webCalls.push({ url, init });
      return { ok: true, status: 200, json: async () => ({ ok: true }) };
    },
    dispatchEvent() {},
    addEventListener() {},
  };
  const webCtx = vm.createContext({
    window: webWin,
    localStorage: webStorage,
    fetch: webWin.fetch,
    location: webWin.location,
    URL, Headers, AbortController, CustomEvent: function CustomEvent(type, opts) { this.type = type; this.detail = opts?.detail; },
    Date, setTimeout, clearTimeout, console,
  });
  vm.runInContext(bridgeSource, webCtx);
  const webBridge = webWin.InterviewMobile;
  assert.equal(webBridge.isNative(), false);
  assert.equal(webBridge.getServerUrl(), '');
  assert.equal(webBridge.resolveUrl('/data/images/abc.png'), '/data/images/abc.png');
  assert.equal(webBridge.normalizeServerUrl('http://192.168.1.9:8000///'), 'http://192.168.1.9:8000');
  webBridge.setServerUrl('http://192.168.1.9:8000/');
  assert.equal(webBridge.getServerUrl(), 'http://192.168.1.9:8000');
  assert.equal(webBridge.resolveUrl('/data/images/abc.png'), 'http://192.168.1.9:8000/data/images/abc.png');
  assert.equal(webBridge.resolveUrl('https://example.com/a.png'), 'https://example.com/a.png');
  webBridge.setServerUrl('');
  assert.equal(webBridge.getServerUrl(), '');
  webBridge.setAuthToken('web-tok-1');
  await webWin.fetch('/api/questions?limit=5');
  assert.equal(webCalls[0].url, '/api/questions?limit=5');
  assert.equal(webCalls[0].init.headers.get('Authorization'), 'Bearer web-tok-1');
  assert.equal(webCalls[0].init.headers.get('X-Device-Name'), 'Desktop-Web');

  // 2) Native Capacitor mode: default 127.0.0.1:8000, Preferences hydration, URL rewrite, 401 event, login, sync, export, notifications, back button
  const nativeCalls = [];
  const nativeEvents = [];
  const prefsStore = new Map([
    ['im_server_url', 'http://10.0.0.8:8000/'],
    ['im_device_name', '我的安卓手机'],
  ]);
  const statusBarLog = [];
  const fsWrites = [];
  const sharedItems = [];
  const scheduledNotifs = [];
  let exitedApp = false;
  const nativeStorage = createStorage();
  const nativeElMap = new Map();
  const nativeDoc = {
    documentElement: element(),
    body: element(),
    visibilityState: 'visible',
    addEventListener() {},
    createElement: element,
    querySelector: () => null,
    getElementById(id) {
      if (!nativeElMap.has(id)) nativeElMap.set(id, element());
      return nativeElMap.get(id);
    },
  };
  let nextNativeStatus = 200;
  let nextNativePayload = { ok: true };
  let nextNativeExportCount = null;
  const nativeWin = {
    location: { origin: 'https://localhost' },
    Capacitor: {
      isNativePlatform: () => true,
      Plugins: {
        Preferences: {
          get: async ({ key }) => ({ value: prefsStore.has(key) ? prefsStore.get(key) : null }),
          set: async ({ key, value }) => { prefsStore.set(key, value); },
          remove: async ({ key }) => { prefsStore.delete(key); },
        },
        StatusBar: {
          setOverlaysWebView: async o => statusBarLog.push(['overlay', o]),
          setBackgroundColor: async o => statusBarLog.push(['bg', o]),
          setStyle: async o => statusBarLog.push(['style', o]),
        },
        App: {
          addListener: async () => ({ remove() {} }),
          exitApp: () => { exitedApp = true; },
        },
        Filesystem: {
          writeFile: async opts => { fsWrites.push(opts); return { uri: 'file:///cache/' + opts.path }; },
        },
        Share: {
          share: async opts => { sharedItems.push(opts); },
        },
        Haptics: { impact: async () => {} },
        LocalNotifications: {
          checkPermissions: async () => ({ display: 'granted' }),
          requestPermissions: async () => ({ display: 'granted' }),
          cancel: async () => {},
          schedule: async opts => { scheduledNotifs.push(opts); },
        },
      },
    },
    fetch: async (url, init) => {
      nativeCalls.push({ url, init });
      return {
        ok: nextNativeStatus >= 200 && nextNativeStatus < 300,
        status: nextNativeStatus,
        headers: { get: name => (name.toLowerCase() === 'x-export-count' ? nextNativeExportCount : null) },
        json: async () => typeof nextNativePayload === 'function' ? nextNativePayload(url) : nextNativePayload,
        blob: async () => ({ type: 'application/pdf', _bytes: 'PDFDATA' }),
      };
    },
    dispatchEvent: ev => nativeEvents.push(ev),
    addEventListener() {},
  };
  class MockFileReader {
    readAsDataURL() {
      this.result = 'data:application/pdf;base64,UERG';
      if (this.onloadend) this.onloadend();
    }
  }
  const nativeCtx = vm.createContext({
    window: nativeWin,
    document: nativeDoc,
    localStorage: nativeStorage,
    fetch: nativeWin.fetch,
    location: nativeWin.location,
    FileReader: MockFileReader,
    URL, URLSearchParams, Response, Headers, AbortController,
    CustomEvent: function CustomEvent(type, opts) { this.type = type; this.detail = opts?.detail; },
    Date, setTimeout, clearTimeout, console,
  });
  vm.runInContext(bridgeSource, nativeCtx);
  const nativeBridge = nativeWin.InterviewMobile;
  assert.equal(nativeBridge.isNative(), true);
  assert.equal(nativeBridge.getServerUrl(), 'http://127.0.0.1:8000', 'before Preferences hydrate, native defaults to 127.0.0.1:8000');
  await nativeBridge.ready;
  assert.equal(nativeBridge.getServerUrl(), 'http://10.0.0.8:8000', 'Preferences must hydrate empty localStorage on boot');
  assert.equal(nativeBridge.getDeviceName(), '我的安卓手机');
  assert.equal(nativeBridge.getAsciiDeviceName(), 'Android-App');
  assert.ok(nativeDoc.body.classList.contains('is-native-app'));
  assert.ok(statusBarLog.some(([k, v]) => k === 'bg' && v.color === '#ffffff'));
  assert.ok(statusBarLog.some(([k, v]) => k === 'style' && v.style === 'LIGHT'));

  // Login stores bearer token and sends UTF-8 Chinese device name in JSON body
  nextNativeStatus = 200;
  nextNativePayload = { ok: true, auth_required: true, token: 'tok-xyz', expires_at: '2027-01-01T00:00:00Z' };
  const loginRes = await nativeBridge.login('http://10.0.0.8:8000/', 'alice', 'secret');
  assert.equal(loginRes.token, 'tok-xyz');
  assert.equal(nativeBridge.getAuthToken(), 'tok-xyz');
  assert.deepEqual(JSON.parse(prefsStore.get('im_connection_v2')), {
    serverUrl: 'http://10.0.0.8:8000', authToken: 'tok-xyz',
  });
  assert.equal(JSON.parse(nativeCalls.at(-1).init.body).device_name, '我的安卓手机');
  assert.equal(nativeCalls.at(-1).init.headers['X-Device-Name'], 'Android-App');

  // Relative and same-origin URLs rewrite to serverUrl and attach Authorization + ASCII X-Device-Name
  await nativeWin.fetch('/api/questions?limit=2');
  assert.equal(nativeCalls.at(-1).url, 'http://10.0.0.8:8000/api/questions?limit=2');
  assert.equal(nativeCalls.at(-1).init.headers.get('Authorization'), 'Bearer tok-xyz');
  assert.equal(nativeCalls.at(-1).init.headers.get('X-Device-Name'), 'Android-App');

  await nativeWin.fetch('https://localhost/data/images/aaa.png');
  assert.equal(nativeCalls.at(-1).url, 'http://10.0.0.8:8000/data/images/aaa.png');

  // 401 in native mode dispatches im:auth-required
  nextNativeStatus = 401;
  nextNativePayload = { detail: 'unauthorized' };
  await nativeWin.fetch('/api/wrong-book');
  assert.ok(nativeEvents.some(e => e.type === 'im:auth-required'), '401 in native mode must fire im:auth-required');

  // Native file export uses Filesystem + Share
  nextNativeStatus = 200;
  nextNativeExportCount = '3';
  const expRes = await nativeBridge.exportFile('/api/wrong-book/export-pdf?download=true', 'wrong_book_export.pdf', 'application/pdf');
  assert.equal(expRes.shared, true);
  assert.equal(fsWrites.length, 1);
  assert.equal(fsWrites[0].path, 'wrong_book_export.pdf');
  assert.equal(sharedItems[0].url, 'file:///cache/wrong_book_export.pdf');

  // LocalNotifications daily reminder & pomodoro done
  const remRes = await nativeBridge.scheduleDailyReminder(true, '21:15', 4);
  assert.equal(remRes.enabled, true);
  assert.equal(remRes.hour, 21);
  assert.equal(remRes.minute, 15);
  assert.equal(scheduledNotifs.length, 1);
  await nativeBridge.notifyPomodoroDone('focus', 25);
  assert.equal(scheduledNotifs.length, 2);

  // Back button hierarchy: detailDrawer -> mobileMenu -> bank view -> double-tap exit
  let drawerClosed = false;
  nativeDoc.getElementById('detailDrawer').classList.add('show');
  nativeDoc.getElementById('drawerClose').click = () => {
    drawerClosed = true;
    nativeDoc.getElementById('detailDrawer').classList.remove('show');
  };
  nativeBridge.handleBackButton();
  assert.equal(drawerClosed, true);

  const bankEl = nativeDoc.getElementById('bank');
  bankEl.classList.add('active');
  nativeDoc.getElementById('bankCatHeader').style.display = 'none';
  nativeBridge.handleBackButton();
  assert.equal(exitedApp, false, 'first back tap on root shows toast only');
  nativeBridge.handleBackButton();
  assert.equal(exitedApp, true, 'second back tap within 2s exits app');

  // 3) app.js integration with globalThis.InterviewMobile
  sandbox.InterviewMobile = {
    isNative: () => false,
    getServerUrl: () => 'http://127.0.0.1:8000',
    resolveUrl: u => (typeof u === 'string' && u.startsWith('/') ? 'http://127.0.0.1:8000' + u : u),
    hapticLight() {},
    notifyPomodoroDone: (kind, minutes) => { pomNotified.push({ kind, minutes }); },
    fetchSyncProgress: async () => ({
      server_time: '2026-12-22T12:00:00Z',
      scopes: {
        memorize: {
          payload: { category: 'Redis', level: 2, qid: 102, idx: 1, total: 2 },
          device_name: '电脑浏览器',
          version: 3,
          updated_at: '2099-01-01T00:00:00Z',
        },
      },
    }),
    saveSyncProgress: async (scope, payload) => {
      savedSyncs.push({ scope, payload });
      return { scope_key: scope, payload, updated_at: '2026-12-22T12:01:00Z' };
    },
  };
  const pomNotified = [];
  const savedSyncs = [];

  // renderMarkdown prefixes /data/images/... ONLY when serverBaseUrl is non-empty, still blocks traversal
  const remoteImgHtml = run(`renderMarkdown('![diagram](/data/images/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.png) ![bad](/data/images/../secret.pdf)')`);
  assert.match(remoteImgHtml, /src='http:\/\/127\.0\.0\.1:8000\/data\/images\/a{32}\.png'/);
  assert.match(remoteImgHtml, /src='#'/);

  // Memorize sync pull restores category, level, qid/idx and displays banner
  sandbox.fetch = async url => {
    if (url.startsWith('/api/questions?')) {
      return response({
        total: 2,
        items: [
          { id: 101, category: 'Redis', difficulty: 3, question_text: 'Q101', reference_answer: 'A101' },
          { id: 102, category: 'Redis', difficulty: 3, question_text: 'Q102', reference_answer: 'A102' },
        ],
      });
    }
    return response([]);
  };
  run('memCategoryPicker.items = [{value:"",name:"全部分类",count:null},{value:"Redis",name:"Redis",count:2}];');
  const pullRes = await run('syncPullMemorizeProgress({ force: true, silent: true })');
  assert.equal(pullRes.applied, true);
  assert.equal(run('mem.category'), 'Redis');
  assert.equal(run('mem.level'), 2);
  assert.equal(run('mem.idx'), 1);
  assert.match(elements.get('memSyncBanner').textContent, /电脑浏览器/);

  // Reopening memorization must render the retained card for both sync decisions.
  elements.get('memCard').innerHTML = '';
  await run('loadMemorize()');
  assert.match(elements.get('memCard').innerHTML, /Q102/);
  run('mem.idx = 0; memSync.lastLocalChangeAt = Date.parse("2100-01-01T00:00:00Z")');
  await run('loadMemorize()');
  assert.match(elements.get('memCard').innerHTML, /Q101/);
  assert.equal(run('mem.idx'), 0);
  run('mem.idx = 1; memSync.lastLocalChangeAt = 0');

  // Memorize sync push sends current qid/idx payload + per-topic progress map
  await run('memPushSyncProgress()');
  assert.equal(savedSyncs.length, 2);
  assert.equal(savedSyncs[0].scope, 'memorize');
  assert.equal(savedSyncs[0].payload.qid, 102);
  assert.equal(savedSyncs[0].payload.idx, 1);
  assert.equal(savedSyncs[1].scope, 'memorize_topics');
  assert.equal(savedSyncs[1].payload.topics.Redis.qid, 102);

  // Native wrong-book PDF export delegates to InterviewMobile.exportFile
  let delegatedExport = null;
  sandbox.InterviewMobile.isNative = () => true;
  sandbox.InterviewMobile.exportFile = async (apiPath, filename, mimeType) => {
    delegatedExport = { apiPath, filename, mimeType };
    return { ok: true, shared: true };
  };
  await run('exportWrongBookPDF()');
  assert.equal(delegatedExport.filename, 'wrong_book_export.pdf');
  assert.equal(delegatedExport.mimeType, 'application/pdf');

  // loadArticles resolves iframe src and open link via serverBaseUrl when set
  const artFrame = Object.assign(element(), {
    src: '/articles/',
    getAttribute(name) { return name === 'src' ? this.src : null; },
  });
  const artOpen = Object.assign(element(), {
    href: '/articles/',
    setAttribute(name, val) { if (name === 'href') this.href = val; },
  });
  const savedQuerySel = sandbox.document.querySelector;
  sandbox.document.querySelector = sel => {
    if (sel === '.art-frame') return artFrame;
    if (sel === '#articles .art-open') return artOpen;
    return savedQuerySel(sel);
  };
  sandbox.fetch = async () => response({ available: true });
  await run('loadArticles()');
  assert.equal(artFrame.src, 'http://127.0.0.1:8000/articles/');
  assert.equal(artOpen.href, 'http://127.0.0.1:8000/articles/');
  sandbox.document.querySelector = savedQuerySel;

  // Pomodoro phase done notifies InterviewMobile safely
  sandbox.fetch = async () => response({});
  run('pom.durations.focus = 25; pomSetMode("focus", false);');
  await run('pomPhaseDone()');
  assert.deepEqual(pomNotified.at(-1), { kind: 'focus', minutes: 25 });

  // Ask-AI prompt builder (Scheme A: question only vs question + reference answer)
  const askNoAns = run(`buildAskAiPrompt({ category: 'C++', question_text: '什么是 RAII？', reference_answer: '资源获取即初始化' }, { includeAnswer: false })`);
  assert.match(askNoAns, /【分类】C\+\+/);
  assert.match(askNoAns, /【题目】什么是 RAII？/);
  assert.doesNotMatch(askNoAns, /【参考解析】/);
  const askWithAns = run(`buildAskAiPrompt({ category: 'C++', question_text: '什么是 RAII？', reference_answer: '资源获取即初始化' }, { includeAnswer: true })`);
  assert.match(askWithAns, /参考解析我没太看懂/);
  assert.match(askWithAns, /【参考解析】\n资源获取即初始化/);

  // Exercise the real mobile fetch wrapper and offline engine from the UI.
  const offlineSource = fs.readFileSync(path.join(__dirname, '../frontend/offline-engine.js'), 'utf8');
  vm.runInContext(offlineSource, nativeCtx);
  sandbox.InterviewMobile = nativeBridge;
  sandbox.InterviewOffline = nativeWin.InterviewOffline;
  sandbox.fetch = nativeWin.fetch;
  const oldServer = nativeBridge.getServerUrl();
  const oldToken = nativeBridge.getAuthToken();
  const oldDevice = nativeBridge.getDeviceName();
  const serverInfo = {ok: true, service: 'interview-memory', auth_required: true};
  const candidate = 'https://other.example';
  sandbox.connection = {url: candidate, username: 'alice', password: 'test', deviceName: 'new device', btnEl: element()};
  nextNativePayload = url => url.endsWith('/login') ? {ok: true, token: 'candidate-token'}
    : url.endsWith('/ping') ? serverInfo : {ok: false};
  const failedConnect = await run('performServerConnectAndSave(connection)');
  assert.equal(failedConnect.ok, false);
  assert.equal(nativeCalls.at(-1).init.headers.Authorization, 'Bearer candidate-token');
  assert.equal(JSON.parse(nativeCalls.at(-2).init.body).device_name, 'new device');
  assert.equal(nativeBridge.getServerUrl(), oldServer);
  assert.equal(nativeBridge.getAuthToken(), oldToken);
  assert.equal(nativeBridge.getDeviceName(), oldDevice);
  assert.equal(sandbox.connection.btnEl.disabled, false);
  nextNativePayload = url => url.endsWith('/login') ? {ok: true, token: 'candidate-token'} : serverInfo;
  const originalQueryAll = sandbox.document.querySelectorAll;
  elements.get('quizBox').innerHTML = 'previous quiz';
  sandbox.document.querySelectorAll = selector => selector.includes('.qa-input')
    ? [{value: 'unsaved quiz answer'}] : originalQueryAll(selector);
  sandbox.confirm = () => false;
  const cancelledSwitch = await run('performServerConnectAndSave(connection)');
  assert.equal(cancelledSwitch.cancelled, true);
  assert.equal(nativeBridge.getServerUrl(), oldServer);
  assert.equal(nativeBridge.getAuthToken(), oldToken);
  assert.equal(elements.get('quizBox').innerHTML, 'previous quiz');
  sandbox.confirm = () => true;
  const originalSetItem = nativeStorage.setItem;
  nativeStorage.setItem = () => { throw new DOMException('quota exceeded', 'QuotaExceededError'); };
  sandbox.connection.msgEl = element();
  const noSpace = await run('performServerConnectAndSave(connection)');
  nativeStorage.setItem = originalSetItem;
  assert.equal(noSpace.ok, false);
  assert.equal(elements.get('quizBox').innerHTML, 'previous quiz', 'failed persistence must retain drafts');
  assert.match(sandbox.connection.msgEl.textContent, /存储空间/);
  assert.equal(nativeBridge.getServerUrl(), oldServer);
  assert.equal(nativeBridge.getAuthToken(), oldToken);
  assert.equal(nativeBridge.getDeviceName(), oldDevice);
  assert.equal(sandbox.connection.btnEl.disabled, false);
  sandbox.localStorage = nativeStorage;
  let finishOldHealth, finishOldSave, finishOldPull;
  nextNativePayload = url => new Promise(resolve => {
    if (url.endsWith('/health')) finishOldHealth = resolve;
    if (url.endsWith('/memorize')) finishOldSave = resolve;
    if (url.endsWith('/progress')) finishOldPull = resolve;
  });
  const staleSave = run('memPushSyncProgress()');
  const stalePull = run('syncPullMemorizeProgress()');
  const staleSync = run('syncNow()');
  await new Promise(resolve => setImmediate(resolve));
  const settingsOnSwitch = [];
  sandbox.fetch = (url, options) => new Promise(resolve => settingsOnSwitch.push({url, options, resolve}));
  sandbox.document.getElementById('settings').classList.add('active');
  sandbox.document.getElementById('setEmail').value = 'old@example.test';
  const staleSettingsSave = run('saveSettings()');
  nextNativePayload = {...serverInfo, auth_required: false};
  const anonymous = await run('performServerConnectAndSave({url: connection.url})');
  assert.equal(anonymous.ok, true);
  assert.equal(elements.get('quizBox').innerHTML, '');
  assert.equal(run('quiz.items.length'), 0);
  assert.equal(run('quiz.attempt'), null);
  assert.equal(run('practice.current'), null);
  sandbox.document.querySelectorAll = originalQueryAll;
  assert.equal(nativeCalls.at(-1).init.headers.Authorization, undefined, 'never send the previous token to a new server');
  assert.equal(nativeBridge.getServerUrl(), candidate);
  assert.equal(nativeBridge.getAuthToken(), '');
  assert.equal(settingsOnSwitch.length, 2, 'load the new server settings even when the previous save is pending');
  assert.equal(settingsOnSwitch[1].url, '/api/settings');
  assert.equal(elements.get('setEmail').value, '');
  assert.equal(elements.get('saveSettings').disabled, true);
  settingsOnSwitch[1].resolve(response({email: 'new@example.test'}));
  await new Promise(resolve => setImmediate(resolve));
  settingsOnSwitch[0].resolve(response({}));
  await staleSettingsSave;
  assert.equal(settingsOnSwitch.length, 2, 'an old write must not trigger a reload on the new server');
  assert.equal(elements.get('setEmail').value, 'new@example.test');
  assert.equal(elements.get('saveSettings').disabled, false);
  elements.get('settings').classList.remove('active');
  sandbox.fetch = nativeWin.fetch;
  const beforeLateProgress = nativeCalls.length;
  finishOldSave({updated_at: '2099-01-01T00:00:00Z'});
  finishOldPull({scopes: {memorize_topics: {payload: {topics: {old: {qid: 9}}}}}});
  await Promise.all([staleSave, stalePull]);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(nativeCalls.length, beforeLateProgress, 'never send old topic data to the new server');
  assert.equal(run('Object.keys(memTopics).length'), 0);
  nextNativePayload = {...serverInfo, scopes: {}, server_time: '2026-12-26T12:00:00Z'};
  await run('syncNow()');
  assert.equal(run('syncUiState.lastSyncAt'), nextNativePayload.server_time, 'old server must not block new sync');
  finishOldHealth({ok: false});
  await staleSync;
  assert.equal(run('syncUiState.status'), 'synced', 'old background failure must not replace new status');
  nextNativePayload = url => url.endsWith('/login') ? {ok: true, token: oldToken} : serverInfo;
  sandbox.connection.url = oldServer;
  const restored = await run('performServerConnectAndSave(connection)');
  assert.equal(restored.ok, true);
  assert.equal(nativeBridge.getAuthToken(), oldToken);
  assert.equal(run('memTopics.Redis.qid'), 102);
  assert.equal(run('memTopics.old'), undefined);
  nextNativeStatus = 200;
  nextNativePayload = {
    categories: [{ name: 'Redis', count: 1 }],
    questions: [{ id: 102, category: 'Redis', question_text: 'Offline Redis', difficulty: 3, reference_answer: 'Redis reference' }],
  };
  await nativeWin.InterviewOffline.ensureBundle();
  nativeWin.InterviewOffline.setOfflineMode(true);
  const requestsBeforeOffline = nativeCalls.length;
  await run('qStart()');
  assert.match(elements.get('quizBox').innerHTML, /Offline Redis/);
  elements.get('quizBox').querySelectorAll = selector => selector === '.qa-input'
    ? [{ dataset: { qid: '102' }, value: 'short', disabled: false }] : [];
  await run('qSubmitAll()');
  assert.match(elements.get('quizBox').innerHTML, /Redis reference/);
  await run('loadGrowth()');
  assert.equal(elements.get('grGoalText').textContent, '1 / 100 题');
  assert.equal(Number(elements.get('grWeekAns').textContent), 1);
  assert.equal(Number(elements.get('grMonthAns').textContent), 1);
  await run('loadMemorize()');
  assert.equal(run('mem.items[mem.idx].id'), 102);
  await run('memPushSyncProgress()');
  assert.equal(nativeCalls.length, requestsBeforeOffline, 'offline progress must stay on the device');
  assert.equal(run('syncUiState.status'), 'offline');
  nextNativeStatus = 503;
  await run('syncNow()');
  assert.equal(nativeWin.InterviewOffline.isOfflineMode(), true);
  nextNativeStatus = 200;
  nextNativePayload = { ...serverInfo, counts: {}, scopes: {}, server_time: new Date().toISOString() };
  run('practice.current = {id: 102, draft: "offline only"}; practice.history = [practice.current];');
  sandbox.confirm = () => { throw new Error('passive reconnect should not prompt'); };
  await run('syncNow()');
  assert.equal(nativeWin.InterviewOffline.isOfflineMode(), true);
  assert.equal(run('practice.current.draft'), 'offline only');
  sandbox.confirm = () => false;
  await run('syncNow({notify: true})');
  assert.equal(nativeWin.InterviewOffline.isOfflineMode(), true);
  assert.equal(run('practice.current.draft'), 'offline only');
  sandbox.confirm = () => true;
  await run('syncNow({notify: true})');
  assert.equal(run('practice.current'), null);
  assert.equal(run('practice.history.length'), 0);
  assert.equal(elements.get('pmSubmit').disabled, true);
  nativeWin.InterviewOffline.setOfflineMode(true);
  await run('syncNow()');
  assert.equal(nativeWin.InterviewOffline.isOfflineMode(), false);
  assert.equal(run('syncUiState.status'), 'synced');
  delete sandbox.InterviewOffline;
  delete sandbox.InterviewMobile;

  console.log('Frontend checks passed: Markdown, timers, review, navigation, retries, grade refresh, quiz scores, settings, goals, heatmap, wrong-book, admin dialogs, mobile-bridge and cross-device sync.');
}
check().catch(error => { console.error(error); process.exitCode = 1; });
