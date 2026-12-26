// 面试八股文 · 移动端桥接与多端同步适配层
// 必须在 app.js 之前加载。桌面浏览器下保持 100% 透明与同源默认行为；
// 在 Capacitor Android App 中自动启用原生体验、跨端服务器连接、认证令牌、文件分享与本地通知。
(function () {
  "use strict";

  const DEFAULT_NATIVE_SERVER_URL = "http://127.0.0.1:8000";
  const STORAGE_KEYS = {
    connection: "im_connection_v2",
    deviceName: "im_device_name",
    reminderEnabled: "im_reminder_enabled",
    reminderTime: "im_reminder_time",
  };
  const DAILY_REMINDER_ID = 1001;
  const POMODORO_NOTIFY_ID = 1002;
  const SYNC_REFRESH_THROTTLE_MS = 5000;
  const AUTH_EVENT_THROTTLE_MS = 1200;

  const memStore = Object.create(null);
  const LEGACY_CONNECTION_KEYS = ["im_server_url", "im_auth_token"];
  let connection = null;
  let connectionRaw = "";
  let needsRefresh = false;
  const REFRESH_NOTICE = "其他标签页已切换服务，请保留草稿后刷新本页";
  let backupPending = Promise.resolve();
  let clearDuringHydration = false;
  let lastSyncRefreshAt = 0;
  let lastAuthEventAt = 0;
  let lastBackPressAt = 0;
  const bootTime = Date.now();

  function getCapacitor() {
    return (typeof window !== "undefined" && window.Capacitor) || globalThis.Capacitor || null;
  }

  function isNative() {
    const cap = getCapacitor();
    return Boolean(cap && typeof cap.isNativePlatform === "function" && cap.isNativePlatform());
  }

  function getPlugin(name) {
    const cap = getCapacitor();
    return (cap && cap.Plugins && cap.Plugins[name]) || null;
  }

  function safeStorageGet(key) {
    if (Object.prototype.hasOwnProperty.call(memStore, key)) return memStore[key];
    try {
      if (typeof localStorage !== "undefined") {
        const v = localStorage.getItem(key);
        if (v !== null) return v;
      }
    } catch (_) {}
    return "";
  }

  function safeStorageSet(key, value) {
    const str = value == null ? "" : String(value);
    memStore[key] = str;
    try {
      if (typeof localStorage !== "undefined") {
        if (str === "") localStorage.removeItem(key);
        else localStorage.setItem(key, str);
      }
    } catch (_) {}
    mirrorToPreferences(key, str);
  }

  function mirrorToPreferences(key, value) {
    if (!isNative()) return;
    const prefs = getPlugin("Preferences");
    if (!prefs) return;
    try {
      if (value === "" || value == null) {
        if (typeof prefs.remove === "function") {
          Promise.resolve(prefs.remove({ key })).catch(() => {});
        }
      } else if (typeof prefs.set === "function") {
        Promise.resolve(prefs.set({ key, value: String(value) })).catch(() => {});
      }
    } catch (_) {}
  }

  function decodeConnection(raw) {
    try {
      const value = JSON.parse(raw);
      if (typeof value.serverUrl === "string" && typeof value.authToken === "string"
          && (!value.serverUrl || normalizeServerUrl(value.serverUrl))) {
        return { serverUrl: normalizeServerUrl(value.serverUrl), authToken: value.authToken.trim() };
      }
    } catch (_) {}
    // Never combine a damaged record with older credentials.
    return { serverUrl: "", authToken: "" };
  }

  // Storage events are asynchronous. Recheck before dispatching a request,
  // including a progress write that was waiting for its predecessor.
  function syncDesktopConnection() {
    if (!connection || isNative()) return;
    let raw;
    try { raw = localStorage.getItem(STORAGE_KEYS.connection) || ""; } catch (_) { return; }
    if (raw === connectionRaw) return;
    connectionRaw = raw;
    const next = decodeConnection(raw);
    needsRefresh = next.serverUrl !== connection.serverUrl;
    if (needsRefresh) {
      connection.authToken = "";
      showToast(REFRESH_NOTICE, 6000);
    } else {
      connection = next;
    }
  }

  function requireCurrentConnection() {
    syncDesktopConnection();
    if (needsRefresh) throw new Error(REFRESH_NOTICE);
  }

  function saveConnection(url, token) {
    requireCurrentConnection();
    const next = { serverUrl: normalizeServerUrl(url), authToken: String(token || "").trim() };
    if (url && !next.serverUrl) throw new Error("服务地址格式不正确");
    const raw = JSON.stringify(next);
    // This single write is the commit point. A quota error must leave both
    // the active connection and the native backup on the previous server.
    try {
      localStorage.setItem(STORAGE_KEYS.connection, raw);
    } catch (_) {
      throw new Error("无法保存连接配置，请检查本机存储空间和权限后重试");
    }
    connection = next;
    connectionRaw = raw;
    for (const key of LEGACY_CONNECTION_KEYS) {
      try { localStorage.removeItem(key); } catch (_) {}
    }
    const prefs = isNative() && getPlugin("Preferences");
    if (prefs?.set) {
      // Native writes can finish out of order. Retire the old backup only
      // after the complete replacement has reached Preferences.
      backupPending = backupPending.then(async () => {
        await prefs.set({ key: STORAGE_KEYS.connection, value: raw });
        if (prefs.remove) await Promise.all(LEGACY_CONNECTION_KEYS.map(key => prefs.remove({ key })));
      }).catch(() => {});
    }
  }

  async function hydrateConnection(prefs) {
    if (connection) return false;
    const raw = safeStorageGet(STORAGE_KEYS.connection);
    if (raw) {
      connectionRaw = raw;
      connection = decodeConnection(raw);
      return false;
    }
    // Read each legacy pair from one store. Never fill a missing token or
    // server from the other store, and require login when copies disagree.
    const localUrl = safeStorageGet("im_server_url");
    const localToken = safeStorageGet("im_auth_token");
    let next = { serverUrl: normalizeServerUrl(localUrl), authToken: localToken };
    if (prefs?.get) {
      try {
        const saved = (await prefs.get({ key: STORAGE_KEYS.connection }))?.value;
        if (saved) {
          next = decodeConnection(saved);
        } else {
          const url = (await prefs.get({ key: "im_server_url" }))?.value || "";
          const token = (await prefs.get({ key: "im_auth_token" }))?.value || "";
          if (!localUrl && !localToken) next = { serverUrl: normalizeServerUrl(url), authToken: token };
          else if ((url || token) && (normalizeServerUrl(url) !== next.serverUrl || token !== localToken)) {
            next.authToken = "";
          }
        }
      } catch (_) {}
    }
    if (connection) return false;
    if (clearDuringHydration || (isNative() && !next.serverUrl)) next.authToken = "";
    connection = next;
    if (!next.serverUrl && !next.authToken && !clearDuringHydration) return false;
    // An upgrade may happen on a full device. Keep the original keys until
    // the new record fits, so reading an existing configuration still works.
    try { saveConnection(next.serverUrl, next.authToken); } catch (_) {}
    return true;
  }

  async function hydrateFromPreferences() {
    const prefs = isNative() ? getPlugin("Preferences") : null;
    let hydrated = await hydrateConnection(prefs);
    if (!prefs?.get) return hydrated;
    for (const key of Object.values(STORAGE_KEYS)) {
      if (key === STORAGE_KEYS.connection) continue;
      const existing = safeStorageGet(key);
      if (existing || Object.prototype.hasOwnProperty.call(memStore, key)) continue;
      try {
        const res = await prefs.get({ key });
        const val = res && typeof res.value === "string" ? res.value : "";
        // A login or explicit clear may finish while the native read is in flight.
        if (val && !Object.prototype.hasOwnProperty.call(memStore, key)) {
          memStore[key] = val;
          try {
            if (typeof localStorage !== "undefined") localStorage.setItem(key, val);
          } catch (_) {}
          hydrated = true;
        }
      } catch (_) {}
    }
    if (hydrated && typeof window !== "undefined" && typeof window.dispatchEvent === "function") {
      try {
        window.dispatchEvent(new CustomEvent("im:config-hydrated"));
      } catch (_) {}
    }
    return hydrated;
  }

  function normalizeServerUrl(raw) {
    if (raw == null) return "";
    let s = String(raw).trim();
    if (!s) return "";
    if (!/^https?:\/\//i.test(s)) {
      if (/^[a-zA-Z0-9.-]+(:\d+)?(\/.*)?$/.test(s)) {
        s = "http://" + s;
      } else {
        return "";
      }
    }
    return s.replace(/\/+$/, "");
  }

  function getStoredServerUrl() {
    return connection?.serverUrl || "";
  }

  function getServerUrl() {
    const stored = getStoredServerUrl();
    if (stored) return stored;
    if (isNative()) return DEFAULT_NATIVE_SERVER_URL;
    return "";
  }

  function setServerUrl(url) {
    const normalized = normalizeServerUrl(url);
    saveConnection(url, normalized === getServerUrl() ? getAuthToken() : "");
    return normalized;
  }

  function getAuthToken() {
    return connection?.authToken || "";
  }

  function setAuthToken(token) {
    saveConnection(getStoredServerUrl(), token);
    return getAuthToken();
  }

  function clearAuthToken() {
    if (!connection) clearDuringHydration = true;
    else setAuthToken("");
  }

  function getDeviceName() {
    const stored = String(safeStorageGet(STORAGE_KEYS.deviceName) || "").trim();
    if (stored) return stored;
    return isNative() ? "Android 手机" : "电脑浏览器";
  }

  function setDeviceName(name) {
    const trimmed = name == null ? "" : String(name).trim().slice(0, 60);
    safeStorageSet(STORAGE_KEYS.deviceName, trimmed);
    return getDeviceName();
  }

  function getAsciiDeviceName() {
    return isNative() ? "Android-App" : "Desktop-Web";
  }

  function getReminderConfig() {
    const rawEnabled = String(safeStorageGet(STORAGE_KEYS.reminderEnabled) || "").toLowerCase();
    const enabled = rawEnabled === "true" || rawEnabled === "1";
    const rawTime = String(safeStorageGet(STORAGE_KEYS.reminderTime) || "").trim();
    const time = /^\d{2}:\d{2}$/.test(rawTime) ? rawTime : "20:00";
    return { enabled, time };
  }

  function setReminderConfig(enabled, hhmm) {
    const flag = Boolean(enabled);
    const time = /^\d{2}:\d{2}$/.test(String(hhmm || "").trim()) ? String(hhmm).trim() : "20:00";
    safeStorageSet(STORAGE_KEYS.reminderEnabled, flag ? "true" : "false");
    safeStorageSet(STORAGE_KEYS.reminderTime, time);
    return { enabled: flag, time };
  }

  function resolveUrl(url) {
    if (typeof url !== "string") return url;
    const base = getServerUrl();
    if (!base) return url;
    if (url.startsWith("/") && !url.startsWith("//")) {
      return base + url;
    }
    return url;
  }

  function isManagedPath(pathStr) {
    return (
      typeof pathStr === "string" &&
      (pathStr.startsWith("/api/") ||
        pathStr.startsWith("/data/") ||
        pathStr.startsWith("/articles/") ||
        pathStr === "/articles")
    );
  }

  function extractManagedPath(urlStr) {
    if (typeof urlStr !== "string") return null;
    if (isManagedPath(urlStr)) return urlStr;

    const origin =
      typeof window !== "undefined" && window.location && window.location.origin && window.location.origin !== "null"
        ? window.location.origin
        : (globalThis.location && globalThis.location.origin && globalThis.location.origin !== "null"
            ? globalThis.location.origin
            : "");
    if (origin && urlStr.startsWith(origin + "/")) {
      const rel = urlStr.slice(origin.length);
      if (isManagedPath(rel)) return rel;
    }

    const base = getServerUrl();
    if (base && urlStr.startsWith(base + "/")) {
      const rel = urlStr.slice(base.length);
      if (isManagedPath(rel)) return rel;
    }
    return null;
  }

  function buildHeadersMap(rawHeaders) {
    const pairs = [];
    if (!rawHeaders) return pairs;
    if (typeof Headers !== "undefined" && rawHeaders instanceof Headers) {
      rawHeaders.forEach((v, k) => pairs.push([k, v]));
    } else if (Array.isArray(rawHeaders)) {
      for (const entry of rawHeaders) {
        if (Array.isArray(entry) && entry.length >= 2) pairs.push([String(entry[0]), String(entry[1])]);
      }
    } else if (typeof rawHeaders === "object") {
      for (const k of Object.keys(rawHeaders)) {
        if (rawHeaders[k] !== undefined) pairs.push([k, String(rawHeaders[k])]);
      }
    }
    return pairs;
  }

  function hasHeader(pairs, targetLower) {
    return pairs.some(([k]) => String(k).toLowerCase() === targetLower);
  }

  function pairsToHeaders(pairs) {
    if (typeof Headers !== "undefined") {
      const h = new Headers();
      for (const [k, v] of pairs) h.set(k, v);
      return h;
    }
    const obj = {};
    for (const [k, v] of pairs) obj[k] = v;
    return obj;
  }

  function rewriteFetchArgs(input, init) {
    const isRequestObj = typeof Request !== "undefined" && input instanceof Request;
    const rawUrl =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.toString()
          : isRequestObj
            ? input.url
            : "";
    const matchedPath = extractManagedPath(rawUrl);
    if (!matchedPath) {
      return { input, init, matched: false, matchedPath: null, targetUrl: rawUrl };
    }

    requireCurrentConnection();
    const base = getServerUrl();
    const targetUrl = base ? base + matchedPath : matchedPath;

    const existingPairs = buildHeadersMap(
      (init && init.headers) || (isRequestObj ? input.headers : null)
    );
    const token = getAuthToken();
    const skipAuth = Boolean(init && init._imSkipAuth);
    let headersChanged = false;

    if (token && !skipAuth && !hasHeader(existingPairs, "authorization")) {
      existingPairs.push(["Authorization", "Bearer " + token]);
      headersChanged = true;
    }
    if (!hasHeader(existingPairs, "x-device-name")) {
      existingPairs.push(["X-Device-Name", getAsciiDeviceName()]);
      headersChanged = true;
    }

    let nextInit = init ? Object.assign({}, init) : {};
    if (Object.prototype.hasOwnProperty.call(nextInit, "_imSkipAuth")) {
      delete nextInit._imSkipAuth;
    }
    if (headersChanged || (init && init.headers)) {
      nextInit.headers = pairsToHeaders(existingPairs);
    }

    let nextInput = input;
    if (isRequestObj) {
      if (targetUrl !== rawUrl) {
        nextInput = new Request(targetUrl, input);
      }
    } else if (typeof input === "string" || input instanceof URL) {
      nextInput = base ? targetUrl : input;
    }

    return {
      input: nextInput,
      init: Object.keys(nextInit).length ? nextInit : init,
      matched: true,
      matchedPath,
      targetUrl,
    };
  }

  function dispatchAuthRequired(detail) {
    const now = Date.now();
    if (now - lastAuthEventAt < AUTH_EVENT_THROTTLE_MS) return;
    lastAuthEventAt = now;
    if (typeof window !== "undefined" && typeof window.dispatchEvent === "function") {
      try {
        window.dispatchEvent(new CustomEvent("im:auth-required", { detail: detail || {} }));
      } catch (_) {}
    }
  }

  const rawFetchRef =
    typeof window !== "undefined" && typeof window.fetch === "function"
      ? window.fetch.bind(window)
      : typeof globalThis.fetch === "function"
        ? globalThis.fetch.bind(globalThis)
        : null;

  function installFetchWrapper() {
    if (!rawFetchRef) return;
    const target = typeof window !== "undefined" ? window : globalThis;
    if (target.fetch && target.fetch.__imWrapped) return;

    const wrappedFetch = async function imWrappedFetch(input, init) {
      // app.js starts loading the first view before the native settings are ready.
      if (isNative()) await readyPromise;
      const rewritten = rewriteFetchArgs(input, init);
      const offline = globalThis.InterviewOffline;
      const canOffline = Boolean(
        isNative() &&
        offline &&
        rewritten.matched &&
        rewritten.matchedPath &&
        rewritten.matchedPath.startsWith("/api/") &&
        !rewritten.matchedPath.startsWith("/api/mobile/login")
      );
      const signal = init?.signal ?? input?.signal;
      const method = (init?.method || input?.method || "GET").toUpperCase();
      if (canOffline && offline.isOfflineMode()) {
        if (signal?.aborted) throw signal.reason || new DOMException("Aborted", "AbortError");
        const localInit = { ...init, method };
        if (typeof Request !== "undefined" && input instanceof Request && !init?.body && input.body) {
          localInit.body = await input.text();
        }
        return offline.handle(rewritten.matchedPath, localInit, rawFetchRef);
      }
      let response;
      try {
        response = await rawFetchRef(rewritten.input, rewritten.init);
      } catch (err) {
        // A failed write may already have committed. Server IDs do not identify
        // the same records locally, so only bootstrap reads may switch stores.
        if (!canOffline || api._connected || method !== "GET" || signal?.aborted || err?.name === "AbortError") throw err;
        try { await offline.ensureBundle(rawFetchRef); } catch (_) { throw err; }
        if (api._connected || signal?.aborted) throw err;
        offline.setOfflineMode(true);
        return offline.handle(rewritten.matchedPath, init, rawFetchRef);
      }
      if (
        rewritten.matched &&
        response &&
        response.status === 401 &&
        isNative() &&
        rewritten.matchedPath &&
        !rewritten.matchedPath.startsWith("/api/mobile/login") &&
        !rewritten.matchedPath.startsWith("/api/mobile/ping")
      ) {
        dispatchAuthRequired({ url: rewritten.targetUrl, path: rewritten.matchedPath, status: 401 });
      }
      return response;
    };
    wrappedFetch.__imWrapped = true;
    target.fetch = wrappedFetch;
    if (globalThis !== target) {
      globalThis.fetch = wrappedFetch;
    }
  }

  async function fetchJsonWithTimeout(url, options, timeoutMs) {
    const ms = timeoutMs || 8000;
    const useFetch = rawFetchRef || globalThis.fetch;
    if (typeof useFetch !== "function") {
      throw new Error("当前环境不支持网络请求");
    }
    const opts = Object.assign({}, options || {});
    let ctrl = null;
    let tid = null;
    if (typeof AbortController !== "undefined" && !opts.signal) {
      ctrl = new AbortController();
      opts.signal = ctrl.signal;
      tid = setTimeout(() => {
        try { ctrl.abort(); } catch (_) {}
      }, ms);
    }
    try {
      const res = await useFetch(url, opts);
      let data = null;
      try { data = await res.json(); } catch (_) { data = null; }
      if (!res.ok) {
        const msg = (data && typeof data.detail === "string" && data.detail) || ("HTTP " + res.status);
        const err = new Error(msg);
        err.status = res.status;
        err.data = data;
        throw err;
      }
      return data;
    } catch (e) {
      if (e && e.name === "AbortError") {
        const err = new Error("连接超时，请检查服务地址和网络");
        err.code = "TIMEOUT";
        throw err;
      }
      throw e;
    } finally {
      if (tid !== null) clearTimeout(tid);
    }
  }

  function resolveEndpointBase(urlOverride) {
    if (urlOverride !== undefined && urlOverride !== null) {
      return normalizeServerUrl(urlOverride);
    }
    return getServerUrl();
  }

  async function pingServer(url) {
    const base = resolveEndpointBase(url);
    const endpoint = (base || "") + "/api/mobile/ping";
    const data = await fetchJsonWithTimeout(
      endpoint,
      {
        method: "GET",
        headers: {
          Accept: "application/json",
          "X-Device-Name": getAsciiDeviceName(),
        },
      },
      url !== undefined ? 7000 : 2200
    );
    return validateService(data);
  }

  function validateService(data) {
    if (data?.ok !== true || data.service !== "interview-memory") {
      throw new Error("该地址未返回有效的面试八股文服务信息");
    }
    return data;
  }

  async function login(url, username, password, options = {}) {
    const base = resolveEndpointBase(url);
    const endpoint = (base || "") + "/api/mobile/login";
    const data = await fetchJsonWithTimeout(
      endpoint,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "X-Device-Name": getAsciiDeviceName(),
        },
        body: JSON.stringify({
          username: String(username || "").trim(),
          password: String(password || ""),
          device_name: String(options.deviceName || "").trim().slice(0, 60) || getDeviceName(),
        }),
      },
      8000
    );
    if (!data?.token && data?.auth_required !== false) throw new Error("登录未返回有效令牌");
    if (options.persist !== false && base === getServerUrl()) setAuthToken(data.token || "");
    return data;
  }

  async function checkHealth(url, tokenOverride) {
    const base = resolveEndpointBase(url);
    const endpoint = (base || "") + "/api/mobile/health";
    const headers = {
      Accept: "application/json",
      "X-Device-Name": getAsciiDeviceName(),
    };
    const token = tokenOverride === undefined
      ? (base === getServerUrl() ? getAuthToken() : "")
      : tokenOverride;
    if (token) headers.Authorization = "Bearer " + token;
    return validateService(await fetchJsonWithTimeout(endpoint, { method: "GET", headers }, 8000));
  }

  async function fetchSyncProgress() {
    requireCurrentConnection();
    const endpoint = resolveUrl("/api/sync/progress");
    const headers = {
      Accept: "application/json",
      "X-Device-Name": getAsciiDeviceName(),
    };
    const token = getAuthToken();
    if (token) headers.Authorization = "Bearer " + token;
    return fetchJsonWithTimeout(endpoint, { method: "GET", headers }, 8000);
  }

  // Only one write per server/scope may be in flight. Other scopes are independent.
  const progressWrites = new Map();
  async function saveSyncProgress(scope, payload) {
    requireCurrentConnection();
    const key = encodeURIComponent(String(scope || "memorize"));
    const path = "/api/sync/progress/" + key;
    const endpoint = resolveUrl(path);
    const headers = {
      "Content-Type": "application/json",
      Accept: "application/json",
      "X-Device-Name": getAsciiDeviceName(),
    };
    const token = getAuthToken();
    if (token) headers.Authorization = "Bearer " + token;
    const body = JSON.stringify({
      payload: payload || {},
      device_name: getDeviceName(),
      client_updated_at: new Date().toISOString(),
    });
    const previous = progressWrites.get(endpoint);
    const write = (async () => {
      if (previous) {
        await previous.catch(() => {});
        requireCurrentConnection();
        if (progressWrites.get(endpoint) !== write) throw new Error("已有更新的学习进度待保存");
        if (endpoint !== resolveUrl(path) || token !== getAuthToken()) {
          throw new Error("连接已切换，已取消旧进度保存");
        }
      }
      return fetchJsonWithTimeout(endpoint, { method: "PUT", headers, body }, 8000);
    })();
    progressWrites.set(endpoint, write);
    try {
      return await write;
    } finally {
      if (progressWrites.get(endpoint) === write) progressWrites.delete(endpoint);
    }
  }

  function showToast(msg, durationMs) {
    if (typeof document === "undefined" || !document.body) return;
    let el = document.getElementById("imToast");
    if (!el) {
      el = document.createElement("div");
      el.id = "imToast";
      el.className = "im-toast";
      el.setAttribute("role", "status");
      el.setAttribute("aria-live", "polite");
      document.body.appendChild(el);
    }
    el.textContent = String(msg == null ? "" : msg);
    el.classList.add("show");
    clearTimeout(el._imTid);
    el._imTid = setTimeout(() => {
      el.classList.remove("show");
    }, typeof durationMs === "number" && durationMs > 0 ? durationMs : 2200);
  }

  function blobToBase64(blob) {
    return new Promise((resolve, reject) => {
      if (typeof FileReader === "undefined") {
        reject(new Error("FileReader 不可用"));
        return;
      }
      const reader = new FileReader();
      reader.onloadend = () => {
        const result = String(reader.result || "");
        const comma = result.indexOf(",");
        resolve(comma >= 0 ? result.slice(comma + 1) : result);
      };
      reader.onerror = () => reject(reader.error || new Error("读取导出文件失败"));
      reader.readAsDataURL(blob);
    });
  }

  async function exportFile(apiPath, filename, mimeType) {
    const safeName = String(filename || "export.bin").replace(/[\\/:*?"<>|]/g, "_");
    const useFetch = globalThis.fetch;
    const res = await useFetch(apiPath);
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error((data && data.detail) || ("HTTP " + res.status));
    }
    const exportCount =
      res.headers && typeof res.headers.get === "function"
        ? res.headers.get("X-Export-Count")
        : null;
    if (exportCount === "0") {
      return { ok: false, empty: true };
    }
    const rawBlob = await res.blob();
    const blob =
      mimeType && typeof Blob !== "undefined" && !(rawBlob && rawBlob.type)
        ? new Blob([rawBlob], { type: mimeType })
        : rawBlob;

    const fsPlugin = getPlugin("Filesystem");
    const sharePlugin = getPlugin("Share");
    if (
      isNative() &&
      fsPlugin &&
      typeof fsPlugin.writeFile === "function" &&
      sharePlugin &&
      typeof sharePlugin.share === "function"
    ) {
      const base64Data = await blobToBase64(blob);
      const written = await fsPlugin.writeFile({
        path: safeName,
        data: base64Data,
        directory: "CACHE",
      });
      let fileUri = written && written.uri ? written.uri : "";
      if (!fileUri && typeof fsPlugin.getUri === "function") {
        const uriRes = await fsPlugin.getUri({ path: safeName, directory: "CACHE" });
        fileUri = uriRes && uriRes.uri ? uriRes.uri : "";
      }
      await sharePlugin.share({
        title: safeName,
        text: "面试八股文导出文件",
        url: fileUri,
        dialogTitle: "保存或分享文件",
      });
      showToast("已导出：" + safeName);
      return { ok: true, shared: true, uri: fileUri };
    }

    if (typeof document !== "undefined" && typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = objUrl;
      a.download = safeName;
      try {
        document.body.appendChild(a);
        a.click();
      } finally {
        if (typeof a.remove === "function") a.remove();
        URL.revokeObjectURL(objUrl);
      }
      return { ok: true, shared: false };
    }

    if (typeof window !== "undefined" && typeof window.open === "function") {
      window.open(resolveUrl(apiPath), "_blank", "noopener");
    }
    return { ok: true, shared: false };
  }

  function hapticLight() {
    if (!isNative()) return;
    const haptics = getPlugin("Haptics");
    if (!haptics || typeof haptics.impact !== "function") return;
    try {
      Promise.resolve(haptics.impact({ style: "LIGHT" })).catch(() => {});
    } catch (_) {}
  }

  async function scheduleDailyReminder(enabled, hhmm, dueCount) {
    const cfg = setReminderConfig(enabled, hhmm);
    if (!isNative()) {
      return { supported: false, enabled: cfg.enabled, time: cfg.time };
    }
    const ln = getPlugin("LocalNotifications");
    if (!ln || typeof ln.schedule !== "function") {
      return { supported: false, enabled: cfg.enabled, time: cfg.time };
    }
    try {
      if (typeof ln.cancel === "function") {
        await ln.cancel({ notifications: [{ id: DAILY_REMINDER_ID }] });
      }
    } catch (_) {}

    if (!cfg.enabled) {
      return { supported: true, enabled: false, time: cfg.time };
    }

    try {
      let perm = typeof ln.checkPermissions === "function" ? await ln.checkPermissions() : { display: "granted" };
      if (!perm || perm.display !== "granted") {
        if (typeof ln.requestPermissions === "function") {
          perm = await ln.requestPermissions();
        }
      }
      if (!perm || perm.display !== "granted") {
        setReminderConfig(false, cfg.time);
        showToast("未获得通知权限，请在系统设置中开启");
        return { supported: true, enabled: false, denied: true, time: cfg.time };
      }

      const parts = cfg.time.split(":");
      const hour = Math.max(0, Math.min(23, parseInt(parts[0], 10)));
      const minute = Math.max(0, Math.min(59, parseInt(parts[1], 10) || 0));
      const due = typeof dueCount === "number" && dueCount > 0 ? dueCount : 0;
      const body =
        due > 0
          ? "今日还有 " + due + " 道待复习题目，趁记忆还在快去巩固吧！"
          : "每天巩固几道面试题，把短期记忆变成长期实力！";

      await ln.schedule({
        notifications: [
          {
            id: DAILY_REMINDER_ID,
            title: "面试八股文 · 每日复习提醒",
            body,
            schedule: {
              on: { hour, minute },
              repeats: true,
              allowWhileIdle: true,
            },
          },
        ],
      });
      return { supported: true, enabled: true, time: cfg.time, hour, minute };
    } catch (e) {
      return { supported: true, enabled: false, error: (e && e.message) || String(e), time: cfg.time };
    }
  }

  async function notifyPomodoroDone(kind, minutes) {
    if (!isNative()) return;
    const ln = getPlugin("LocalNotifications");
    if (!ln || typeof ln.schedule !== "function") return;
    try {
      if (typeof ln.checkPermissions === "function") {
        const perm = await ln.checkPermissions();
        if (!perm || perm.display !== "granted") return;
      }
      const isFocus = kind === "focus";
      const mins = Math.max(1, Math.round(Number(minutes) || 25));
      await ln.schedule({
        notifications: [
          {
            id: POMODORO_NOTIFY_ID,
            title: isFocus ? "🍅 番茄专注已完成" : "☕ 休息时间结束",
            body: isFocus
              ? "刚刚专注了 " + mins + " 分钟，起来活动一下吧！"
              : "休息完毕，准备开启下一轮专注！",
            schedule: { at: new Date(Date.now() + 250) },
          },
        ],
      });
    } catch (_) {}
  }

  function configureStatusBar() {
    if (!isNative()) return;
    const sb = getPlugin("StatusBar");
    if (!sb) return;
    try {
      if (typeof sb.setBackgroundColor === "function") {
        Promise.resolve(sb.setBackgroundColor({ color: "#ffffff" })).catch(() => {});
      }
      if (typeof sb.setStyle === "function") {
        // LIGHT 表示浅色状态栏底色搭配深色文字图标（与白色顶栏无缝融合）
        Promise.resolve(sb.setStyle({ style: "LIGHT" })).catch(() => {});
      }
    } catch (_) {}
  }

  function emitSyncRefresh(force) {
    const now = Date.now();
    if (!force && now - lastSyncRefreshAt < SYNC_REFRESH_THROTTLE_MS) return false;
    lastSyncRefreshAt = now;
    if (typeof window !== "undefined" && typeof window.dispatchEvent === "function") {
      try {
        window.dispatchEvent(new CustomEvent("im:sync-refresh", { detail: { ts: now } }));
      } catch (_) {}
    }
    return true;
  }

  function isElementOpen(el) {
    if (!el) return false;
    return (
      el.classList.contains("show") ||
      el.classList.contains("open") ||
      (el.style && el.style.display === "flex")
    );
  }

  function handleBackButton() {
    if (typeof document === "undefined") return;
    const appPlugin = getPlugin("App");

    // 1. 移动端连接弹窗
    const connectModal = document.getElementById("mobileConnectModal");
    if (isElementOpen(connectModal)) {
      if (api._connected || connectModal.dataset.dismissible === "true") {
        const closeBtn = document.getElementById("mcClose");
        if (closeBtn) closeBtn.click();
        else {
          connectModal.classList.remove("show");
          connectModal.style.display = "none";
          const mask = document.getElementById("mcMask");
          if (mask) mask.classList.remove("show");
        }
        return;
      }
      // 未连接时允许双击退出，避免卡死在首屏弹窗
    } else {
      // 2. 题目详情抽屉
      const drawer = document.getElementById("detailDrawer");
      if (isElementOpen(drawer)) {
        const closeBtn = document.getElementById("drawerClose");
        if (closeBtn) closeBtn.click();
        return;
      }

      // 3. 添加题目弹窗
      const addModal = document.getElementById("addModal");
      if (isElementOpen(addModal)) {
        const closeBtn = document.getElementById("addClose");
        if (closeBtn) closeBtn.click();
        return;
      }

      // 4. 顶部移动端下拉菜单
      const mobileMenu = document.getElementById("mobileMenu");
      const menuOpen =
        mobileMenu &&
        (Boolean(mobileMenu.open) ||
          (typeof mobileMenu.hasAttribute === "function" && mobileMenu.hasAttribute("open")));
      if (menuOpen) {
        if (typeof mobileMenu.removeAttribute === "function") mobileMenu.removeAttribute("open");
        mobileMenu.open = false;
        return;
      }

      // 5. 题库分类内部 -> 返回分类列表
      const bankView = document.getElementById("bank");
      const bankCatHeader = document.getElementById("bankCatHeader");
      if (
        bankView &&
        bankView.classList.contains("active") &&
        bankCatHeader &&
        bankCatHeader.style.display !== "none"
      ) {
        const backBtn = document.getElementById("bankCatBack");
        if (backBtn) {
          backBtn.click();
          return;
        }
      }

      // 5b. 刷题会话页 -> 返回刷题配置页
      const practiceSession = document.getElementById("practiceSession");
      if (practiceSession && practiceSession.classList.contains("active")) {
        const exitBtn = document.getElementById("pmExit");
        if (exitBtn) {
          exitBtn.click();
          return;
        }
      }

      // 6. 非题库首页 -> 回到题库首页
      if (bankView && !bankView.classList.contains("active")) {
        if (typeof globalThis.switchView === "function") {
          globalThis.switchView("bank");
        } else {
          const bankNavBtn = document.querySelector('button[data-view="bank"]');
          if (bankNavBtn) bankNavBtn.click();
        }
        return;
      }
    }

    // 7. 根页面双击退出
    const now = Date.now();
    if (now - lastBackPressAt < 2000) {
      if (appPlugin && typeof appPlugin.exitApp === "function") {
        appPlugin.exitApp();
      }
      return;
    }
    lastBackPressAt = now;
    showToast("再按一次退出应用", 1800);
  }

  function setupNativeLifecycle() {
    if (typeof document !== "undefined") {
      const applyBodyClass = () => {
        if (isNative()) {
          if (document.documentElement) document.documentElement.classList.add("is-native-app");
          if (document.body) document.body.classList.add("is-native-app");
        }
      };
      if (document.body) applyBodyClass();
      else document.addEventListener("DOMContentLoaded", applyBodyClass, { once: true });

      document.addEventListener("visibilitychange", () => {
        if (document.visibilityState === "visible" && Date.now() - bootTime > 2500) {
          emitSyncRefresh(false);
        }
      });
    }

    if (!isNative()) return;

    configureStatusBar();

    const appPlugin = getPlugin("App");
    if (appPlugin && typeof appPlugin.addListener === "function") {
      try {
        Promise.resolve(appPlugin.addListener("backButton", handleBackButton)).catch(() => {});
        Promise.resolve(
          appPlugin.addListener("appStateChange", (state) => {
            if (state && state.isActive) {
              emitSyncRefresh(false);
            }
          })
        ).catch(() => {});
      } catch (_) {}
    }
  }

  const readyPromise = hydrateFromPreferences().catch(() => false);

  const api = {
    DEFAULT_NATIVE_SERVER_URL,
    STORAGE_KEYS,
    _connected: false,
    ready: readyPromise,
    isNative,
    normalizeServerUrl,
    getStoredServerUrl,
    getServerUrl,
    saveConnection,
    setServerUrl,
    getAuthToken,
    setAuthToken,
    clearAuthToken,
    getDeviceName,
    setDeviceName,
    getAsciiDeviceName,
    getReminderConfig,
    setReminderConfig,
    resolveUrl,
    rewriteFetchArgs,
    pingServer,
    login,
    checkHealth,
    fetchSyncProgress,
    saveSyncProgress,
    exportFile,
    hapticLight,
    scheduleDailyReminder,
    notifyPomodoroDone,
    showToast,
    configureStatusBar,
    hydrateFromPreferences,
    emitSyncRefresh,
    handleBackButton,
  };

  if (typeof window !== "undefined") {
    window.InterviewMobile = api;
    if (!isNative() && typeof window.addEventListener === "function") {
      window.addEventListener("storage", event => {
        if (event.key === STORAGE_KEYS.connection || event.key === null) syncDesktopConnection();
      });
    }
  }
  globalThis.InterviewMobile = api;

  installFetchWrapper();
  setupNativeLifecycle();
})();
