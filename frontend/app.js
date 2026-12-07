'use strict';

const $ = (id) => document.getElementById(id);
const el = {
  title: $('app-title'), school: $('school-name'), map: $('map-btn'),
  status: $('status-text'), dot: $('status-dot'), banner: $('banner'),
  messages: $('messages'), input: $('query-input'), form: $('ask-form'),
  send: $('send-btn'), stop: $('stop-btn'), count: $('char-count'), dialog: $('service-dialog'),
};
const emptyTemplate = $('empty-state').cloneNode(true);
const SESSION_KEY = 'rag_session_id';
const HISTORY_KEY = 'rag_ui_history_v2';
const DRAFT_KEY = 'rag_ui_draft';
let sessionId = storageGet(SESSION_KEY) || '';
let transcript = [];
let activeRequest = null;
let chatEpoch = 0;
let knowledgeReady = false;
let answerIssue = false;
let mapUrl = '';
let toastTimer;

const ICON_PATHS = {
  plus: '<path d="M12 5v14M5 12h14"/>',
  chat: '<path d="M5 4h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-6 3V6a2 2 0 0 1 2-2Z"/><path d="M7 9h10M7 13h6"/>',
  message: '<path d="M4 4h16v13H9l-5 4V4Z"/>',
  calendar: '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v4M17 3v4M3 11h18M7 15h3M14 15h3"/>',
  map: '<path d="m3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3V6ZM9 3v15M15 6v15"/>',
  sparkles: '<path d="m12 3 2.4 6.6L21 12l-6.6 2.4L12 21l-2.4-6.6L3 12l6.6-2.4L12 3ZM20 2v4M18 4h4"/>',
  shield: '<path d="m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6l8-3Z"/><path d="m8 12 3 3 5-6"/>',
  refresh: '<path d="M20 7v5h-5M4 17v-5h5"/><path d="M5.2 8a7 7 0 0 1 11.5-3L20 8M4 16l3.3 3A7 7 0 0 0 18.8 16"/>',
  book: '<path d="M12 5c-3-2-6-2-9-1v15c3-1 6-1 9 1 3-2 6-2 9-1V4c-3-1-6-1-9 1ZM12 5v15"/>',
  compass: '<circle cx="12" cy="12" r="9"/><path d="m16 8-3 5-5 3 3-5 5-3Z"/>',
  'arrow-up': '<path d="M12 19V5m-6 6 6-6 6 6"/>',
  'arrow-right': '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  stop: '<rect x="5" y="5" width="14" height="14" rx="2"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  copy: '<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M15 8V3H3v13h5"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  card: '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="M3 10h18M7 15h4"/>',
  home: '<path d="m3 10 9-7 9 7v11h-6v-8H9v8H3V10Z"/>',
};
function icon(name) {
  const span = document.createElement('span');
  span.setAttribute('aria-hidden', 'true');
  // Only local, fixed SVG paths reach innerHTML. User/model text is always rendered as text nodes.
  span.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${ICON_PATHS[name] || ICON_PATHS.chat}</svg>`;
  return span;
}
function paintIcons(root = document) {
  root.querySelectorAll('[data-icon]').forEach((node) => node.replaceChildren(icon(node.dataset.icon)));
}
function node(tag, className, text) {
  const result = document.createElement(tag);
  if (className) result.className = className;
  if (text !== undefined) result.textContent = String(text);
  return result;
}
function storageGet(key) { try { return sessionStorage.getItem(key); } catch (_) { return null; } }
function storageSet(key, value) { try { if (value) sessionStorage.setItem(key, value); else sessionStorage.removeItem(key); } catch (_) { /* The current conversation still works in memory. */ } }
function setSessionId(id) { sessionId = id || ''; storageSet(SESSION_KEY, sessionId); }
function saveTranscript() { storageSet(HISTORY_KEY, JSON.stringify(transcript.slice(-40))); }
function showToast(message) {
  clearTimeout(toastTimer);
  $('toast').textContent = message;
  $('toast').classList.remove('hidden');
  toastTimer = setTimeout(() => $('toast').classList.add('hidden'), 2600);
}
function setStatus(text, kind) { el.status.textContent = text; el.dot.className = `dot ${kind || ''}`; }
function showBanner(text, kind = 'warn') { el.banner.textContent = text; el.banner.className = `banner ${kind}`; }
function nearBottom() { return el.messages.scrollHeight - el.messages.scrollTop - el.messages.clientHeight < 160; }
function scrollBottom() { el.messages.scrollTop = el.messages.scrollHeight; }
function safeUrl(value) {
  if (typeof value !== 'string' || !value.trim()) return '';
  try { const url = new URL(value, location.origin); return ['http:', 'https:'].includes(url.protocol) ? url.href : ''; } catch (_) { return ''; }
}

// A deliberately small Markdown subset, rendered with DOM APIs rather than untrusted HTML.
function appendInline(parent, text) {
  const pattern = /\*\*([^*\n]+)\*\*|`([^`\n]+)`|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g;
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    parent.append(document.createTextNode(text.slice(cursor, match.index)));
    if (match[1]) parent.append(node('strong', '', match[1]));
    else if (match[2]) parent.append(node('code', '', match[2]));
    else {
      const link = node('a', '', match[3]); link.href = safeUrl(match[4]);
      link.target = '_blank'; link.rel = 'noopener noreferrer'; parent.append(link);
    }
    cursor = match.index + match[0].length;
  }
  parent.append(document.createTextNode(text.slice(cursor)));
}
function renderMarkdown(text) {
  const container = node('div', 'answer-text');
  let paragraph = []; let list = null; let code = null;
  const flush = () => { if (paragraph.length) { const p = node('p'); appendInline(p, paragraph.join('\n')); container.append(p); paragraph = []; } };
  for (const line of String(text || '').replace(/\r\n?/g, '\n').split('\n')) {
    if (/^\s*```/.test(line)) { flush(); list = null; if (code) code = null; else { const pre = node('pre'); code = node('code'); pre.append(code); container.append(pre); } continue; }
    if (code) { code.textContent += `${line}\n`; continue; }
    if (!line.trim()) { flush(); list = null; continue; }
    const heading = line.match(/^#{1,6}\s+(.+)$/);
    const bullet = line.match(/^\s*([-*+]\s+|\d+[.)、]\s*)(.+)$/);
    if (heading) { flush(); list = null; const h = node('h3'); appendInline(h, heading[1]); container.append(h); }
    else if (bullet) {
      flush(); const type = /^\d/.test(bullet[1]) ? 'OL' : 'UL';
      if (!list || list.tagName !== type) { list = node(type.toLowerCase()); container.append(list); }
      const item = node('li'); appendInline(item, bullet[2]); list.append(item);
    } else { list = null; paragraph.push(line); }
  }
  flush(); return container;
}

function frame(role, createdAt) {
  const wrap = node('article', `msg ${role}`);
  const meta = node('div', 'message-meta');
  meta.append(node('span', 'avatar', '问'), node('span', '', '校园助手'));
  const time = node('time', 'message-time');
  const date = new Date(createdAt || Date.now());
  if (!Number.isNaN(date.getTime())) { time.dateTime = date.toISOString(); time.textContent = date.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' }); }
  meta.append(time); wrap.append(meta);
  const bubble = node('div', 'bubble'); wrap.append(bubble);
  return { wrap, bubble };
}
function renderSources(hits, expanded) {
  const details = node('details', 'sources'); details.open = expanded;
  const summary = node('summary'); summary.append(icon('book'), document.createTextNode(`查看回答依据 · ${hits.length} 条资料`)); details.append(summary);
  hits.forEach((hit, index) => {
    const card = node('div', 'hit'); const head = node('div', 'hit-head');
    head.append(node('span', 'source-index', String(index + 1).padStart(2, '0')), node('h3', 'hit-q', hit.question || '参考资料'));
    card.append(head, node('p', 'hit-a', hit.answer || ''));
    const meta = node('div', 'source-meta');
    if (hit.document_source) meta.append(node('span', '', hit.document_source));
    if (hit.updated) meta.append(node('span', '', `更新于 ${hit.updated}`));
    const url = safeUrl(hit.url);
    if (url) { const link = node('a', '', '查看原始来源 ↗'); link.href = url; link.target = '_blank'; link.rel = 'noopener noreferrer'; meta.append(link); }
    if (meta.childNodes.length) card.append(meta);
    details.append(card);
  });
  return details;
}
async function copyAnswer(button, text) {
  try {
    if (!navigator.clipboard?.writeText) throw new Error('Clipboard unavailable');
    await navigator.clipboard.writeText(text);
    button.replaceChildren(icon('check'), document.createTextNode('已复制'));
    setTimeout(() => button.replaceChildren(icon('copy'), document.createTextNode('复制回答')), 1800);
  } catch (_) { showToast('暂时无法复制，请选中回答文字手动复制。'); }
}
function renderEntry(entry) {
  $('empty-state')?.remove();
  el.messages.parentElement.classList.remove('is-empty');
  const follow = nearBottom();
  const { wrap, bubble } = frame(entry.role, entry.createdAt);
  if (entry.role === 'user') bubble.textContent = entry.text || '';
  else if (entry.status === 'error') {
    bubble.classList.add('error');
    bubble.append(node('h3', 'error-title', '这次暂时没能回答'), node('p', 'error-message', entry.message));
    const actions = node('div', 'message-actions'); const retry = node('button', 'retry-btn'); retry.type = 'button';
    retry.append(icon('refresh'), document.createTextNode('重新提问')); retry.addEventListener('click', () => ask(entry.query)); actions.append(retry); bubble.append(actions);
  } else if (entry.status === 'cancelled') bubble.append(node('p', 'cancelled', entry.message));
  else {
    const data = entry.payload || {};
    if (data.rewritten && data.search_query) bubble.append(node('div', 'rewrite-hint', `结合上文理解为：${data.search_query}`));
    const label = node('div', 'response-label');
    const labelText = data.clarification_required ? '需要再了解一点' : data.decision_reason === 'outside_school' ? '资料适用范围' : data.matched ? '来自校园资料' : '暂未找到适用资料';
    label.append(icon(data.clarification_required ? 'message' : 'shield'), document.createTextNode(labelText)); bubble.append(label);
    const hits = Array.isArray(data.hits) ? data.hits.filter((hit) => hit && typeof hit === 'object').slice(0, 10) : [];
    const answer = data.answer || (hits.length ? '' : '目前没有找到能解答这个问题的资料。可以补充具体场景，或换个说法再问。');
    if (answer) bubble.append(renderMarkdown(answer));
    if (data.generation_error) bubble.append(node('div', 'gen-warn', '回答生成暂时不可用。下方保留了检索到的原始资料，供你核对。'));
    if (hits.length) bubble.append(renderSources(hits, !answer));
    if (answer) {
      const actions = node('div', 'message-actions'); const copy = node('button', 'copy-btn'); copy.type = 'button';
      copy.append(icon('copy'), document.createTextNode('复制回答')); copy.addEventListener('click', () => copyAnswer(copy, answer)); actions.append(copy);
      if (data.generated) actions.append(node('span', '', '请结合原始通知核对关键信息'));
      bubble.append(actions);
    }
  }
  el.messages.append(wrap); if (follow) scrollBottom(); return wrap;
}
function addEntry(entry) {
  const record = { ...entry, createdAt: Date.now() }; transcript.push(record);
  transcript = transcript.slice(-40); saveTranscript(); return renderEntry(record);
}
function addTyping() {
  const { wrap, bubble } = frame('bot'); wrap.id = 'typing-msg';
  const dots = node('span', 'typing'); dots.setAttribute('aria-hidden', 'true'); dots.append(node('i'), node('i'), node('i'));
  bubble.append(dots, node('span', 'typing-hint', '正在查找资料并组织回答…')); el.messages.append(wrap); scrollBottom(); return wrap;
}
function updateComposer() {
  el.input.style.height = 'auto'; el.input.style.height = `${Math.min(160, Math.max(35, el.input.scrollHeight))}px`;
  el.count.textContent = `${el.input.value.length} / 1000`;
  el.send.disabled = Boolean(activeRequest) || !el.input.value.trim();
  el.stop.classList.toggle('hidden', !activeRequest); el.send.classList.toggle('hidden', Boolean(activeRequest));
  el.form.setAttribute('aria-busy', String(Boolean(activeRequest)));
  document.querySelectorAll('.retry-btn').forEach((button) => { button.disabled = Boolean(activeRequest); });
}
function errorMessage(status, detail) {
  if ([502, 503, 504].includes(status)) return '回答服务暂时不可用，请稍后重试；如果持续出现，请联系管理员。';
  if (status === 429) return '提问有些频繁，稍等一会儿再试。';
  if (status >= 500) return '服务暂时遇到了问题，请稍后重试。';
  return typeof detail === 'string' ? detail : '请求未能完成，请检查问题内容后重试。';
}
async function ask(rawQuery) {
  const query = String(rawQuery || '').trim();
  if (!query || activeRequest) return;
  const ctx = { controller: new AbortController(), epoch: chatEpoch, timedOut: false };
  activeRequest = ctx; addEntry({ role: 'user', text: query });
  el.input.value = ''; storageSet(DRAFT_KEY, ''); updateComposer(); scrollBottom();
  const typing = addTyping();
  const timeout = setTimeout(() => { ctx.timedOut = true; ctx.controller.abort(); }, 90000);
  try {
    const resp = await fetch('/ask', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: ctx.controller.signal,
      body: JSON.stringify({ query, keep_history: true, session_id: sessionId || null }),
    });
    if (ctx.epoch !== chatEpoch || activeRequest !== ctx) return;
    let data;
    try { data = await resp.json(); } catch (_) { throw new Error('Invalid server response'); }
    if (ctx.epoch !== chatEpoch || activeRequest !== ctx) return;
    if (!resp.ok) {
      answerIssue = true;
      addEntry({ role: 'bot', status: 'error', query, message: errorMessage(resp.status, data.detail) });
      setStatus('知识库就绪 · 回答异常', 'warn');
      showBanner('回答服务暂时不可用。可以稍后重试，本次问题未获得回答。');
      return;
    }
    if (typeof data !== 'object' || data === null || !Array.isArray(data.hits)) throw new Error('Invalid server response');
    if (data.session_id) setSessionId(data.session_id);
    addEntry({ role: 'bot', status: 'success', payload: data, query });
    if (data.matched && !data.generation_error) {
      answerIssue = false; el.banner.classList.add('hidden');
      setStatus(knowledgeReady ? '知识库就绪' : '已收到回答', 'ok');
    } else if (data.generation_error) {
      answerIssue = true; setStatus('知识库就绪 · 回答异常', 'warn');
      showBanner('回答生成暂时不可用，可展开资料查看原文。');
    }
  } catch (err) {
    if (ctx.epoch !== chatEpoch || activeRequest !== ctx) return;
    if (err.name === 'AbortError' && !ctx.timedOut) addEntry({ role: 'bot', status: 'cancelled', message: '已停止等待本次回答，可以继续提问。' });
    else {
      const message = ctx.timedOut ? '等待回答超时了，请稍后重试。' : '暂时无法取得完整回答，请检查连接后重试。';
      addEntry({ role: 'bot', status: 'error', query, message });
      answerIssue = true; setStatus('连接或回答异常', 'warn'); showBanner(message);
    }
  } finally {
    clearTimeout(timeout); typing.remove();
    if (activeRequest === ctx) { activeRequest = null; updateComposer(); el.input.focus(); }
  }
}

const SUGGESTIONS = [
  { icon: 'book', title: '选课安排', query: '每学期什么时候选课？在哪个网址选？' },
  { icon: 'home', title: '宿舍洗衣', query: '宿舍的洗衣机怎么用？' },
  { icon: 'card', title: '校园卡补办', query: '校园卡遗失后如何挂失与补办？' },
  { icon: 'calendar', title: '图书馆借阅', query: '图书馆一次最多能借几本书，期限是多久？' },
];
function initSuggestions() {
  const box = $('suggestions'); if (!box) return;
  box.replaceChildren();
  SUGGESTIONS.forEach((item) => {
    const button = node('button', 'suggestion'); button.type = 'button';
    const symbol = node('span', 'suggestion-icon'); symbol.append(icon(item.icon));
    button.append(symbol, node('span', 'suggestion-label', item.title));
    button.addEventListener('click', () => ask(item.query)); box.append(button);
  });
}
function startNewChat() {
  const oldId = sessionId; chatEpoch += 1;
  activeRequest?.controller.abort(); activeRequest = null; setSessionId(''); transcript = []; storageSet(HISTORY_KEY, ''); storageSet(DRAFT_KEY, '');
  el.messages.replaceChildren(emptyTemplate.cloneNode(true)); paintIcons(el.messages); initSuggestions();
  el.messages.parentElement.classList.add('is-empty');
  el.input.value = ''; updateComposer(); el.messages.scrollTop = 0; el.input.focus();
  if (oldId) fetch('/session/reset', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: oldId }) }).catch(() => {});
}
function restoreConversation() {
  try {
    const saved = JSON.parse(storageGet(HISTORY_KEY) || '[]');
    if (!Array.isArray(saved)) return;
    transcript = saved.filter((entry) => entry && ['user', 'bot'].includes(entry.role) &&
      (entry.role === 'user' ? typeof entry.text === 'string' : ['success', 'error', 'cancelled'].includes(entry.status))).slice(-40);
    transcript.forEach(renderEntry);
    if (transcript.length) scrollBottom(); else el.messages.scrollTop = 0;
  } catch (_) { transcript = []; storageSet(HISTORY_KEY, ''); }
}
function showServiceDialog() {
  if (!el.dialog.open) {
    el.dialog.showModal();
    document.dispatchEvent(new CustomEvent('campus-open'));
  }
}
async function loadUiConfig() {
  try {
    const response = await fetch('/ui-config'); if (!response.ok) throw new Error('Unavailable');
    const cfg = await response.json();
    if (cfg.title) { el.title.textContent = cfg.title; document.title = cfg.title; }
    if (cfg.school) el.school.textContent = cfg.school;
    mapUrl = safeUrl(cfg.map_url);
    if (mapUrl) { el.map.href = mapUrl; el.map.classList.remove('disabled'); el.map.removeAttribute('aria-disabled'); el.map.querySelector('.nav-tag').textContent = '↗'; }
  } catch (_) { /* The page remains usable when optional settings cannot be loaded. */ }
}
async function checkHealth() {
  try {
    const response = await fetch('/health'); if (!response.ok) throw new Error('Unavailable');
    const h = await response.json(); knowledgeReady = h.ready === true;
    if (Number.isInteger(h.knowledge_count)) $('knowledge-count').textContent = `${h.knowledge_count} 条知识`;
    if (knowledgeReady) {
      setStatus(answerIssue ? '知识库就绪 · 回答异常' : '知识库就绪', answerIssue ? 'warn' : 'ok');
      if (!answerIssue) el.banner.classList.add('hidden');
    } else { setStatus('知识库暂未就绪', 'warn'); showBanner('知识库暂未就绪，请稍后重试或联系管理员。'); }
  } catch (_) { knowledgeReady = false; setStatus('知识库连接失败', 'err'); showBanner('暂时连接不到校园助手，请检查网络或联系管理员。', 'err'); }
}
function init() {
  paintIcons(); initSuggestions(); restoreConversation();
  el.input.value = (storageGet(DRAFT_KEY) || '').slice(0, 1000); updateComposer();
  el.form.addEventListener('submit', (event) => { event.preventDefault(); ask(el.input.value); });
  el.input.addEventListener('input', () => { storageSet(DRAFT_KEY, el.input.value); updateComposer(); });
  el.input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) { event.preventDefault(); ask(el.input.value); }
  });
  $('new-chat-btn').addEventListener('click', startNewChat); $('mobile-new-btn').addEventListener('click', startNewChat);
  $('schedule-btn').addEventListener('click', showServiceDialog);
  el.stop.addEventListener('click', () => activeRequest?.controller.abort());
  el.map.addEventListener('click', (event) => { if (!mapUrl) { event.preventDefault(); showToast('校园地图暂未配置，请联系管理员。'); } });
  $('status-btn').addEventListener('click', checkHealth);
  loadUiConfig(); checkHealth(); setInterval(checkHealth, 30000);
}
document.addEventListener('DOMContentLoaded', init);
