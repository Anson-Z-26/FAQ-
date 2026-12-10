'use strict';

// 独立于问答状态：账号密码、学校会话及课表均不进入聊天、模型或 Web Storage。
(() => {
  const get = (id) => document.getElementById(id);
  const dialog = get('service-dialog');
  get('campus-http-warning').classList.toggle('hidden', location.protocol !== 'http:' || ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname));
  const login = get('campus-login');
  const password = get('campus-password');
  const challenge = get('campus-captcha');
  const connected = get('campus-connected');
  const message = get('campus-message');
  const results = get('campus-courses');
  const thumb = get('campus-slider-thumb');
  const piece = get('campus-puzzle-piece');
  const background = get('campus-puzzle-bg');
  const reconnect = get('campus-reconnect');
  const reauth = get('campus-reauth');
  const reauthValue = get('campus-reauth-value');
  const reauthSend = get('campus-reauth-send');
  const reauthAck = get('campus-reauth-ack');
  let reauthKind = '';
  let sendAfter = 0;
  let codeTimer;
  let codeChannel = '验证码';
  let controller = null;
  let version = 0;
  let busy = false;
  let dragging = null;
  let canDrag = false;
  let timeout;
  let timetable = null;
  let selectedWeek = 0;

  function say(text, error = false) {
    message.textContent = text;
    message.classList.toggle('campus-error', error);
  }
  function setBusy(value) {
    busy = value;
    dialog.setAttribute('aria-busy', String(value));
    dialog.querySelectorAll('.campus-form input,.campus-form button,#campus-refresh-captcha,#campus-reconnect,#campus-connected button,#campus-week').forEach((element) => { element.disabled = value; });
    thumb.disabled = value || !canDrag;
    updateCodeButton();
    updateWeekButtons();
  }
  function updateCodeButton() {
    clearTimeout(codeTimer);
    const seconds = Math.max(0, Math.ceil((sendAfter - Date.now()) / 1000));
    reauthSend.disabled = busy || seconds > 0;
    reauthSend.textContent = seconds ? `${seconds} 秒后可重发` : `获取${codeChannel}`;
    if (seconds && dialog.open && reauthKind === 'code') codeTimer = setTimeout(updateCodeButton, 1000);
  }
  function clearReauth() {
    reauthKind = ''; sendAfter = 0; clearTimeout(codeTimer);
    reauthValue.value = ''; reauthAck.checked = false; reauth.classList.add('hidden');
    get('campus-reauth-description').textContent = '';
  }
  function clearPuzzle() {
    canDrag = false; dragging = null;
    background.removeAttribute('src'); piece.removeAttribute('src');
    piece.style.transform = ''; thumb.style.transform = '';
    challenge.classList.add('hidden'); get('campus-login-btn').classList.remove('hidden');
  }
  function showConnected(value) {
    clearReauth();
    login.classList.toggle('hidden', value); connected.classList.toggle('hidden', !value);
    dialog.classList.toggle('has-schedule', value);
    if (!value) clearSchedule();
    if (value) { password.value = ''; clearPuzzle(); reconnect.classList.add('hidden'); }
  }
  function showReauth(data) {
    const verification = data.verification;
    if (!verification || !['password', 'code', 'otp', 'notice', 'unsupported'].includes(verification.kind)) throw new Error('学校核验方式尚未适配，请到学校网站查看课表。');
    clearReauth(); clearPuzzle(); password.value = '';
    clearSchedule(); dialog.classList.remove('has-schedule');
    login.classList.add('hidden'); connected.classList.add('hidden'); reauth.classList.remove('hidden');
    reauthKind = verification.kind;
    codeChannel = reauthKind === 'code' ? verification.label : '验证码';
    const hasValue = ['password', 'code', 'otp'].includes(reauthKind);
    reauthValue.classList.toggle('hidden', !hasValue); reauthValue.required = hasValue;
    reauthValue.type = reauthKind === 'password' ? 'password' : 'text';
    reauthValue.inputMode = reauthKind === 'otp' ? 'numeric' : 'text';
    reauthValue.maxLength = reauthKind === 'otp' ? 6 : reauthKind === 'code' ? 12 : 32;
    reauthValue.removeAttribute('pattern');
    if (reauthKind === 'otp') reauthValue.pattern = '[0-9]{6}';
    if (reauthKind === 'code') reauthValue.pattern = '[A-Za-z0-9]{4,12}';
    get('campus-reauth-description').textContent = verification.label;
    get('campus-reauth-label').classList.toggle('hidden', !hasValue);
    get('campus-reauth-label').textContent = reauthKind === 'password' ? '统一身份认证密码' : reauthKind === 'otp' ? '认证器动态口令' : codeChannel;
    get('campus-reauth-notice').classList.toggle('hidden', reauthKind !== 'notice');
    reauthAck.required = reauthKind === 'notice';
    reauthSend.classList.toggle('hidden', reauthKind !== 'code' || verification.can_send_code !== true);
    get('campus-reauth-submit').classList.toggle('hidden', reauthKind === 'unsupported');
    get('campus-reauth-submit').textContent = reauthKind === 'notice' ? '仅本次继续' : '验证并继续';
    sendAfter = Date.now() + Math.min(300, Math.max(0, Number(verification.retry_after) || 0)) * 1000;
    updateCodeButton();
    say('学校登录还需要完成以下步骤。');
    if (hasValue) reauthValue.focus();
  }
  async function api(path, options = {}) {
    const current = version;
    const requestController = controller;
    const timer = setTimeout(() => requestController.abort(), 60000);
    try {
      const response = await fetch(`/campus/${path}`, {
        ...options, credentials: 'same-origin', cache: 'no-store', signal: requestController.signal,
        headers: { 'X-Campus-Client': 'mobile-web', ...(options.body ? { 'Content-Type': 'application/json' } : {}) },
      });
      const data = await response.json();
      if (current !== version || !dialog.open) throw new DOMException('Closed', 'AbortError');
      if (!response.ok) {
        const error = new Error(data.message || '课表服务暂时不可用，请稍后重试。');
        error.code = data.code; throw error;
      }
      return data;
    } finally { clearTimeout(timer); }
  }
  async function run(action) {
    if (busy) return;
    const current = version; setBusy(true);
    try { await action(); }
    catch (error) {
      if (current !== version || !dialog.open) return;
      if (!connected.classList.contains('hidden') && !timetable) get('campus-term').textContent = '当前学期暂未读取';
      reauthValue.value = '';
      if (['session_expired', 'login_expired', 'login_required', 'reauth_expired'].includes(error.code)) {
        showConnected(false); results.replaceChildren(); password.value = ''; clearPuzzle();
      }
      if (['login_failed', 'invalid_credentials', 'captcha_rejected', 'reconnect_required', 'login_changed',
        'school_verification_required', 'account_locked', 'password_expired', 'activation_required'].includes(error.code)) {
        password.value = ''; clearPuzzle();
      }
      if (['session_expired', 'login_expired', 'login_changed', 'reconnect_required', 'login_failed', 'captcha_rejected',
        'schedule_access_denied', 'browser_init_failed', 'browser_context_invalid', 'reauth_changed', 'reauth_expired'].includes(error.code) ||
        (error.code === 'school_unavailable' && connected.classList.contains('hidden'))) {
        reconnect.classList.remove('hidden');
      }
      say(error.name === 'AbortError' ? '学校系统响应超时，请关闭课表后重新打开。' : (error.message || '连接失败，请稍后重试。'), true);
    } finally { if (current === version) setBusy(false); }
  }
  async function loadCaptcha() {
    const current = version;
    canDrag = false;
    challenge.classList.remove('hidden'); get('campus-login-btn').classList.add('hidden');
    const data = await api('captcha');
    const image = /^data:image\/(?:png|jpeg);base64,[A-Za-z0-9+/=]+$/;
    if (!image.test(data.background) || !image.test(data.piece)) throw new Error('验证码图片格式异常。');
    background.src = data.background; piece.src = data.piece;
    piece.style.transform = ''; thumb.style.transform = '';
    try { await Promise.all([background.decode(), piece.decode()]); }
    catch (_) { throw new Error('验证码图片未能显示，请点击刷新验证码。'); }
    if (current !== version || !dialog.open) throw new DOMException('Closed', 'AbortError');
    canDrag = true; say('学校要求安全验证，请手动完成下方拼图。');
  }
  background.addEventListener('load', () => {
    const resize = () => { if (background.naturalWidth) piece.style.width = `${Math.max(1, piece.naturalWidth * 280 / background.naturalWidth - 2)}px`; };
    if (piece.complete) resize(); else piece.addEventListener('load', resize, { once: true });
  });
  async function submitLogin() {
    reconnect.classList.add('hidden');
    say('正在登录学校统一身份认证…');
    const data = await api('login', { method: 'POST', body: JSON.stringify({
      student_id: get('campus-student').value.trim(), password: password.value,
    }) });
    if (data.state === 'captcha_required') await loadCaptcha();
    else if (data.state === 'reauth_required') showReauth(data);
    else if (data.state === 'authenticated') {
      showConnected(true); await loadSchedule();
    } else throw new Error('学校登录状态未识别，请重新打开课表入口。');
  }
  async function connectSession() {
    say('正在连接课表服务…');
    const state = await api('session', { method: 'POST', body: JSON.stringify({ browser_context: browserContext() }) });
    if (state.state === 'reauth_required') { showReauth(state); return; }
    showConnected(state.authenticated === true);
    if (state.authenticated) await loadSchedule();
    else say('使用学校统一身份认证账号登录。');
  }
  function browserContext() {
    // 只读取当前浏览器自己的信息，按学校算法生成设备标识，不复制官网 Cookie 或信任标记。
    const ua = navigator.userAgent;
    const ios = /iPhone|iPad|iPod/.test(ua);
    const android = /Android/.test(ua);
    let browser = '-'; let engine = '-';
    if (/Edg(?:A|iOS)?\//.test(ua)) browser = 'Edge';
    else if (/OPR\//.test(ua)) browser = 'Opera';
    else if (/Firefox\//.test(ua)) browser = android ? 'Mobile Firefox' : 'Firefox';
    else if (/HeadlessChrome\//.test(ua)) browser = 'Chrome Headless';
    else if (/Chrome\/|CriOS\//.test(ua)) browser = ios || /Mobile/.test(ua) ? 'Mobile Chrome' : 'Chrome';
    else if (/Safari\//.test(ua)) browser = ios ? 'Mobile Safari' : 'Safari';
    if (ios || browser.includes('Safari')) engine = 'WebKit';
    else if (browser.includes('Firefox')) engine = 'Gecko';
    else if (/Chrome|Chromium|Edg|OPR/.test(ua)) engine = 'Blink';
    const os = ios ? 'iOS' : android ? 'Android' : /Windows/.test(ua) ? 'Windows' : /Macintosh/.test(ua) ? 'macOS' : /Linux/.test(ua) ? 'Linux' : '-';
    const cpu = /amd64|x86_64|Win64|WOW64|x64/i.test(ua) ? 'amd64' : /aarch64|arm64/i.test(ua) ? 'arm64' : /i[3-6]86|Win32/i.test(ua) ? 'ia32' : '-';
    const canvas = document.createElement('canvas'); canvas.width = 220; canvas.height = 30;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('当前浏览器无法提供学校登录所需的设备信息。');
    const text = 'WiseduCiap,com <canvas> 1.0';
    ctx.textBaseline = 'top'; ctx.font = "14px 'Arial'"; ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = '#f60'; ctx.fillRect(112, 1, 62, 20);
    ctx.fillStyle = '#069'; ctx.fillText(text, 2, 15);
    ctx.fillStyle = 'rgba(102, 204, 0, 0.7)'; ctx.fillText(text, 4, 17);
    return { browser, engine, os, cpu, device_type: ios || android ? 'mobile' : '-', device_model: '-', device_vendor: '-',
      platform: navigator.platform || '-', language: navigator.language || '-', hardware_concurrency: navigator.hardwareConcurrency || 0,
      max_touch_points: navigator.maxTouchPoints || 0, device_memory: navigator.deviceMemory || 0, canvas_png: canvas.toDataURL('image/png').split(',')[1] };
  }
  document.addEventListener('campus-open', () => {
    controller?.abort(); controller = new AbortController(); version += 1;
    clearTimeout(timeout); clearPuzzle(); clearReauth(); clearSchedule(); password.value = '';
    reconnect.classList.add('hidden');
    login.classList.add('hidden'); connected.classList.add('hidden'); busy = false;
    run(connectSession);
    // 即使用户保持窗口打开，也在本地清空密码字段。
    timeout = setTimeout(() => { password.value = ''; reauthValue.value = ''; }, 180000);
  });
  dialog.addEventListener('close', () => {
    version += 1; controller?.abort(); controller = null; clearTimeout(timeout);
    password.value = ''; get('campus-student').value = ''; clearSchedule(); clearPuzzle(); clearReauth(); busy = false;
  });
  login.addEventListener('submit', (event) => { event.preventDefault(); run(submitLogin); });
  reconnect.addEventListener('click', () => run(async () => {
    password.value = ''; results.replaceChildren(); clearPuzzle(); clearReauth();
    await api('logout', { method: 'POST' });
    reconnect.classList.add('hidden');
    await connectSession();
  }));
  get('campus-refresh-captcha').addEventListener('click', () => run(loadCaptcha));
  reauthSend.addEventListener('click', () => run(async () => {
    const data = await api('reauth/send-code', { method: 'POST', body: '{}' });
    sendAfter = Date.now() + Math.min(300, Math.max(60, Number(data.retry_after) || 120)) * 1000;
    updateCodeButton(); say('学校已接受验证码发送请求，请在对应渠道查看。');
  }));
  reauth.addEventListener('submit', (event) => {
    event.preventDefault();
    run(async () => {
      say('正在提交学校身份核验…');
      const value = reauthValue.value; reauthValue.value = '';
      const data = await api('reauth/verify', { method: 'POST', body: JSON.stringify({ value, acknowledged: reauthAck.checked }) });
      if (data.state === 'reauth_required') showReauth(data);
      else if (data.state === 'authenticated') { showConnected(true); await loadSchedule(); }
      else throw new Error('学校尚未确认登录，请重新连接。');
    });
  });
  get('campus-logout').addEventListener('click', () => run(async () => {
    await api('logout', { method: 'POST' }); showConnected(false); results.replaceChildren();
    get('campus-student').value = ''; say('已清除本项目保存的学校登录连接。');
  }));

  thumb.addEventListener('pointerdown', (event) => {
    if (busy || !canDrag) return;
    event.preventDefault(); thumb.setPointerCapture(event.pointerId);
    dragging = { id: event.pointerId, x: event.clientX, y: event.clientY, last: performance.now(),
      move: 0, tracks: [{ a: 0, b: 0, c: 0 }] };
  });
  thumb.addEventListener('pointermove', (event) => {
    if (!dragging || dragging.id !== event.pointerId) return;
    const move = Math.max(0, Math.min(240, event.clientX - dragging.x));
    dragging.move = move;
    thumb.style.transform = `translateX(${move}px)`; piece.style.transform = `translateX(${move}px)`;
    const now = performance.now();
    if (now - dragging.last >= 20 && dragging.tracks.length < 299) {
      dragging.tracks.push({ a: move, b: event.clientY - dragging.y, c: Math.round(now - dragging.last) }); dragging.last = now;
    }
  });
  thumb.addEventListener('pointerup', (event) => {
    if (!dragging || dragging.id !== event.pointerId) return;
    const drag = dragging; dragging = null;
    drag.tracks.push({ a: drag.move, b: event.clientY - drag.y, c: Math.round(performance.now() - drag.last) });
    if (drag.tracks.length < 3 || drag.move <= 0) return;
    canDrag = false;
    run(async () => {
      say('正在校验拼图…');
      await api('captcha/verify', { method: 'POST', body: JSON.stringify({ canvas_length: 280, move_length: drag.move, tracks: drag.tracks }) });
      clearPuzzle();
      if (password.value) await submitLogin(); else say('验证通过，请重新填写密码后登录。');
    });
  });
  thumb.addEventListener('pointercancel', () => { dragging = null; piece.style.transform = ''; thumb.style.transform = ''; });

  function clearSchedule() {
    timetable = null; selectedWeek = 0;
    results.replaceChildren(); get('campus-extra').replaceChildren();
    get('campus-week').replaceChildren(); get('campus-week-nav').classList.add('hidden');
    get('campus-term').textContent = '当前学期课表';
    get('campus-week-dates').textContent = ''; get('campus-summary').textContent = '';
  }
  function updateWeekButtons() {
    get('campus-week').disabled = busy || !timetable;
    get('campus-prev-week').disabled = busy || !timetable || selectedWeek <= 1;
    get('campus-next-week').disabled = busy || !timetable || selectedWeek >= timetable.week_count;
    get('campus-current-week').disabled = busy || !timetable?.current_week || selectedWeek === timetable.current_week;
  }
  function paragraph(text, className = '') {
    const element = document.createElement('p'); element.className = className; element.textContent = text; return element;
  }
  const weekdays = ['', '星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日'];
  function renderWeek(week) {
    if (!timetable || week < 1 || week > timetable.week_count) return;
    selectedWeek = week; get('campus-week').value = String(week);
    results.replaceChildren(); get('campus-extra').replaceChildren();
    const courses = timetable.courses.filter(course => course.weeks.includes(week));
    const changes = timetable.changes.filter(change => change.old_weeks.includes(week) || change.new_weeks.includes(week));
    const start = new Date(`${timetable.week_start}T00:00:00Z`); start.setUTCDate(start.getUTCDate() + (week - 1) * 7);
    const end = new Date(start); end.setUTCDate(end.getUTCDate() + 6);
    const date = value => value.toLocaleDateString('zh-CN', {month:'long', day:'numeric', timeZone:'UTC'});
    get('campus-week-dates').textContent = `${date(start)} — ${date(end)} · ${timetable.current_week === week ? '当前教学周' : `第 ${week} 周`}`;
    get('campus-summary').textContent = changes.length ? `第 ${week} 周有 ${changes.length} 条调停课信息，请以下方调整说明为准。` :
      courses.length ? `第 ${week} 周 · ${courses.length} 条课程安排` : `学校返回：第 ${week} 周暂无已排课程。`;
    for (const change of changes) {
      const card = document.createElement('article'); card.className = 'campus-change';
      card.append(paragraph(`${change.kind} · ${change.course}`));
      const slot = (day, begin, finish, location) => `${weekdays[Number(day)] || '星期未提供'} · 第 ${begin || '?'}—${finish || '?'} 节${location ? ` · ${location}` : ''}`;
      if (change.old_weeks.includes(week)) card.append(paragraph(`原安排：${slot(change.old_weekday, change.old_start, change.old_end, change.old_location)}`));
      if (change.new_weeks.includes(week)) card.append(paragraph(`新安排：${slot(change.new_weekday, change.new_start, change.new_end, change.new_location)}`));
      results.append(card);
    }
    let lastDay = 0;
    for (const course of courses) {
      if (course.weekday !== lastDay) {
        const heading = document.createElement('h3'); heading.className = 'campus-day'; heading.textContent = weekdays[course.weekday]; results.append(heading); lastDay = course.weekday;
      }
      const card = document.createElement('article'); card.className = 'campus-course';
      const title = document.createElement('h3'); title.textContent = course.course;
      card.append(title, paragraph(`第 ${course.start_period}—${course.end_period} 节`),
        paragraph(`${course.location || '地点未提供'}${course.teacher ? ` · ${course.teacher}` : ''}`));
      results.append(card);
    }
    if (timetable.unarranged.length) {
      const details = document.createElement('details');
      const summary = document.createElement('summary'); summary.textContent = `尚未安排时间的课程（${timetable.unarranged.length}）`; details.append(summary);
      for (const course of timetable.unarranged) details.append(paragraph(`${course.course}${course.teacher ? ` · ${course.teacher}` : ''}`));
      get('campus-extra').append(details);
    }
    if (timetable.week_count_source === 'course_weeks') get('campus-extra').append(paragraph('可选周次依据学校返回的课程周次，学校未提供学期结束日期。', 'campus-privacy'));
    get('campus-extra').append(paragraph(`${timetable.source} · 更新于 ${new Date(timetable.updated_at).toLocaleString('zh-CN')}`, 'campus-privacy'));
    updateWeekButtons();
  }
  async function loadSchedule(force = false) {
    const previous = selectedWeek;
    clearSchedule(); get('campus-term').textContent = '正在读取当前学期…';
    say('正在自动读取当前学期和整学期课表…');
    const data = await api(force ? 'schedule?refresh=1' : 'schedule');
    if (data.state === 'reauth_required') { showReauth(data); return; }
    if (!Array.isArray(data.courses) || !Array.isArray(data.changes) || !Array.isArray(data.unarranged) ||
      !Number.isInteger(data.week_count) || data.week_count < 1 || data.week_count > 60 ||
      !Number.isInteger(data.default_week) || data.default_week < 1 || data.default_week > data.week_count ||
      !/^\d{4}-\d{2}-\d{2}$/.test(data.week_start) ||
      data.courses.some(course => !Array.isArray(course.weeks)) || data.changes.some(change => !Array.isArray(change.old_weeks) || !Array.isArray(change.new_weeks))) {
      throw new Error('学校课表数据格式异常，请稍后刷新课表。');
    }
    timetable = data;
    get('campus-term').textContent = `${data.semester} · 当前学期`;
    for (let week = 1; week <= data.week_count; week += 1) {
      const option = document.createElement('option'); option.value = String(week);
      option.textContent = `第 ${week} 周${week === data.current_week ? ' · 本周' : ''}`; get('campus-week').append(option);
    }
    get('campus-week-nav').classList.remove('hidden');
    get('campus-current-week').classList.toggle('hidden', !data.current_week);
    renderWeek(force && previous <= data.week_count && previous > 0 ? previous : data.default_week);
    say(data.term_status === 'before' ? '当前学期尚未开学，已展示第 1 周，可切换查看每周课表。' : data.term_status === 'after' ?
      '当前学期已结束，仍可切换查看本学期每周课表。' : '课表已加载，可切换查看本学期每周课程。');
  }
  get('campus-refresh').addEventListener('click', () => run(() => loadSchedule(true)));
  get('campus-week').addEventListener('change', event => { if (!busy) renderWeek(Number(event.target.value)); });
  get('campus-prev-week').addEventListener('click', () => { if (!busy) renderWeek(selectedWeek - 1); });
  get('campus-next-week').addEventListener('click', () => { if (!busy) renderWeek(selectedWeek + 1); });
  get('campus-current-week').addEventListener('click', () => { if (!busy && timetable?.current_week) renderWeek(timetable.current_week); });
})();
