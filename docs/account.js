// Accounts: sign in, player profiles, saved-report history.
//
// Pages live under "#/" hashes (#/login, #/profile, #/history, #/report/12) so
// they never clash with the landing page's section anchors (#mission, #how).
// Where the page and API share an origin (localhost, the Render site) sign-in
// is an HttpOnly cookie this file never sees. The GitHub Pages copy is on
// another domain, where browsers block that cookie, so it keeps the session
// token in localStorage and sends it as Authorization: Bearer.
(function () {
    'use strict';

    const $ = id => document.getElementById(id);
    const esc = t => String(t ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const App = () => window.BiostrikeApp || {};

    const API_BASE = window.location.hostname.includes('github.io') ? 'https://swing-optimizer-pro.onrender.com' : '';
    const CROSS_ORIGIN = !!API_BASE;
    const HEADERS = { 'X-Requested-With': 'biostrike' };
    const TOKEN_KEY = 'bs_token';
    const token = {
        get() { try { return localStorage.getItem(TOKEN_KEY); } catch (e) { return null; } },
        set(t) { try { t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY); } catch (e) { /* private mode */ } },
    };
    function authHeaders() {
        if (!CROSS_ORIGIN) return HEADERS;
        const t = token.get();
        return { ...HEADERS, 'X-Auth-Mode': 'token', ...(t ? { Authorization: `Bearer ${t}` } : {}) };
    }
    const SKILLS = { youth: 'Youth', high_school: 'High school', college: 'College', professional: 'Pro' };

    const state = { user: null, athletes: [], athleteId: null, reports: [] };
    try { state.athleteId = +localStorage.getItem('bs_athlete') || null; } catch (e) { /* default */ }

    // ── API ───────────────────────────────────────────────────────────────
    const FIELD_NAMES = {
        name: 'name', height_m: 'height', weight_kg: 'weight', bat_mass_kg: 'bat weight',
        bat_length_m: 'bat length', birth_year: 'birth year', display_name: 'name', email: 'email',
    };
    async function api(path, { method = 'GET', body } = {}) {
        let r;
        try {
            r = await fetch(API_BASE + path, {
                method, credentials: 'same-origin', body: body ? JSON.stringify(body) : undefined,
                headers: body ? { ...authHeaders(), 'Content-Type': 'application/json' } : authHeaders(),
            });
        } catch (e) {
            throw new Error('We couldn’t reach the server. Check your connection and try again.');
        }
        let data = null;
        try { data = await r.json(); } catch (e) { /* empty body */ }
        if (!r.ok) {
            let msg = typeof data?.detail === 'string' ? data.detail : 'Something went wrong. Please try again.';
            if (Array.isArray(data?.detail) && data.detail.length) {
                const field = FIELD_NAMES[data.detail[0].loc?.slice(-1)[0]] || 'entries';
                msg = `Check the ${field}: that value looks out of range.`;
            }
            const err = new Error(msg); err.status = r.status; throw err;
        }
        return data;
    }

    // ── units (stored in SI, shown in ft/in, lb, oz) ──────────────────────
    const units = {
        ftIn: m => { if (!m) return null; const t = Math.round(m / 0.0254); return { ft: Math.floor(t / 12), inch: t % 12 }; },
        lb: kg => kg ? Math.round(kg / 0.453592) : null,
        oz: kg => kg ? Math.round(kg / 0.0283495 * 2) / 2 : null,
        inch: m => m ? Math.round(m / 0.0254 * 2) / 2 : null,
    };
    const age = by => by ? new Date().getFullYear() - by : null;

    // ── state helpers ─────────────────────────────────────────────────────
    const currentAthlete = () => state.athletes.find(a => a.id === state.athleteId) || state.athletes[0] || null;
    function selectAthlete(id) {
        state.athleteId = id;
        try { localStorage.setItem('bs_athlete', String(id)); } catch (e) { /* preference only */ }
    }
    async function loadAthletes() {
        const d = await api('/api/athletes');
        state.athletes = d.athletes || [];
        if (!state.athletes.some(a => a.id === state.athleteId) && state.athletes[0]) selectAthlete(state.athletes[0].id);
    }
    function athleteOptions(selectedId) {
        return state.athletes.map(a =>
            `<option value="${a.id}" ${a.id === selectedId ? 'selected' : ''}>${esc(a.name)}</option>`).join('');
    }

    // ── nav ───────────────────────────────────────────────────────────────
    // Signed out: one "Sign in" link. Signed in: the user's name, which opens
    // a small menu (profile, history, guide, sign out) instead of a row of links.
    function renderNav() {
        const nav = $('nav-account');
        if (!nav) return;
        const here = location.hash;
        if (!state.user) {
            nav.innerHTML = `<a href="#/login" ${here === '#/login' ? 'aria-current="page"' : ''}>Sign in</a>`;
            return;
        }
        const name = state.user.display_name || state.user.email;
        const item = (href, label) =>
            `<a role="menuitem" href="${href}" ${here === href ? 'aria-current="page"' : ''}>${label}</a>`;
        nav.innerHTML = `
            <div class="user-menu">
                <button class="user-menu-btn" type="button" id="user-menu-btn" aria-haspopup="menu" aria-expanded="false" aria-controls="user-menu">
                    <span class="user-avatar" aria-hidden="true">${esc(name.trim().charAt(0).toUpperCase())}</span>
                    <span class="user-name">${esc(name)}</span>
                    <svg class="user-chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
                </button>
                <div class="user-menu-panel" id="user-menu" role="menu" aria-labelledby="user-menu-btn" hidden>
                    <div class="user-menu-head">
                        <strong>${esc(name)}</strong>
                        <span>${esc(state.user.email)}</span>
                    </div>
                    ${item('#/profile', 'Edit profile')}
                    ${item('#/history', 'History')}
                    ${item('#/guide', 'Metrics guide')}
                    <div class="user-menu-sep" role="separator"></div>
                    <button role="menuitem" type="button" id="nav-signout">Sign out</button>
                </div>
            </div>`;
        $('user-menu-btn').onclick = () => toggleMenu();
        $('nav-signout').onclick = () => { toggleMenu(false); signOut(); };
        $('user-menu').querySelectorAll('a').forEach(a => a.addEventListener('click', () => toggleMenu(false)));
    }
    function toggleMenu(open) {
        const btn = $('user-menu-btn'), panel = $('user-menu');
        if (!btn || !panel) return;
        const next = open ?? panel.hidden;
        panel.hidden = !next;
        btn.setAttribute('aria-expanded', String(next));
        if (next) panel.querySelector('[role="menuitem"]')?.focus();
    }
    // Close on outside click or Escape; arrow keys move through the items.
    function wireMenuKeys() {
        document.addEventListener('click', e => {
            if (!e.target.closest?.('.user-menu')) toggleMenu(false);
        });
        document.addEventListener('keydown', e => {
            const panel = $('user-menu');
            if (!panel || panel.hidden) return;
            if (e.key === 'Escape') { toggleMenu(false); $('user-menu-btn')?.focus(); return; }
            if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
            e.preventDefault();
            const items = [...panel.querySelectorAll('[role="menuitem"]')];
            const i = items.indexOf(document.activeElement);
            items[(i + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length]?.focus();
        });
    }

    // ── routing ───────────────────────────────────────────────────────────
    let returnTo = 'upload-section';
    function showAccount(view) {
        const sec = $('account-section');
        if (sec.classList.contains('hidden')) {
            returnTo = $('results-section').classList.contains('hidden') ? 'upload-section' : 'results-section';
        }
        $('upload-section').classList.add('hidden');
        $('results-section').classList.add('hidden');
        sec.classList.remove('hidden');
        document.querySelectorAll('.account-view').forEach(v => v.classList.toggle('hidden', v.id !== `view-${view}`));
        window.scrollTo({ top: 0, behavior: 'instant' });
    }
    function hideAccount(restore = true) {
        const sec = $('account-section');
        if (!sec || sec.classList.contains('hidden')) return;
        sec.classList.add('hidden');
        if (restore) $(returnTo)?.classList.remove('hidden');
    }
    function route() {
        renderNav();
        // "‹ History" on a report opened from History; any other report hides it.
        $('btn-history')?.classList.toggle('hidden', !/^#\/report\/\d+$/.test(location.hash));
        const m = /^#\/(login|register|profile|history|guide|report\/(\d+))$/.exec(location.hash);
        if (!m) {
            const wasOpen = !$('account-section')?.classList.contains('hidden');
            hideAccount();
            // A landing-page anchor (#analyze, #science) clicked from an account
            // page: go to the home page (not back to a report that was open
            // before), then scroll, since the section was hidden when the
            // browser tried to.
            const target = wasOpen && location.hash.length > 1 && document.getElementById(location.hash.slice(1));
            if (target && $('upload-section')?.contains(target)) {
                App().showHome?.();
                requestAnimationFrame(() => target.scrollIntoView());
            }
            return;
        }
        if (m[2]) { openReport(+m[2]); return; }
        const page = m[1];
        if (page === 'guide') { showAccount('guide'); return; }
        if ((page === 'profile' || page === 'history') && !state.user) { location.replace('#/login'); return; }
        if ((page === 'login' || page === 'register') && state.user) { location.replace('#/history'); return; }
        if (page === 'login' || page === 'register') { setAuthMode(page); showAccount('auth'); }
        else if (page === 'profile') { renderProfile(); showAccount('profile'); }
        else { showAccount('history'); renderHistoryPage(); }
    }

    // ── sign in / create account ──────────────────────────────────────────
    let authMode = 'login';
    function setAuthMode(mode) {
        authMode = mode === 'register' ? 'register' : 'login';
        const reg = authMode === 'register';
        document.querySelectorAll('[data-auth]').forEach(b => {
            const on = b.dataset.auth === authMode;
            b.classList.toggle('active', on); b.setAttribute('aria-selected', String(on));
        });
        $('auth-title').textContent = reg ? 'Create your account' : 'Sign in';
        $('auth-submit').textContent = reg ? 'Create account' : 'Sign in';
        $('auth-name-group').classList.toggle('hidden', !reg);
        $('auth-pw-hint').classList.toggle('hidden', !reg);
        $('auth-password').autocomplete = reg ? 'new-password' : 'current-password';
        $('auth-error').textContent = '';
    }
    async function submitAuth(e) {
        e.preventDefault();
        const err = $('auth-error'), btn = $('auth-submit');
        const email = $('auth-email').value.trim(), password = $('auth-password').value;
        err.textContent = '';
        if (!email || !password) { err.textContent = 'Enter your email and password.'; return; }
        if (authMode === 'register' && password.length < 8) { err.textContent = 'Use a password of at least 8 characters.'; return; }
        btn.disabled = true;
        try {
            const body = authMode === 'register'
                ? { email, password, display_name: $('auth-name').value.trim() }
                : { email, password };
            const d = await api(`/api/auth/${authMode}`, { method: 'POST', body });
            if (d.token) token.set(d.token);
            state.user = d.user;
            $('auth-password').value = '';
            await loadAthletes();
            App().refreshHistory?.();
            // New accounts go straight to the profile to add height, weight and bat.
            location.hash = authMode === 'register' ? '#/profile' : '#/history';
        } catch (ex) {
            err.textContent = ex.message;
        } finally {
            btn.disabled = false;
        }
    }
    async function signOut() {
        try { await api('/api/auth/logout', { method: 'POST' }); } catch (e) { /* cookie cleared anyway on next load */ }
        token.set(null);
        state.user = null; state.athletes = []; state.reports = [];
        App().refreshHistory?.();
        if (/^#\/(profile|history|report)/.test(location.hash)) location.hash = '#/login';
        else renderNav();
    }

    // ── profile ───────────────────────────────────────────────────────────
    function renderProfile() {
        $('account-name').value = state.user?.display_name || '';
        $('account-email').value = state.user?.email || '';
        $('account-error').textContent = '';
        const list = $('athlete-list');
        list.innerHTML = '';
        state.athletes.forEach(a => list.appendChild(athleteCard(a, false)));
    }
    function fact(label, value) {
        return `<div><dt>${label}</dt><dd>${value == null || value === '' ? '<span class="text-muted">Not set</span>' : esc(value)}</dd></div>`;
    }
    function athleteCard(a, editing) {
        const card = document.createElement('article');
        card.className = 'panel athlete-card';
        if (!editing) {
            const h = units.ftIn(a.height_m);
            card.innerHTML = `
                <div class="athlete-card-head">
                    <h3>${esc(a.name)}</h3>
                    <span class="small text-muted">${esc(SKILLS[a.skill_level] || '')}</span>
                </div>
                <dl class="athlete-facts">
                    ${fact('Height', h ? `${h.ft}′ ${h.inch}″` : null)}
                    ${fact('Weight', units.lb(a.weight_kg) ? `${units.lb(a.weight_kg)} lb` : null)}
                    ${fact('Age', age(a.birth_year))}
                    ${fact('Bats', a.handedness ? (a.handedness === 'left' ? 'Left' : 'Right') : null)}
                    ${fact('Bat', a.bat_length_m ? `${units.inch(a.bat_length_m)} in, ${units.oz(a.bat_mass_kg) ?? '?'} oz` : null)}
                    ${fact('Position', a.position)}
                </dl>
                ${a.notes ? `<p class="small text-muted">${esc(a.notes)}</p>` : ''}
                <div class="athlete-actions">
                    <button class="btn btn-ghost btn-sm" type="button" data-act="edit">Edit</button>
                    <a class="btn btn-ghost btn-sm" href="#/history" data-act="history">View history</a>
                </div>`;
            card.querySelector('[data-act="edit"]').onclick = () => card.replaceWith(athleteCard(a, true));
            card.querySelector('[data-act="history"]').onclick = () => selectAthlete(a.id);
            return card;
        }
        const h = units.ftIn(a.height_m) || { ft: '', inch: '' };
        const uid = 'a' + (a.id || 'new');
        const level = a.skill_level || 'high_school';
        card.innerHTML = `
            <form class="athlete-form" novalidate>
                <div class="form-group-label">Player</div>
                <div class="modal-inputs">
                    <div class="input-group input-wide"><label for="${uid}-name">Name</label>
                        <input id="${uid}-name" name="name" class="input-dark" maxlength="80" value="${esc(a.name || '')}" required></div>
                    <div class="input-group"><label for="${uid}-by">Birth year</label>
                        <input id="${uid}-by" name="birth_year" type="number" class="input-dark" min="1940" max="${new Date().getFullYear()}" value="${a.birth_year ?? ''}"></div>
                    <div class="input-group"><label for="${uid}-pos">Position</label>
                        <input id="${uid}-pos" name="position" class="input-dark" maxlength="40" value="${esc(a.position || '')}"></div>
                    <div class="input-group input-wide"><label for="${uid}-hand">Bats <span class="text-muted">(sets the lead leg)</span></label>
                        <select id="${uid}-hand" name="handedness" class="input-dark">
                            <option value="right" ${a.handedness === 'right' ? 'selected' : ''}>Right-handed</option>
                            <option value="left" ${a.handedness === 'left' ? 'selected' : ''}>Left-handed</option>
                            <option value="" ${!a.handedness ? 'selected' : ''}>Not sure, infer it</option>
                        </select></div>
                </div>
                <div class="form-group-label">Body</div>
                <div class="modal-inputs">
                    <div class="input-group"><label for="${uid}-ft">Height (ft)</label>
                        <input id="${uid}-ft" name="ft" type="number" class="input-dark" min="3" max="7" value="${h.ft}"></div>
                    <div class="input-group"><label for="${uid}-in">Inches</label>
                        <input id="${uid}-in" name="inch" type="number" class="input-dark" min="0" max="11" value="${h.inch}"></div>
                    <div class="input-group"><label for="${uid}-lb">Weight (lbs)</label>
                        <input id="${uid}-lb" name="lb" type="number" class="input-dark" min="45" max="440" step="1" value="${units.lb(a.weight_kg) ?? ''}"></div>
                </div>
                <div class="form-group-label">Bat</div>
                <div class="modal-inputs">
                    <div class="input-group"><label for="${uid}-oz">Weight (oz)</label>
                        <input id="${uid}-oz" name="oz" type="number" class="input-dark" min="12" max="50" step="0.5" value="${units.oz(a.bat_mass_kg) ?? ''}"></div>
                    <div class="input-group"><label for="${uid}-bl">Length (in)</label>
                        <input id="${uid}-bl" name="batin" type="number" class="input-dark" min="20" max="39" step="0.5" value="${units.inch(a.bat_length_m) ?? ''}"></div>
                </div>
                <div class="form-group-label">Skill level</div>
                <div class="skill-pills" role="group" aria-label="Skill level">
                    ${Object.entries(SKILLS).map(([k, v]) => `<button type="button" class="skill-pill ${k === level ? 'active' : ''}" data-level="${k}">${v}</button>`).join('')}
                </div>
                <div class="form-group-label">Notes</div>
                <textarea name="notes" class="input-dark" rows="2" maxlength="2000" aria-label="Notes">${esc(a.notes || '')}</textarea>
                <p class="form-error" role="alert"></p>
                <div class="athlete-actions">
                    <button class="btn btn-primary btn-sm" type="submit">Save</button>
                    <button class="btn btn-ghost btn-sm" type="button" data-act="cancel">Cancel</button>
                    ${a.id ? '<button class="btn btn-ghost btn-sm" type="button" data-act="delete">Delete player</button>' : ''}
                </div>
            </form>`;
        const form = card.querySelector('form');
        let skill = level;
        form.querySelectorAll('.skill-pill').forEach(p => p.onclick = () => {
            skill = p.dataset.level;
            form.querySelectorAll('.skill-pill').forEach(x => x.classList.toggle('active', x === p));
        });
        form.querySelector('[data-act="cancel"]').onclick = () =>
            a.id ? card.replaceWith(athleteCard(a, false)) : card.remove();
        const del = form.querySelector('[data-act="delete"]');
        if (del) del.onclick = async () => {
            // Two clicks, no browser dialog: the first arms it.
            if (del.dataset.armed !== '1') {
                del.dataset.armed = '1';
                del.textContent = 'Delete player and all their reports?';
                return;
            }
            try {
                await api(`/api/athletes/${a.id}`, { method: 'DELETE' });
                await loadAthletes(); renderProfile();
            } catch (ex) { form.querySelector('.form-error').textContent = ex.message; }
        };
        form.onsubmit = async ev => {
            ev.preventDefault();
            const f = new FormData(form);
            const num = k => { const v = parseFloat(f.get(k)); return Number.isFinite(v) ? v : null; };
            const ft = num('ft'), inch = num('inch') || 0;
            const body = {
                name: String(f.get('name') || '').trim(),
                birth_year: num('birth_year'),
                position: String(f.get('position') || ''),
                handedness: String(f.get('handedness') || '') || null,
                height_m: ft != null ? +(((ft * 12) + inch) * 0.0254).toFixed(4) : null,
                weight_kg: num('lb') != null ? +(num('lb') * 0.453592).toFixed(2) : null,
                bat_mass_kg: num('oz') != null ? +(num('oz') * 0.0283495).toFixed(4) : null,
                bat_length_m: num('batin') != null ? +(num('batin') * 0.0254).toFixed(4) : null,
                skill_level: skill,
                notes: String(f.get('notes') || ''),
            };
            const err = form.querySelector('.form-error');
            if (!body.name) { err.textContent = 'Enter the player’s name.'; return; }
            try {
                const saved = a.id
                    ? await api(`/api/athletes/${a.id}`, { method: 'PUT', body })
                    : await api('/api/athletes', { method: 'POST', body });
                await loadAthletes();
                if (!a.id) selectAthlete(saved.id);
                card.replaceWith(athleteCard(saved, false));
            } catch (ex) { err.textContent = ex.message; }
        };
        return card;
    }
    async function saveAccount(e) {
        e.preventDefault();
        const err = $('account-error');
        err.classList.remove('form-ok');
        try {
            const d = await api('/api/account', { method: 'PUT', body: { display_name: $('account-name').value.trim() } });
            state.user = d.user;
            err.textContent = 'Saved.'; err.classList.add('form-ok');
        } catch (ex) { err.textContent = ex.message; }
    }

    // ── history ───────────────────────────────────────────────────────────
    const fmtDate = iso => new Date(iso).toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
    const fmtNum = (v, d = 0) => (v == null || Number.isNaN(+v)) ? '—' : (+v).toFixed(d);

    async function renderHistoryPage() {
        const sel = $('history-athlete');
        const a = currentAthlete();
        sel.innerHTML = athleteOptions(a?.id);
        const list = $('account-history-list');
        list.innerHTML = '<p class="history-empty">Loading…</p>';
        try {
            state.reports = a ? (await api(`/api/reports?athlete_id=${a.id}`)).reports : [];
        } catch (ex) {
            list.innerHTML = `<p class="form-error">${esc(ex.message)}</p>`; return;
        }
        drawChart(state.reports);
        if (!state.reports.length) {
            list.innerHTML = `<p class="history-empty">No saved reports for ${esc(a?.name || 'this player')} yet.
                <a href="#analyze" data-act="analyze">Analyze a swing</a> while signed in and it will appear here.</p>`;
            const go = list.querySelector('[data-act="analyze"]');
            if (go) go.onclick = () => { hideAccount(false); App().showHome?.(); };
            return;
        }
        list.innerHTML = `
            <table class="history-list">
                <thead><tr>
                    <th>Date</th><th class="hide-sm">Swings</th><th class="hide-sm">Level</th>
                    <th>Score</th><th class="hide-sm">Mechanics</th><th class="hide-sm">Consistency</th><th class="hide-sm">Hand speed</th><th></th>
                </tr></thead>
                <tbody>${state.reports.map(r => `
                    <tr data-id="${r.id}">
                        <td>${fmtDate(r.created_at)}${r.has_local_video ? ' <span class="tag-video">· video</span>' : ''}</td>
                        <td class="hide-sm num">${fmtNum(r.summary?.n_swings)}</td>
                        <td class="hide-sm">${esc(SKILLS[r.summary?.skill_level] || '')}</td>
                        <td class="num">${r.summary?.score_note ? `<span class="text-muted" title="${esc(r.summary.score_note)}">Not enough readable swings</span>` : `<strong>${fmtNum(r.summary?.swing_score)}</strong>`}</td>
                        <td class="hide-sm num">${fmtNum(r.summary?.mechanics)}</td>
                        <td class="hide-sm num">${r.summary?.variation ? `<span title="Speeds, stride and rotation vary ${fmtNum(r.summary.variation.cv_pct, 1)}% on average from swing to swing. Under 10% is steady, 20% or more is a lot.">${esc(r.summary.variation.label)} <span class="text-muted">±${fmtNum(r.summary.variation.cv_pct)}%</span></span>` : '—'}</td>
                        <td class="hide-sm num">${r.summary?.hand_speed_mph != null ? fmtNum(r.summary.hand_speed_mph, 1) + ' mph' : '—'}</td>
                        <td class="row-actions">
                            <a class="btn btn-ghost btn-sm" href="#/report/${r.id}">Open</a>
                            <button class="btn-link" type="button" data-act="delete">Delete</button>
                        </td>
                    </tr>`).join('')}
                </tbody>
            </table>`;
        list.querySelectorAll('[data-act="delete"]').forEach(btn => btn.onclick = async () => {
            if (btn.dataset.armed !== '1') { btn.dataset.armed = '1'; btn.textContent = 'Confirm delete'; return; }
            const id = +btn.closest('tr').dataset.id;
            try {
                await api(`/api/reports/${id}`, { method: 'DELETE' });
                window.BiostrikeVideo?.deleteReportVideos(id);
                renderHistoryPage();
            } catch (ex) { btn.textContent = ex.message; }
        });
    }

    // Swing score over time, oldest to newest, in the report's chart colours.
    function drawChart(reports) {
        const c = $('account-history-chart');
        const pts = reports.filter(r => r.summary?.swing_score != null).slice().reverse();
        c.style.display = pts.length >= 2 ? '' : 'none';
        if (pts.length < 2) return;
        const cssVar = App().cssVar || ((_, f) => f);
        const dpr = window.devicePixelRatio || 1, W = c.clientWidth || 600, H = 90;
        c.width = W * dpr; c.height = H * dpr; c.style.height = H + 'px';
        const ctx = c.getContext('2d'); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, W, H);
        const pad = 12, ys = pts.map(p => +p.summary.swing_score);
        const lo = Math.min(...ys, 40) - 5, hi = Math.max(...ys, 80) + 5;
        const x = i => pad + i * (W - 2 * pad) / (pts.length - 1), y = v => H - pad - (v - lo) / (hi - lo) * (H - 2 * pad);
        ctx.strokeStyle = cssVar('--chart-grid', '#e8e8ed'); ctx.lineWidth = 1;
        [lo + (hi - lo) / 2].forEach(v => { ctx.beginPath(); ctx.moveTo(pad, y(v)); ctx.lineTo(W - pad, y(v)); ctx.stroke(); });
        ctx.strokeStyle = cssVar('--accent', '#0071e3'); ctx.lineWidth = 2; ctx.lineJoin = 'round';
        ctx.beginPath(); ys.forEach((v, i) => i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))); ctx.stroke();
        ctx.fillStyle = cssVar('--accent', '#0071e3');
        ys.forEach((v, i) => { ctx.beginPath(); ctx.arc(x(i), y(v), 3, 0, Math.PI * 2); ctx.fill(); });
    }

    async function openReport(id) {
        if (!state.user) { location.replace('#/login'); return; }
        try {
            const rec = await api(`/api/reports/${id}`);
            const a = state.athletes.find(x => x.id === rec.athlete_id);
            hideAccount(false);
            await App().openSaved(rec, a?.name);
        } catch (ex) {
            location.hash = '#/history';
            setTimeout(() => { $('account-history-list').insertAdjacentHTML('afterbegin', `<p class="form-error">${esc(ex.message)}</p>`); }, 300);
        }
    }

    // ── upload modal: which player, pre-filled from their profile ─────────
    function setVal(id, v) { const el = $(id); if (el && v != null && v !== '') el.value = v; }
    function prefillModal(a) {
        if (!a) return;
        const h = units.ftIn(a.height_m);
        if (h) { setVal('height-ft', h.ft); setVal('height-in', h.inch); }
        setVal('weight-lbs', units.lb(a.weight_kg));
        setVal('athlete-age', age(a.birth_year));
        setVal('bat-weight-oz', units.oz(a.bat_mass_kg));
        setVal('bat-length-in', units.inch(a.bat_length_m));
        if (a.handedness !== undefined) setVal('athlete-handedness', a.handedness || '');
        App().setSkillLevel?.(a.skill_level);
    }
    function onModalOpen() {
        const row = $('modal-athlete-row');
        if (!row) return;
        row.classList.toggle('hidden', !state.user || !state.athletes.length);
        if (!state.user || !state.athletes.length) return;
        const a = currentAthlete();
        $('modal-athlete').innerHTML = athleteOptions(a?.id);
        $('modal-save-profile').checked = !a?.height_m;   // empty profile: offer to fill it
        prefillModal(a);
    }
    async function saveModalToProfile() {
        if (!state.user || !$('modal-save-profile')?.checked) return;
        const a = currentAthlete();
        if (!a) return;
        const d = App().getDemographics?.();
        if (!d) return;
        const ageVal = parseFloat($('athlete-age')?.value);
        const body = {
            ...a,
            height_m: +d.height_m.toFixed(4), weight_kg: +d.weight_kg.toFixed(2),
            bat_mass_kg: d.bat_mass_kg ? +d.bat_mass_kg.toFixed(4) : null,
            bat_length_m: d.bat_length_m ? +d.bat_length_m.toFixed(4) : null,
            handedness: d.handedness || null,
            skill_level: App().getSkillLevel?.() || a.skill_level,
            birth_year: Number.isFinite(ageVal) ? new Date().getFullYear() - ageVal : a.birth_year,
        };
        delete body.id; delete body.updated_at;
        try { await api(`/api/athletes/${a.id}`, { method: 'PUT', body }); await loadAthletes(); }
        catch (ex) { console.warn('[account] profile not updated:', ex.message); }
    }

    // ── public surface for app.js ─────────────────────────────────────────
    window.BiostrikeAccount = {
        get user() { return state.user; },
        authHeaders,
        uploadAthleteId: () => (state.user && currentAthlete()) ? currentAthlete().id : null,
        uploadAthleteName: () => (state.user && currentAthlete()) ? currentAthlete().name : null,
        markHasVideo(rid) { api(`/api/reports/${rid}`, { method: 'PATCH', body: { has_local_video: true } }).catch(() => {}); },
    };

    // ── wiring ────────────────────────────────────────────────────────────
    function wire() {
        document.querySelectorAll('[data-auth]').forEach(b => b.onclick = () => {
            history.replaceState(null, '', `#/${b.dataset.auth}`); setAuthMode(b.dataset.auth);
        });
        $('auth-form')?.addEventListener('submit', submitAuth);
        $('account-form')?.addEventListener('submit', saveAccount);
        // Leaving a saved report for a new analysis: it's no longer from History.
        $('btn-back')?.addEventListener('click', () => $('btn-history')?.classList.add('hidden'));
        $('add-athlete')?.addEventListener('click', () => {
            const card = athleteCard({ name: '', skill_level: 'high_school', handedness: 'right' }, true);
            $('athlete-list').prepend(card);
            card.querySelector('input')?.focus();
        });
        $('history-athlete')?.addEventListener('change', e => { selectAthlete(+e.target.value); renderHistoryPage(); });
        $('modal-athlete')?.addEventListener('change', e => {
            selectAthlete(+e.target.value);
            const a = currentAthlete();
            $('modal-save-profile').checked = !a?.height_m;
            prefillModal(a);
        });
        // Fires alongside app.js's own handler, which starts the analysis.
        $('btn-run-physics')?.addEventListener('click', saveModalToProfile);
        const modal = $('demo-modal');
        if (modal) new MutationObserver(() => { if (!modal.classList.contains('hidden')) onModalOpen(); })
            .observe(modal, { attributes: true, attributeFilter: ['class'] });
        window.addEventListener('hashchange', route);
        wireMenuKeys();
        // Guide: jump links scroll in place (a real #anchor would leave the page).
        document.querySelectorAll('[data-jump]').forEach(b => b.onclick = () =>
            $(b.dataset.jump)?.scrollIntoView({ behavior: 'smooth', block: 'start' }));
        // Its sample-report button opens a report; leave the guide first.
        document.querySelectorAll('#view-guide .js-demo').forEach(b =>
            b.addEventListener('click', () => { hideAccount(false); history.replaceState(null, '', location.pathname); }, true));
    }

    async function init() {
        wire();
        if (!CROSS_ORIGIN || token.get()) {
            try {
                state.user = (await api('/api/auth/me')).user;
                if (!state.user) token.set(null);    // expired or signed out elsewhere
                if (state.user) await loadAthletes();
            } catch (e) { state.user = null; }
        }
        App().refreshHistory?.();
        route();
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
