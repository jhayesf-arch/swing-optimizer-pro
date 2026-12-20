// Swing video: kept on the user's own device, never uploaded.
//
// The analysis server only ever receives the motion files. The video plays from
// a local object URL, and when a report is saved to an account a copy is kept in
// this browser's IndexedDB under the report's id, so it replays from History on
// the same device. Every storage call is wrapped: a private window or blocked
// storage just means no video, never a broken report.
(function () {
    'use strict';

    const VIDEO_RE = /\.(mp4|mov|m4v)$/i;
    const isVideo = f => !!f && (VIDEO_RE.test(f.name || '') || /^video\//.test(f.type || ''));

    // OpenCap's synced videos are named after the trial, often with a suffix.
    const stemOf = name => String(name || '')
        .replace(/\.[^.]+$/, '')
        .replace(/[_-](sync|syncd|synced|video|cam\d*)$/i, '')
        .toLowerCase();

    // Pick the video for one swing: same name first; if there is exactly one
    // swing and one video, they belong together whatever they're called.
    function pickVideoFor(motName, videos, nSwings) {
        const list = (videos || []).filter(isVideo);
        if (!list.length) return null;
        const want = stemOf(motName);
        const exact = list.find(v => stemOf(v.name) === want);
        if (exact) return exact;
        const loose = list.find(v => stemOf(v.name).includes(want) || want.includes(stemOf(v.name)));
        if (loose) return loose;
        return (nSwings === 1 && list.length === 1) ? list[0] : null;
    }

    // One object URL per Blob, revoked when replaced, so long sessions don't leak.
    const urls = new Map();
    function urlFor(blob) {
        if (!blob) return null;
        if (!urls.has(blob)) urls.set(blob, URL.createObjectURL(blob));
        return urls.get(blob);
    }
    function releaseAll(keep) {
        for (const [blob, url] of urls) {
            if (blob !== keep) { URL.revokeObjectURL(url); urls.delete(blob); }
        }
    }

    // ── IndexedDB ─────────────────────────────────────────────────────────
    const DB = 'biostrike', STORE = 'swing_videos';
    function open() {
        return new Promise((resolve, reject) => {
            let req;
            try { req = indexedDB.open(DB, 1); } catch (e) { reject(e); return; }
            req.onupgradeneeded = () => req.result.createObjectStore(STORE);
            req.onsuccess = () => resolve(req.result);
            req.onerror = () => reject(req.error);
        });
    }
    async function run(mode, fn) {
        const db = await open();
        try {
            return await new Promise((resolve, reject) => {
                const tx = db.transaction(STORE, mode);
                const req = fn(tx.objectStore(STORE));
                tx.oncomplete = () => resolve(req && req.result);
                tx.onerror = () => reject(tx.error);
                tx.onabort = () => reject(tx.error);
            });
        } finally { db.close(); }
    }
    // Each record is { blob, offset }: the contact-mark offset only means
    // something next to the video it lines up, so they're stored together.
    async function saveVideo(key, blob, offset = 0) {
        try { await run('readwrite', s => s.put({ blob, offset: +offset || 0 }, String(key))); return true; }
        catch (e) { console.warn('[video] not saved on this device:', e); return false; }
    }
    async function loadVideo(key) {
        try {
            const rec = await run('readonly', s => s.get(String(key)));
            return rec && rec.blob ? rec : null;
        } catch (e) { return null; }
    }
    async function setOffset(key, offset) {
        const rec = await loadVideo(key);
        if (rec) await saveVideo(key, rec.blob, offset);
    }
    async function deleteVideo(key) {
        try { await run('readwrite', s => s.delete(String(key))); } catch (e) { /* nothing to remove */ }
    }

    // Every video kept for one report: the report id alone, or "id:swing".
    async function deleteReportVideos(rid) {
        try {
            const keys = (await run('readonly', s => s.getAllKeys())) || [];
            const mine = keys.filter(k => k === String(rid) || String(k).startsWith(rid + ':'));
            if (mine.length) await run('readwrite', s => { mine.forEach(k => s.delete(k)); return null; });
        } catch (e) { /* nothing to remove */ }
    }

    window.BiostrikeVideo = { isVideo, stemOf, pickVideoFor, urlFor, releaseAll, saveVideo, loadVideo, setOffset, deleteVideo, deleteReportVideos };
})();
