// Hip turn from swing videos, on this device. Reads an OpenCap download folder,
// pulls the needed video frames with the browser's own decoder, and hands them to
// hip-worker.js. Only the numbers that come back are ever sent to the server.
(function () {
    'use strict';
    const BASE = new URL('hip/', document.baseURI).href;
    let worker = null, seq = 0;
    const waiting = new Map();

    function call(msg, transfer) {
        if (!worker) {
            worker = new Worker(BASE + 'hip-worker.js?v=2');
            const fail = e => { waiting.forEach(w => w.reject(new Error(e.message || 'worker failed'))); waiting.clear(); worker = null; };
            worker.onerror = fail;
            worker.onmessage = ({ data }) => {
                const w = waiting.get(data.id); waiting.delete(data.id);
                if (w) data.ok ? w.resolve(data.out) : w.reject(new Error(data.error));
            };
        }
        return new Promise((resolve, reject) => {
            const id = ++seq;
            waiting.set(id, { resolve, reject });
            worker.postMessage({ id, base: BASE, ...msg }, transfer || []);
        });
    }

    // ── An OpenCap folder's files, by role ────────────────────────────────
    const stem = n => n.replace(/\.[^.]+$/, '');
    function sortFolder(files) {
        const out = { mot: [], trc: [], osim: null, videos: [], trials: {} };
        for (const f of files) {
            const p = (f.webkitRelativePath || f.name).split('/'), name = p[p.length - 1], low = name.toLowerCase();
            if (name.startsWith('.')) continue;
            const still = /static|neutral|calib/.test(low);
            if (low.endsWith('.mot') && !still) out.mot.push(f);
            else if (low.endsWith('.trc') && !still) out.trc.push(f);
            else if (low.endsWith('.osim') && (!out.osim || /scaled/.test(low))) out.osim = f;
            const v = p.lastIndexOf('Videos');
            const cam = v >= 0 && /^Cam\d+$/.test(p[v + 1] || '') ? p[v + 1] : null;
            if (!cam) continue;
            const slot = t => ((out.trials[t] ||= {})[cam] ||= {});
            if (/_keypoints\.pkl$/.test(name)) slot(name.replace(/_keypoints\.pkl$/, '')).keypoints = f;
            else if (name === 'cameraIntrinsicsExtrinsics.pickle') (out.calib ||= {})[cam] = f;
            else if (/\.(mov|mp4)$/i.test(name)) {
                if (/_sync\./i.test(name)) out.videos.push(f);          // small and in step: for replay
                else slot(stem(name)).video = f;
            }
        }
        for (const t of Object.keys(out.trials)) {
            for (const [cam, s] of Object.entries(out.trials[t])) {
                s.calib = out.calib?.[cam];
                if (!s.keypoints || !s.video || !s.calib) delete out.trials[t][cam];
            }
            if (!Object.keys(out.trials[t]).length) delete out.trials[t];
        }
        return out;
    }

    // ── Exact frame times, from the file's own index (MP4/MOV boxes) ──────
    async function frameTimes(file) {
        const dv = async (at, n) => new DataView(await file.slice(at, at + n).arrayBuffer());
        const type = (d, o) => String.fromCharCode(d.getUint8(o), d.getUint8(o + 1), d.getUint8(o + 2), d.getUint8(o + 3));
        let at = 0, moov = null;
        while (at + 8 <= file.size && !moov) {
            const d = await dv(at, 16);
            let size = d.getUint32(0);
            if (size === 1) size = Number(d.getBigUint64(8)); else if (size === 0) size = file.size - at;
            if (type(d, 4) === 'moov') moov = await dv(at, size);
            if (size < 8) break;
            at += size;
        }
        if (!moov) throw new Error('no video index');
        const kids = (from, to) => {
            const r = [];
            for (let o = from; o + 8 <= to;) { const s = moov.getUint32(o); if (s < 8) break; r.push([type(moov, o + 4), o + 8, o + s]); o += s; }
            return r;
        };
        const get = (list, t) => list.find(k => k[0] === t);
        for (const [t, a, b] of kids(8, moov.byteLength)) {
            if (t !== 'trak') continue;
            const trak = kids(a, b), mdia = get(trak, 'mdia'); if (!mdia) continue;
            const m = kids(mdia[1], mdia[2]), hd = get(m, 'hdlr');
            if (!hd || type(moov, hd[1] + 8) !== 'vide') continue;
            const mh = get(m, 'mdhd')[1], scale = moov.getUint32(mh + (moov.getUint8(mh) === 1 ? 20 : 12));
            const minf = get(m, 'minf'), stbl = get(kids(minf[1], minf[2]), 'stbl'), st = kids(stbl[1], stbl[2]);
            const pts = [], stts = get(st, 'stts')[1];
            for (let i = 0, n = moov.getUint32(stts + 4), clock = 0; i < n; i++) {
                const c = moov.getUint32(stts + 8 + i * 8), dt = moov.getUint32(stts + 12 + i * 8);
                for (let k = 0; k < c; k++) { pts.push(clock); clock += dt; }
            }
            const ctts = get(st, 'ctts');
            if (ctts) for (let i = 0, n = moov.getUint32(ctts[1] + 4), s = 0; i < n; i++) {
                const c = moov.getUint32(ctts[1] + 8 + i * 8), off = moov.getInt32(ctts[1] + 12 + i * 8);
                for (let k = 0; k < c; k++) pts[s++] += off;
            }
            let shift = 0;
            const edts = get(trak, 'edts'), elst = edts && get(kids(edts[1], edts[2]), 'elst');
            if (elst && moov.getUint8(elst[1]) === 0 && moov.getUint32(elst[1] + 4) >= 1) shift = Math.max(0, moov.getInt32(elst[1] + 12));
            return pts.sort((x, y) => x - y).map(x => (x - shift) / scale);
        }
        throw new Error('no video track');
    }

    async function readFrames(file, times, want) {
        const v = document.createElement('video'), url = URL.createObjectURL(file);
        v.muted = true; v.playsInline = true; v.preload = 'auto';
        const on = (ok, ms) => new Promise((res, rej) => {
            const t = setTimeout(() => done(rej, new Error('video timed out')), ms);
            const done = (f, x) => { clearTimeout(t); v.removeEventListener(ok, good); v.removeEventListener('error', bad); f(x); };
            const good = () => done(res), bad = () => done(rej, new Error("this browser can't play the video"));
            v.addEventListener(ok, good); v.addEventListener('error', bad);
        });
        try {
            const loaded = on('loadeddata', 20000); v.src = url; await loaded;
            const w = v.videoWidth, h = v.videoHeight, c = new OffscreenCanvas(w, h), x = c.getContext('2d', { willReadFrequently: true });
            const idx = want.filter(i => i < times.length), gray = new Uint8Array(idx.length * w * h);
            for (let n = 0; n < idx.length; n++) {
                const i = idx[n], gap = (times[i + 1] ?? times[i] + 1 / 60) - times[i];
                const seeked = on('seeked', 8000); v.currentTime = times[i] + gap / 2; await seeked;
                x.drawImage(v, 0, 0, w, h);
                const px = x.getImageData(0, 0, w, h).data;
                for (let p = 0, o = n * w * h; p < px.length; p += 4, o++) gray[o] = (px[p] * 4899 + px[p + 1] * 9617 + px[p + 2] * 1868 + 8192) >> 14;
            }
            return { idx, gray, w, h };
        } finally { v.removeAttribute('src'); v.load(); URL.revokeObjectURL(url); }
    }

    // folder: sortFolder(); hand: 'right', 'left' or '' to go by the way each swing turns. Returns { hips: {stem: numbers}, skipped: {reason: count} }.
    async function readHips(folder, hand, progress) {
        const hips = {}, skipped = {}, skip = r => { skipped[r] = (skipped[r] || 0) + 1; };
        const trc = new Map(folder.trc.map(f => [stem(f.name), f]));
        const jobs = folder.mot.map(f => stem(f.name)).filter(s => folder.trials[s] && trc.has(s));
        if (jobs.length) { progress?.(0, jobs.length, true); await call({ op: 'load' }); }
        for (let n = 0; n < jobs.length; n++) {
            progress?.(n, jobs.length, false);
            try {
                const cams = {}, times = {}, t = folder.trials[jobs[n]];
                for (const [cam, s] of Object.entries(t)) {
                    times[cam] = await frameTimes(s.video);
                    cams[cam] = { keypoints: new Uint8Array(await s.keypoints.arrayBuffer()), calib: new Uint8Array(await s.calib.arrayBuffer()), count: times[cam].length };
                }
                const p = await call({ op: 'plan', trc: await trc.get(jobs[n]).text(), cams, hand });
                if (p.reason) { skip(p.reason); continue; }
                const f = await readFrames(t[p.video].video, times[p.video], p.frames);
                const r = await call({ op: 'finish', idx: f.idx, gray: f.gray, w: f.w, h: f.h }, [f.gray.buffer]);
                if (r.reason) skip(r.reason); else hips[jobs[n]] = r.result;
            } catch (e) { console.warn('[hip]', jobs[n], e); skip(/can't play/.test(e.message) ? e.message : 'the video could not be read'); }
        }
        if (!hand) {   // side not known: swings that turned the other way from most are tracking errors
            const all = Object.entries(hips), left = all.filter(([, v]) => v.left).length * 2 > all.length;
            all.filter(([, v]) => v.left !== left).forEach(([k]) => { delete hips[k]; skip('it turned the other way from the rest'); });
        }
        return { hips, skipped, total: jobs.length };
    }

    window.BiostrikeHip = { sortFolder, readHips, frameTimes, hasVideos: f => Object.keys(f.trials).length > 0 };
})();
