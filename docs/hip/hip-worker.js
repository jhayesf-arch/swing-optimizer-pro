// Runs hip_video.py in the browser (Pyodide), so swing videos are read on this
// device and never uploaded. The Python files here are copies of the ones in
// backend/ (tools/sync_hip.sh). Loaded only when a folder with videos is chosen.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.27.2/full/';
let ready = null;

function start(base) {
    importScripts(PYODIDE + 'pyodide.js');
    return (async () => {
        const py = await loadPyodide({ indexURL: PYODIDE });
        await py.loadPackage(['numpy', 'scipy', 'pandas', 'opencv-python'], { messageCallback: () => {} });
        for (const f of ['signals.py', 'hip_video.py', 'hip_video_model.npz']) {
            const r = await fetch(base + f + '?v=2');
            if (!r.ok) throw new Error('missing ' + f);
            py.FS.writeFile('/home/pyodide/' + f, new Uint8Array(await r.arrayBuffer()));
        }
        await py.runPythonAsync(`
import json, numpy as np, hip_video as H
from signals import read_trc
_plan = None

def plan(trc, cams, hand):
    global _plan
    cams = cams.to_py()
    try:
        _plan = H.plan(read_trc(trc), {c: {'keypoints': bytes(v['keypoints']), 'calib': bytes(v['calib'])} for c, v in cams.items()},
                       {c: v['count'] for c, v in cams.items()}, hand or None)
    except H.NotMeasured as e:
        return json.dumps({'reason': str(e)})
    return json.dumps({'video': _plan['video'], 'frames': _plan['frames']})

def finish(idx, data, w, h):
    a = np.frombuffer(data.to_py(), np.uint8).reshape(-1, h, w)
    try:
        return json.dumps({'result': H.finish(_plan, {int(i): a[n] for n, i in enumerate(idx.to_py())})})
    except H.NotMeasured as e:
        return json.dumps({'reason': str(e)})
`);
        return py;
    })();
}

onmessage = async ({ data }) => {
    try {
        if (!ready) ready = start(data.base);
        const py = await ready;
        let out = '{}';   // op 'load' only starts the reader
        if (data.op === 'plan') out = py.globals.get('plan')(data.trc, data.cams, data.hand);
        if (data.op === 'finish') out = py.globals.get('finish')(data.idx, data.gray, data.w, data.h);
        postMessage({ id: data.id, ok: true, out: JSON.parse(out) });
    } catch (e) {
        postMessage({ id: data.id, ok: false, error: String(e && e.message || e).slice(-300) });
    }
};
