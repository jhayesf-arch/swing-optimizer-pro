const DEMO_DIAGNOSIS = {
    swing_score: 87.3,
    efficiency_score: 82,
    // Computed by backend/mechanics_score.py from this demo's own metrics.
    mechanics_score: {"version":"mechanics_v2","score":89,"coverage":1.0,"parts_scored":5,"parts_total":5,"skill_level":"college","components":[{"key":"sequencing","label":"Sequencing","weight":0.25,"tier":"A","source":"Nakata et al. 2014; Taguchi et al. 2023; Escamilla et al. 2009; Welch et al. 1995","value":48.0,"unit":"ms","reference":"pelvis peaks 15-55 ms before torso","score":100.0,"status":"scored","reason":""},{"key":"separation","label":"Hip-shoulder separation","weight":0.2,"tier":"A","source":"Fleisig et al. 2013; Hoechstetter et al. 2026","value":44.1,"unit":"\u00b0","reference":"25-50\u00b0 at this level","score":97.4,"status":"scored","reason":""},{"key":"pelvis_drive","label":"Pelvis drive","weight":0.25,"tier":"A","source":"Escamilla et al. 2009; Welch et al. 1995; Nakata et al. 2014; Punchihewa et al. 2020","value":714.0,"unit":"\u00b0/s","reference":"590-678\u00b0/s peak; peak 70-140 ms after plant","score":100.0,"status":"scored","reason":""},{"key":"lead_leg_block","label":"Lead-leg block","weight":0.15,"tier":"B","source":"Escamilla et al. 2009; Perrett 2024","value":19.4,"unit":"\u00b0","reference":"30-59\u00b0 of extension at this level","score":32.3,"status":"scored","reason":""},{"key":"stride","label":"Stride","weight":0.1,"tier":"A","source":"Escamilla et al. 2009","value":0.74,"unit":"\u00d7 height","reference":"0.38-0.48 \u00d7 height at this level","score":100.0,"status":"scored","reason":""}],"note":null},
    metrics: {
        estimated_hand_speed_mph: 24.2, max_hand_speed_mph: 24.2,
        max_separation_deg: 44.1, peak_hip_power_W: 3820, hip_power_per_kg: 14.2,
        sequence_timing_ms: 48, energy_transfer_proxy_pct: 52.3,
        torso_to_pelvis_rot_ratio: 1.31, total_energy_transfer_J: 412,
        stride_efficiency_pct: 94, stride_ratio: 0.74, proper_sequence: true,
        pelvis_ke_J: 98.4, torso_ke_J: 74.1, arm_ke_J: 61.2, bat_ke_J: 38.7,
        time_to_contact_s: 0.155, rotational_acceleration_deg_s2: 8400,
        pelvis_torso_contribution_pct: 44.2,
        // Pelvis & lower half. Values sit in the ranges the literature reports for
        // a well-sequenced swing, so the demo shows the panel as it looks when the
        // capture is good rather than as an empty shell.
        peak_pelvis_omega_3d_deg_s: 714, time_to_peak_pelvis_from_plant_ms: 78,
        time_to_peak_pelvis_ms: 145, pelvis_rotation_at_contact_deg: 52.4,
        x_factor_stretch_deg: 13.6, torso_arm_sequence_gap_ms: 41,
        pelvis_decel_rate_deg_s2: 9200, peak_lead_hip_ir_torque_Nm: 46.8,
        peak_grf_vert_N: 1350, peak_grf_vert_BW: 1.62, peak_grf_ap_N: 480, peak_grf_ml_N: 320,
        peak_contact_force_N: 940, contact_impulse_Ns: 31.5,
        // Bottom-up ID demo values, in the range the literature reports for a
        // full-effort adult right-handed baseball swing (Nesbit 2005;
        // Fortenbaugh 2011). Lead > trail, as expected.
        peak_hip_moment_id_l_Nm: 320, peak_hip_moment_id_r_Nm: 210,
        peak_knee_moment_id_l_Nm: 195, peak_knee_moment_id_r_Nm: 120,
        peak_ankle_moment_id_l_Nm: 140, peak_ankle_moment_id_r_Nm: 85,
        peak_hip_force_id_l_N: 1180, peak_knee_force_id_l_N: 1220,
        pelvis_rotation_excursion_deg: 79, contact_detection_method: 'peak_hand_speed',
    },
    findings: [
        'Optimal Proximal-to-Distal Kinetic Chain demonstrated.',
        'Elite X-Factor Separation Stretch (44.1°).',
        'Elite Lower-Half Power Generation.',
        'Elite Distal Energy Amplification (52.3%).',
        'Excellent Torso-to-Pelvis Velocity Amplification (1.31).',
        'Good Total Kinetic Chain Energy (412 J, 15.3 J/kg).',
        'Efficient Stride Mechanics & Center of Mass Control.',
    ],
    recommendations: [
        'Good foundation. To push toward elite: focus on violent hip deceleration at front foot plant to whip stored energy into the torso and arms.',
        'Focus on lead-leg bracing at contact and sequential deceleration of the pelvis to whip maximum energy into the hands.',
    ],
    phase_report: {
        skill_level: 'college',
        swing_score: 87.3,
        swing_score_detail: {"version":"swing_v2","score":87.3,"coverage":1.0,"parts_scored":12,"parts_total":12,"skill_level":"college","components":[{"key":"hand_speed","label":"Hand / Bat Speed","weight":0.15,"value":24.2,"unit":null,"score":93.3,"status":"scored","reason":""},{"key":"sequence_quality","label":"Sequence Quality","weight":0.15,"value":48,"unit":null,"score":100.0,"status":"scored","reason":""},{"key":"torso_speed","label":"Peak Torso Speed","weight":0.12,"value":880,"unit":null,"score":100.0,"status":"scored","reason":""},{"key":"max_hip_shoulder_separation","label":"Max Hip-Shoulder Separation","weight":0.12,"value":44.1,"unit":null,"score":87.7,"status":"scored","reason":""},{"key":"lead_leg_block","label":"Lead-Leg Block","weight":0.1,"value":19.4,"unit":null,"score":32.3,"status":"scored","reason":""},{"key":"pelvis_speed","label":"Peak Pelvis Speed","weight":0.08,"value":714,"unit":null,"score":100.0,"status":"scored","reason":""},{"key":"torso_coil_at_plant","label":"Torso Coil at Plant","weight":0.06,"value":12.0,"unit":null,"score":87.5,"status":"scored","reason":""},{"key":"stride_length","label":"Stride Length","weight":0.06,"value":0.74,"unit":null,"score":100.0,"status":"scored","reason":""},{"key":"pelvis_direction_at_contact","label":"Pelvis Direction at Contact","weight":0.06,"value":18,"unit":null,"score":85.0,"status":"scored","reason":""},{"key":"upper_torso_direction_at_contact","label":"Upper Torso Direction at Contact","weight":0.05,"value":28,"unit":null,"score":71.4,"status":"scored","reason":""},{"key":"pelvis_rotation_range","label":"Pelvis Total Rotation Range","weight":0.025,"value":68,"unit":null,"score":92.9,"status":"scored","reason":""},{"key":"upper_torso_rotation_range","label":"Upper Torso Total Rotation Range","weight":0.025,"value":92,"unit":null,"score":92.5,"status":"scored","reason":""}],"informational":["negative_move","forward_move","kinetic_chain_efficiency","follow_through_quality"],"note":null},
        overall_percentile: 71,
        percentile_basis: 'benchmark',
        percentile_library_dims: 0,
        lead_leg_block: { lead_leg_block_deg: 19.4, lead_side: 'l', lead_knee_peak_flex_deg: 46.1, lead_knee_flex_at_contact_deg: 26.7 },
        phases: {
            balance_load: { label: 'Balance & Head Movement', icon: '', avg_stars: 4.3, badge: 'satisfactory', dimensions: [
                { key: 'head_movement_load', label: 'Head Movement: Load & Stride', value: '7.2', unit: 'cm', stars: 4, badge: 'satisfactory', description: 'How far the head travels during the load and stride, from stance to foot plant. Some travel comes with the stride; coaches want the head to stay over the back hip rather than drift forward with it. Estimated from the upper trunk (no head markers in the capture). Forward +6.1 cm, drop +1.4 cm.' },
                { key: 'head_movement_swing', label: 'Head Movement: Swing', value: '3.1', unit: 'cm', stars: 5, badge: 'excellent', description: 'How far the head travels during the swing, from foot plant to contact. Coaches want a quiet head here: the body turns under it. Estimated from the upper trunk (no head markers in the capture). Forward +2.4 cm, drop +0.7 cm.' },
                { key: 'com_balance', label: 'Center of Mass at Contact', value: '3.5', unit: '% off centre', stars: 5, badge: 'excellent', description: "Where the body's centre of mass sits between the feet at contact. Coaches look for roughly centred (40-65 % of the way to the front foot). This swing: 56 % of the way to the front foot." },
                { key: 'finish_balance', label: 'Finish Balance', value: '7.8', unit: 'cm drift', stars: 3, badge: 'satisfactory', description: 'How much the body is still moving after contact (centre of mass travel 0.3-0.8 s later), and whether the front foot steps out to catch it.' },
            ]},
            stride: { label: 'Stride', icon: '', avg_stars: 4.0, badge: 'satisfactory', dimensions: [
                { key: 'negative_move', label: 'Negative Move', value: '0.06', unit: 'm', stars: 4, percentile: 74, badge: 'satisfactory', description: 'Good backward weight shift before stride.' },
                { key: 'torso_coil_at_plant', label: 'Torso Coil at Plant', value: '12.0', unit: '°', stars: 4, percentile: 72, badge: 'satisfactory', description: 'Shoulders stay closed to the hips as the front foot lands. Skilled hitters: about 13-14° (Escamilla 2009).' },
                { key: 'stride_length', label: 'Stride Length', value: '0.74', unit: 'x Ht', stars: 5, percentile: 92, badge: 'excellent', description: 'Good stride length relative to height.' },
                { key: 'forward_move', label: 'Forward Move', value: '94', unit: '%', stars: 4, percentile: 73, badge: 'satisfactory', description: 'Efficient forward momentum.' },
            ]},
            power_move: { label: 'Power Move', icon: '', avg_stars: 4.3, badge: 'excellent', dimensions: [
                { key: 'max_hip_shoulder_separation', label: 'Max Hip-Shoulder Separation', value: '44.1', unit: '°', stars: 5, percentile: 88, badge: 'excellent', description: 'Elite X-Factor separation.' },
                { key: 'pelvis_speed', label: 'Peak Pelvis Speed', value: '714', unit: '°/s', stars: 5, percentile: 92, badge: 'excellent', description: 'Fastest the hips turn. Skilled hitters reach about 630-715°/s.' },
                { key: 'torso_speed', label: 'Peak Torso Speed', value: '880', unit: '°/s', stars: 5, percentile: 92, badge: 'excellent', description: 'Fastest the chest turns. Separates adult from youth hitters: 857 vs 717°/s (Escamilla 2009).' },
                { key: 'pelvis_rotation_range', label: 'Pelvis Total Rotation Range', value: '68', unit: '°', stars: 4, percentile: 79, badge: 'satisfactory', description: 'Good pelvis rotation range.' },
                { key: 'upper_torso_rotation_range', label: 'Upper Torso Rotation Range', value: '92', unit: '°', stars: 4, percentile: 75, badge: 'satisfactory', description: 'Good shoulder rotation range.' },
            ]},
            contact: { label: 'Contact & Follow-Through', icon: '', avg_stars: 3.5, badge: 'satisfactory', dimensions: [
                { key: 'pelvis_direction_at_contact', label: 'Pelvis Direction at Contact', value: '18', unit: '°', stars: 4, percentile: 72, badge: 'satisfactory', description: 'Hips well open at contact.' },
                { key: 'upper_torso_direction_at_contact', label: 'Upper Torso Direction at Contact', value: '28', unit: '°', stars: 3, percentile: 50, badge: 'satisfactory', description: 'Shoulders moderately open.' },
                { key: 'lead_leg_block', label: 'Lead-Leg Block', value: '19.4', unit: '° ext', stars: 2, percentile: 32, badge: 'off_target', description: 'Lead (front) knee straightening from foot plant to contact. A firm, extending front leg posts up and whips energy into the barrel (Escamilla 2009; Perrett 2024).' },
                { key: 'kinetic_chain_efficiency', label: 'Energy Transfer (proxy)', value: '52.3', unit: '%', stars: 5, percentile: 86, badge: 'excellent', description: 'Elite distal energy transfer.' },
                { key: 'sequence_quality', label: 'Sequence Quality', value: '48', unit: 'ms', stars: 4, percentile: 74, badge: 'satisfactory', description: 'Good proximal-to-distal sequence timing.' },
                { key: 'hand_speed', label: 'Hand / Bat Speed', value: '24.2', unit: 'mph', stars: 4, percentile: 77, badge: 'satisfactory', description: 'Above average hand speed for college level (Blast benchmark: 21-25 mph).' },
                { key: 'follow_through_quality', label: 'Follow-Through Quality', value: '42', unit: '°', stars: 3, percentile: 61, badge: 'satisfactory', description: 'Adequate follow-through arc.' },
            ]},
        },
        prescriptions: [
            {"priority": 1, "key": "lead_leg_block", "label": "Lead-Leg Block", "stars": 2, "percentile": 30, "impact": 0.3, "cue": "Post up on a firm, straightening front leg", "drill": "Rear-foot-elevated split squats for front-leg strength + \"step-back / walkaway\" swings to feel the lead knee brace and extend into contact.", "why": "Faster hitters extend the lead knee more into contact (Escamilla 2009; Perrett 2024) — a soft front leg leaks energy that should whip into the barrel."},
            {"priority": 2, "key": "upper_torso_direction_at_contact", "label": "Upper Torso Direction at Contact", "stars": 3, "percentile": 50, "impact": 0.1, "cue": "Let the chest arrive slightly behind the hips", "drill": "Connection-ball tee work to keep the torso stacked and sequenced behind the pelvis into contact.", "why": "Shoulders that fly open early spend separation too soon; too closed and the barrel drags."},
        ],
    },
    grf_estimation: {},
};

// Representative proximal-to-distal kinematic sequence for the demo swing.
// (Real analyses receive this from the backend as diagnosis.kinematic_sequence.)
DEMO_DIAGNOSIS.kinematic_sequence = (function () {
    const peaks = { 'Pelvis': [118, 705], 'Torso': [140, 930], 'Lead Arm': [158, 1120], 'Hands/Bat': [173, 1325] };
    const widths = { 'Pelvis': 50, 'Torso': 44, 'Lead Arm': 37, 'Hands/Bat': 31 };
    const time_ms = [], series = { 'Pelvis': [], 'Torso': [], 'Lead Arm': [], 'Hands/Bat': [] };
    for (let t = 0; t <= 215; t += 3) {
        time_ms.push(t);
        for (const k in peaks) {
            const [pt, pv] = peaks[k], w = widths[k];
            series[k].push(Math.round(pv * Math.exp(-((t - pt) ** 2) / (2 * w * w))));
        }
    }
    const peakObj = {};
    for (const k in peaks) peakObj[k] = { t_ms: peaks[k][0], value: peaks[k][1] };
    return { time_ms, series, peaks: peakObj, contact_ms: 173, units: 'deg/s' };
})();

document.addEventListener('DOMContentLoaded', () => {
    // -----------------------------------------
    // Elements
    // -----------------------------------------
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const trcInput = document.getElementById('trc-input');
    const trcLabel = document.getElementById('trc-label');
    // Optional dynamics inputs: a reference (Cortex / OpenCap sim / OpenSim .sto)
    // to compare against, and the athlete's scaled .osim for OpenSim ID.
    const refInput = document.getElementById('ref-input');
    const modelInput = document.getElementById('model-input');
    const dynLabel = document.getElementById('dyn-label');
    // Swing videos stay in the browser (see video.js); never sent to the server.
    const videoInput = document.getElementById('video-input');
    const videoLabel = document.getElementById('video-label');

    const uploadSection = document.getElementById('upload-section');
    const resultsSection = document.getElementById('results-section');
    const btnBack = document.getElementById('btn-back');
    const loadingOverlay = document.getElementById('loading-overlay');
    
    const errorToast = document.getElementById('error-toast');
    const errorMessage = document.getElementById('error-message');
    const closeToast = document.getElementById('close-toast');
    
    // Resolve a design token from style.css (canvas and WebGL cannot read var()).
    const cssVar = (name, fallback) =>
        (getComputedStyle(document.documentElement).getPropertyValue(name) || '').trim() || fallback;

    const API_BASE = window.location.hostname.includes('github.io')
        ? 'https://swing-optimizer-pro.onrender.com'
        : '';

    // Marks requests as coming from this page (the server's CSRF guard).
    const API_HEADERS = { 'X-Requested-With': 'biostrike' };
    // Plus the sign-in token on the GitHub Pages copy (account.js), so analyses
    // there are saved to the signed-in athlete's history too.
    const uploadHeaders = () => window.BiostrikeAccount?.authHeaders?.() || API_HEADERS;

    // User-facing wording. Raw server detail (exceptions, setup hints) stays in
    // the server log; the report only ever shows these plain sentences.
    const UPLOAD_FAILED = 'We couldn’t analyze that swing. Make sure it’s the .mot file exported from OpenCap and try again.';
    const COACH_OFFLINE = 'The AI coach is offline right now. Your report is complete; check back later to ask about it.';
    // 'high_school' -> 'High school', 'off_target' -> 'Off target'
    const humanize = k => {
        const t = String(k || '').replace(/_/g, ' ').trim();
        return t ? t.charAt(0).toUpperCase() + t.slice(1) : '';
    };
    // Who and when the open report is for. Set before renderDashboard by the
    // demo, history and account code; otherwise "Swing report · today".
    let reportMeta = { athlete: null, date: null };
    function reportTitle() {
        const d = reportMeta.date ? new Date(reportMeta.date) : new Date();
        const when = d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
        return `${reportMeta.athlete || 'Swing report'} · ${when}`;
    }

    // -----------------------------------------
    // State
    // -----------------------------------------
    let pendingUploadFiles = [];
    let selectedSkillLevel = 'high_school';
    let lastAnalysis = null;
    // Multi-swing analysis: one entry per selectable view (Average + each swing).
    let analysisViews = [];
    let currentViewFilename = '';
    let droppedTrcFiles = [];   // .trc files dropped together with the .mot files
    let pendingVideoFiles = []; // swing videos dropped or chosen with the .mot files
    let pendingFolder = null;   // an OpenCap download folder, sorted by hip/hip.js
    // The video for the report on screen: { blob, url, offset, onOffset } or null.
    let currentVideo = null;
    // Free-text caveat about how the swings were captured (equipment, quality).
    // Passed to the coach so it won't compare e.g. dry-stick swings to bat norms.
    let captureNote = null;

    // -----------------------------------------
    // Init
    // -----------------------------------------
    checkBackendHealth();
    initCoach();
    initSkillPills();

    // -----------------------------------------
    // Skill Level Pills
    // -----------------------------------------
    function initSkillPills() {
        document.querySelectorAll('.skill-pill').forEach(pill => {
            pill.addEventListener('click', () => {
                document.querySelectorAll('.skill-pill').forEach(p => p.classList.remove('active'));
                pill.classList.add('active');
                selectedSkillLevel = pill.dataset.level;
            });
        });
    }

    // -----------------------------------------
    // Event Listeners
    // -----------------------------------------
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    dropZone.addEventListener('dragleave', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
    });
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            promptDemographicsForUpload(Array.from(e.dataTransfer.files));
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            promptDemographicsForUpload(Array.from(e.target.files));
        }
    });

    // A whole OpenCap folder: motion, markers, model and videos in one pick. The hips
    // are read from the videos on this device; only the numbers are sent.
    const folderInput = document.getElementById('folder-input');
    const folderLabel = document.getElementById('folder-label');
    if (folderInput) folderInput.addEventListener('change', () => {
        const files = Array.from(folderInput.files || []);
        folderInput.value = '';
        if (!files.length) return;
        const f = window.BiostrikeHip.sortFolder(files);
        if (!f.mot.length) { showError('No swings (.mot files) found in that folder. Choose the folder OpenCap downloaded.'); return; }
        promptDemographicsForUpload([...f.mot, ...f.trc, ...f.videos]);
        pendingFolder = f;
        const n = Object.keys(f.trials).length;
        folderLabel.textContent = `${f.mot.length} swing${f.mot.length === 1 ? '' : 's'} found` + (n ? ', hips will be read from the videos on this device' : ', no videos to read the hips from');
    });

    trcInput.addEventListener('change', (e) => {
        const n = e.target.files.length;
        if (n) {
            trcLabel.textContent = n === 1 ? `Added ${e.target.files[0].name}` : `Added ${n} marker files`;
        }
    });

    function updateDynLabel() {
        const parts = [];
        const nr = refInput && refInput.files ? refInput.files.length : 0;
        if (nr) parts.push(nr === 1 ? `Added ${refInput.files[0].name}` : `Added ${nr} references`);
        if (modelInput && modelInput.files && modelInput.files[0]) parts.push(`Added ${modelInput.files[0].name}`);
        if (dynLabel) dynLabel.textContent = parts.join('  ·  ');
    }
    if (refInput) refInput.addEventListener('change', updateDynLabel);
    function setPendingVideos(list) {
        pendingVideoFiles = (list || []).filter(f => window.BiostrikeVideo?.isVideo(f));
        if (videoLabel) videoLabel.textContent = !pendingVideoFiles.length ? ''
            : pendingVideoFiles.length === 1 ? `Added ${pendingVideoFiles[0].name}` : `Added ${pendingVideoFiles.length} videos`;
    }
    if (videoInput) videoInput.addEventListener('change', e => setPendingVideos(Array.from(e.target.files || [])));
    if (modelInput) modelInput.addEventListener('change', updateDynLabel);

    // The demo's motion is a real captured swing (joint positions only), so the
    // 3-D replay has something true to play. Without it the demo still renders
    // with the reference pose.
    document.getElementById('load-demo').addEventListener('click', async () => {
        hideViewSelector();
        if (!DEMO_DIAGNOSIS.skeleton_frames) {
            try {
                const [sk, bm] = await Promise.all([fetch('demo_skeleton.json'), fetch('bones/demo_motion.json')]);
                if (sk.ok) DEMO_DIAGNOSIS.skeleton_frames = await sk.json();
                if (bm.ok) DEMO_DIAGNOSIS.bones = { motion: await bm.json(), geometry_url: 'bones/geometry.json' };
            } catch (e) { /* reference pose instead */ }
        }
        reportMeta = { athlete: 'Sample hitter', date: null };
        currentVideo = null;
        renderDashboard(DEMO_DIAGNOSIS, 'demo_swing.mot');
    });
    // ?demo in the URL opens the demo report directly (handy for sharing a link).
    if (new URLSearchParams(window.location.search).has('demo')) {
        document.getElementById('load-demo').click();
    }

    // Dimension tooltips open above their tile, but an open phase's title is
    // pinned under the nav and drawn on top, so on a phase's first row the
    // tooltip ended up hidden behind it. Open below when there isn't room.
    document.addEventListener('mouseover', e => {
        const tile = e.target.closest?.('.dim-tile');
        const tip = tile && tile.querySelector('.dim-tooltip');
        if (!tip) return;
        const head = tile.closest('.disc')?.querySelector(':scope > .disc-head');
        const nav = document.querySelector('.globalnav');
        const ceiling = Math.max(head ? head.getBoundingClientRect().bottom : 0,
                                 nav ? nav.getBoundingClientRect().bottom : 0);
        const room = tile.getBoundingClientRect().top - ceiling;
        tile.classList.toggle('tip-below', room < tip.offsetHeight + 12);
    });

    // ── Landing page ─────────────────────────────────────────────────────
    // Every "sample report" button opens the same demo.
    document.querySelectorAll('.js-demo').forEach(b =>
        b.addEventListener('click', () => document.getElementById('load-demo').click()));

    // Sections rise in once as they scroll into view.
    (function landingReveals() {
        const calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        if (calm || !('IntersectionObserver' in window)) return;
        document.documentElement.classList.add('lp-ready');
        const io = new IntersectionObserver(es => es.forEach(e => {
            if (e.isIntersecting) { e.target.classList.add('is-in'); io.unobserve(e.target); }
        }), { threshold: 0.15, rootMargin: '0px 0px -8% 0px' });
        document.querySelectorAll('.lp-reveal').forEach(el => io.observe(el));
    })();

    // Hero backdrop: a faint dot texture, and a spray of blue dashes tracing a
    // bat path through the lower-right corner, drifting slowly along the arc.
    (function heroField() {
        const canvas = document.getElementById('hero-field');
        if (!canvas || !canvas.getContext) return;
        const ctx = canvas.getContext('2d');
        const calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        let W = 0, H = 0, specks = [], dashes = [], raf = 0, visible = true;
        const rand = (a, b) => a + Math.random() * (b - a);

        function build() {
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            W = canvas.clientWidth; H = canvas.clientHeight;
            canvas.width = W * dpr; canvas.height = H * dpr;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            specks = Array.from({ length: Math.round(W * H / 5200) }, () => ({ x: rand(0, W), y: rand(0, H), a: rand(0.05, 0.16) }));
            // Arc: part of an ellipse centred just off the bottom-right corner.
            const small = W < 700;
            const arc = small
                ? { cx: W * 1.1, cy: H * 1.02, rx: W * 0.55, ry: H * 0.24 }   // phones: keep it low, under the buttons
                : { cx: W * 1.03, cy: H * 1.04, rx: W * 0.24, ry: H * 0.6 };
            dashes = Array.from({ length: small ? 46 : 80 }, () => {
                const t = Math.random();                       // position along the arc, 0..1
                const spread = Math.pow(Math.random(), 1.6);   // most near the line, a few flung out
                return { t, off: (Math.random() < 0.5 ? -1 : 1) * spread * (small ? 22 : 60), len: rand(3, 9), speed: rand(0.012, 0.03), arc };
            });
        }
        function arcPoint(arc, t) {
            const ang = Math.PI * (1.02 + t * 0.5);            // sweep from the left side up toward the top
            const x = arc.cx + arc.rx * Math.cos(ang), y = arc.cy + arc.ry * Math.sin(ang);
            const tx = -arc.rx * Math.sin(ang), ty = arc.ry * Math.cos(ang);
            const n = Math.hypot(tx, ty) || 1;
            return { x, y, tx: tx / n, ty: ty / n };
        }
        function draw(dt) {
            ctx.clearRect(0, 0, W, H);
            ctx.fillStyle = '#1d1d1f';
            specks.forEach(p => { ctx.globalAlpha = p.a; ctx.fillRect(p.x, p.y, 1.1, 1.1); });
            ctx.lineCap = 'round'; ctx.lineWidth = 2.2; ctx.strokeStyle = '#0071e3';
            dashes.forEach(d => {
                d.t = (d.t + d.speed * dt) % 1;
                const p = arcPoint(d.arc, d.t);
                const x = p.x - p.ty * d.off, y = p.y + p.tx * d.off;   // offset along the normal
                const fade = Math.sin(Math.PI * d.t);                    // quiet at both ends of the arc
                ctx.globalAlpha = 0.25 + 0.65 * fade * (1 - Math.abs(d.off) / 80);
                ctx.beginPath();
                ctx.moveTo(x - p.tx * d.len / 2, y - p.ty * d.len / 2);
                ctx.lineTo(x + p.tx * d.len / 2, y + p.ty * d.len / 2);
                ctx.stroke();
            });
            ctx.globalAlpha = 1;
        }
        let last = 0;
        function loop(now) {
            const dt = last ? Math.min((now - last) / 1000, 0.05) : 0; last = now;
            draw(dt);
            raf = visible ? requestAnimationFrame(loop) : 0;
        }
        function start() { if (!raf && !calm) { last = 0; raf = requestAnimationFrame(loop); } }
        build(); draw(0); start();
        let rt = 0;
        window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => { build(); draw(0); }, 120); });
        // Only animate while the hero is on screen.
        if ('IntersectionObserver' in window) {
            new IntersectionObserver(es => {
                visible = es[0].isIntersecting;
                if (visible) { if (canvas.clientWidth !== W || canvas.clientHeight !== H) build(); start(); } else { cancelAnimationFrame(raf); raf = 0; }
            }).observe(canvas);
        }
    })();
    
    document.getElementById('btn-cancel-demo').addEventListener('click', hideDemoModal);
    document.getElementById('btn-run-physics').addEventListener('click', () => {
        hideDemoModal();
        if (!pendingUploadFiles || !pendingUploadFiles.length) return;
        if (pendingUploadFiles.length === 1 && !pendingFolder) handleUpload(pendingUploadFiles[0]);
        else handleBatchUpload(pendingUploadFiles);
    });

    document.getElementById('swing-view')?.addEventListener('change', (e) => {
        selectView(e.target.value);
    });

    btnBack.addEventListener('click', () => {
        resultsSection.classList.add('hidden');
        uploadSection.classList.remove('hidden');
        fileInput.value = '';
        trcInput.value = '';
        trcLabel.textContent = '';
        if (refInput) refInput.value = '';
        if (modelInput) modelInput.value = '';
        if (dynLabel) dynLabel.textContent = '';
        droppedTrcFiles = [];
        pendingFolder = null;
        if (folderLabel) folderLabel.textContent = '';
        if (videoInput) videoInput.value = '';
        setPendingVideos([]);
        hideViewSelector();
    });
    
    closeToast.addEventListener('click', hideError);

    // -----------------------------------------
    // Report disclosures: each section folds to one row with a short summary.
    // Open state is kept by key, so switching between swings in the Viewing
    // menu (which re-renders the phases) leaves the same sections open.
    // -----------------------------------------
    const openDiscs = new Set();
    function setDisc(disc, open) {
        const head = disc.querySelector(':scope > .disc-head');
        const body = disc.querySelector(':scope > .disc-body');
        if (!head || !body) return;
        disc.classList.toggle('is-open', open);
        disc.classList.remove('is-settled');
        head.setAttribute('aria-expanded', String(open));
        if (open) body.removeAttribute('inert'); else body.setAttribute('inert', '');
        if (disc.dataset.disc) open ? openDiscs.add(disc.dataset.disc) : openDiscs.delete(disc.dataset.disc);
        // Once fully open, let tooltips and hover lifts spill past the clip.
        const settle = () => { if (disc.classList.contains('is-open')) disc.classList.add('is-settled'); };
        const calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        if (open) { if (calm) settle(); else body.addEventListener('transitionend', function te(e) { if (e.target === body) { body.removeEventListener('transitionend', te); settle(); } }); }
        // The kinematic chart sizes itself to its box; redraw once it has one.
        if (open && disc.dataset.disc === 'kinematic' && lastKineSeq) requestAnimationFrame(() => drawKine(1));
        refreshGroupToggles();
    }
    function refreshGroupToggles() {
        document.querySelectorAll('.group-toggle').forEach(btn => {
            const discs = [...document.querySelectorAll(`#${btn.dataset.group} .disc`)].filter(d => d.offsetParent !== null);
            btn.hidden = discs.length < 2;
            btn.textContent = discs.length && discs.every(d => d.classList.contains('is-open')) ? 'Collapse all' : 'Expand all';
        });
    }
    resultsSection.addEventListener('click', (e) => {
        const head = e.target.closest('.disc-head');
        if (head && resultsSection.contains(head)) {
            const disc = head.parentElement;
            const closing = disc.classList.contains('is-open');
            // Closing from a stuck title: bring the row back into view first.
            const stuck = closing && disc.getBoundingClientRect().top < head.getBoundingClientRect().top - 1;
            if (stuck) disc.scrollIntoView({ block: 'start' });
            setDisc(disc, !closing);
            return;
        }
        const gt = e.target.closest('.group-toggle');
        if (gt) {
            const discs = [...document.querySelectorAll(`#${gt.dataset.group} .disc`)].filter(d => d.offsetParent !== null);
            const openAll = !discs.every(d => d.classList.contains('is-open'));
            discs.forEach(d => setDisc(d, openAll));
        }
    });

    // One-line summaries shown on each folded row.
    function setSummary(id, html) {
        const el = document.getElementById(id);
        if (el) el.innerHTML = html || '';
    }
    function updateSummaries(diagnosis) {
        const m = diagnosis.metrics || {};
        const ms = diagnosis.mechanics_score;
        setSummary('sum-mechanics', ms && ms.score != null
            ? `<span class="sum-num">${ms.score}</span><span class="sum-unit">/100</span>` : '<span class="sum-muted">Not scored</span>');

        const cap = document.querySelector('#kinematic-caption > span');
        const capTone = cap && (cap.classList.contains('val-good') ? 'good' : cap.classList.contains('val-warn') ? 'warn' : '');
        setSummary('sum-kinematic', cap
            ? `<span class="sum-pill ${capTone}">${cap.textContent.replace(/ measured reliably$/, ' unreliable')}</span>` : '');

        const omega = m.peak_pelvis_omega_3d_deg_s;
        setSummary('sum-pelvis', omega > 0
            ? `<span class="sum-num">${Math.round(omega)}</span><span class="sum-unit">°/s peak</span>` : '');

        const idHas = m.peak_hip_moment_id_l_Nm > 0 || m.peak_hip_moment_id_r_Nm > 0;
        const dynShown = document.getElementById('dyn-compare')?.style.display !== 'none';
        const joint = document.getElementById('joint-empty');
        const loadsHidden = (diagnosis.joint_loads_status || {}).code === 'not_validated';
        if (joint) joint.classList.toggle('hidden', idHas || dynShown || loadsHidden);
        setSummary('sum-joints', loadsHidden ? '<span class="sum-muted">Hidden for now</span>' : idHas
            ? `<span class="sum-muted">Lead hip</span> <span class="sum-num">${Math.round(m.peak_hip_moment_id_l_Nm)}</span><span class="sum-unit">N·m</span>`
            : dynShown ? '<span class="sum-muted">OpenSim comparison</span>' : '<span class="sum-muted">Needs a .trc file</span>');

        const nf = (diagnosis.findings || []).length, nr = (diagnosis.recommendations || []).length;
        setSummary('sum-notes', `<span class="sum-muted">${nf} finding${nf === 1 ? '' : 's'} · ${nr} prescription${nr === 1 ? '' : 's'}</span>`);
        const na = document.querySelectorAll('#advanced-panels .metric-item').length;
        setSummary('sum-advanced', `<span class="sum-muted">${na} metrics</span>`);
        updateHistorySummary();
        refreshGroupToggles();
    }
    function updateHistorySummary() {
        let n = 0;
        try { n = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]').length; } catch (e) { /* none */ }
        setSummary('sum-history', `<span class="sum-muted">${n} swing${n === 1 ? '' : 's'}</span>`);
    }

    // Export the current analysis as a clean, print-ready PDF report.
    document.getElementById('btn-report')?.addEventListener('click', exportReport);

    function exportReport() {
        if (!lastAnalysis) return;
        const { diagnosis, filename } = lastAnalysis;
        const rep = diagnosis.phase_report || {};
        const m = diagnosis.metrics || {};
        const skillLabels = { youth: 'Youth', high_school: 'High School', college: 'College', professional: 'Professional' };
        const skill = skillLabels[rep.skill_level || selectedSkillLevel] || (rep.skill_level || '—');
        const val = id => { const e = document.getElementById(id); return e ? e.value : ''; };
        const num = (x, d) => (x || x === 0) ? Number(x).toFixed(d) : '—';
        const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
        const stars = n => '★'.repeat(n) + '☆'.repeat(Math.max(0, 5 - n)); // taste-skill-ignore: printed report rating
        const badgeColor = b => b === 'excellent' ? '#0a7d4d' : (b === 'off-target' || b === 'off_target') ? '#c02626' : '#b6791b';
        const date = new Date().toLocaleDateString(undefined, { year: 'numeric', month: 'long', day: 'numeric' });
        const section = (title, body, note) => body ? `<section class="pr-section"><h3 class="pr-h3">${title}</h3>${note ? `<p class="pr-note">${note}</p>` : ''}${body}</section>` : '';

        // ── Header and score summary (mirrors the hero) ──────────────────
        const detail = rep.swing_score_detail || null;
        const score = (diagnosis.swing_score != null) ? Math.round(diagnosis.swing_score) : '—';
        const scoreNote = diagnosis.swing_score == null
            ? esc(rep.score_note || (detail && detail.note) || 'Not enough reliable measurements to score this swing.')
            : (detail ? `Scored on ${detail.parts_scored} of ${detail.parts_total} research-backed parts (${Math.round((detail.coverage || 0) * 100)}% of the weight)` : '');
        const measuredHand = m.max_hand_speed_mph > 0;
        const hand = num(measuredHand ? m.max_hand_speed_mph : m.estimated_hand_speed_mph, 1);
        const mech = diagnosis.mechanics_score || null;
        const mechScore = (mech && mech.score != null) ? mech.score : '—';
        const pelvis = m.peak_pelvis_omega_3d_deg_s ? Math.round(m.peak_pelvis_omega_3d_deg_s) : '—';
        const pct = (typeof rep.overall_percentile === 'number') ? rep.overall_percentile + 'th' : '—';
        const pctBasis = rep.percentile_basis === 'blended' ? 'Overall percentile (library + research)' : 'Overall percentile (vs research)';
        const handed = val('athlete-handedness');
        const avgLine = rep.is_average
            ? `<p class="pr-note">Averaged across <b>${esc(rep.n_swings)} swings</b>${rep.swing_score_range ? ` (scores ${esc(rep.swing_score_range[0])}–${esc(rep.swing_score_range[1])})` : ''}${rep.variation ? ` · ${esc(variationText(rep.variation))}` : ''}; outlier trials excluded.</p>`
            : '';

        // ── Swing Score breakdown ──────────────────────────────────────────
        const fmtVal = (v, u) => (v == null || v === '') ? '—' : `${typeof v === 'number' ? Math.round(v * 100) / 100 : esc(v)}${u ? ' ' + esc(u) : ''}`;
        const scoreRows = detail && detail.components ? detail.components.map(c => {
            const scored = c.status === 'scored';
            return `<tr class="${scored ? '' : 'pr-skip'}"><td>${esc(c.label)}</td><td class="r">${Math.round(c.weight * 1000) / 10}%</td>`
                + `<td class="r">${fmtVal(c.value, c.unit)}</td>`
                + `<td class="r">${scored ? Math.round(c.score) : 'Skipped'}</td>`
                + `<td class="pr-why">${scored ? '' : esc(c.reason)}</td></tr>`;
        }).join('') : '';
        const scoreTable = scoreRows ? `<table class="pr-table pr-fixed"><colgroup><col style="width:24%"><col style="width:9%"><col style="width:16%"><col style="width:9%"><col></colgroup><thead><tr><th>Part</th><th class="r">Weight</th><th class="r">This swing</th><th class="r">Score</th><th>Note</th></tr></thead><tbody>${scoreRows}</tbody></table>`
            + (detail.informational && detail.informational.length ? `<p class="pr-note">Shown in the report but not in the score (no published batting values): ${detail.informational.map(k => esc((k || '').replace(/_/g, ' '))).join(', ')}.</p>` : '') : '';

        // ── Mechanics score parts ─────────────────────────────────────────
        const mFmt = (v, unit) => v == null ? '—' : unit === 'm' ? `${(v * 100).toFixed(1)} cm` : unit === '× height' ? `${(+v).toFixed(2)} × height` : `${Math.round(v * 10) / 10}${unit === '°' ? '°' : ' ' + (unit || '')}`;
        const mechRows = mech && mech.components ? mech.components.map(c => {
            const scored = c.status === 'scored';
            return `<tr class="${scored ? '' : 'pr-skip'}"><td>${esc(c.label)}</td><td class="r">${Math.round(c.weight * 100)}%</td>`
                + `<td class="r">${scored ? Math.round(c.score) : 'Skipped'}</td>`
                + `<td class="pr-why">${scored ? `This swing: <b>${esc(mFmt(c.value, c.unit))}</b>. Reference: ${esc(c.reference)}.` : esc(c.reason)}`
                + `${c.source ? `<br><span class="pr-src">${esc(c.source)} <span class="pr-tier">${esc(c.tier || '')}</span></span>` : ''}</td></tr>`;
        }).join('') : '';
        const mechNote = mech ? (mech.score == null ? esc(mech.note || 'Not enough reliable measurements to give a mechanics score.')
            : `Based on ${mech.parts_scored} of ${mech.parts_total} parts (${Math.round((mech.coverage || 0) * 100)}% of the weight). Ranges for ${esc(String(mech.skill_level || '').replace('_', ' '))}.`) : '';
        const mechTable = mechRows ? `<table class="pr-table pr-fixed"><colgroup><col style="width:22%"><col style="width:9%"><col style="width:9%"><col></colgroup><thead><tr><th>Part</th><th class="r">Weight</th><th class="r">Score</th><th>Detail</th></tr></thead><tbody>${mechRows}</tbody></table>` : '';

        // ── Coaching focus: body map + top priorities ─────────────────────
        const bodyMap = (document.getElementById('body-heatmap') || {}).innerHTML || '';
        const rx = (rep.prescriptions || []).slice(0, 4);
        const rxHtml = rx.length ? rx.map(p => `<li><div class="pr-rx-title"><span class="pr-rank">${esc(p.priority)}</span>${esc(p.label)}${typeof p.percentile === 'number' ? ` <span class="pr-pct">${esc(p.percentile)}th pct</span>` : ''}</div>`
            + `<div>${esc(p.cue)}</div><div><b>Drill:</b> ${esc(p.drill)}</div>${p.why ? `<div class="pr-why">${esc(p.why)}</div>` : ''}</li>`).join('')
            : '<li>No major weaknesses flagged: every scored dimension is on target.</li>';
        const focusHtml = `<div class="pr-focus">${bodyMap ? `<div class="pr-body">${bodyMap}</div>` : ''}<ol class="pr-rx">${rxHtml}</ol></div>`;

        // ── Phase report (every dimension, as the cards show them) ────────
        // Parts the Swing Score skipped as unreliable on this capture (not just unmeasured).
        const skippedBy = {};
        ((detail && detail.components) || []).forEach(c => { if (c.status === 'skipped' && c.reason && c.reason !== 'not measured') skippedBy[c.key] = c.reason; });
        let dimsHtml = '';
        ['balance_load', 'balance', 'stride', 'power_move', 'contact'].forEach(k => {
            const ph = rep.phases && rep.phases[k];
            if (!ph) return;
            const avg = ph.avg_stars == null ? 'needs the .trc file' : stars(Math.round(ph.avg_stars));
            dimsHtml += `<tr class="phase-row"><td colspan="4">${esc(ph.label)}</td><td class="pr-stars">${avg}</td></tr>`;
            (ph.dimensions || []).forEach(d => {
                const unscored = UNSCORED_DIMS.has(d.key) ? ' <span class="pr-tag">not in Swing Score</span>'
                    : skippedBy[d.key] ? ' <span class="pr-tag pr-tag-warn">unreliable here, not scored</span>' : '';
                if (d.available === false) {
                    dimsHtml += `<tr class="pr-skip"><td>${esc(d.label)}${unscored}</td><td class="r">—</td><td class="r">—</td><td colspan="2" class="pr-why">Not measured: ${esc(d.unavailable_reason || 'unavailable in this capture')}</td></tr>`;
                    return;
                }
                const pctTxt = (typeof d.percentile === 'number') ? d.percentile + 'th' : '—';
                dimsHtml += `<tr><td>${esc(d.label)}${unscored}</td>`
                    + `<td class="r nw">${esc(d.value)} ${esc(d.unit || '')}</td>`
                    + `<td class="r">${pctTxt}</td>`
                    + `<td class="pr-stars">${stars(d.stars || 0)}</td>`
                    + `<td style="color:${badgeColor(d.badge)};text-transform:capitalize;">${esc((d.badge || '').replace(/[-_]/g, ' '))}</td></tr>`;
            });
        });
        const phaseTable = dimsHtml ? `<table class="pr-table"><thead><tr><th>Dimension</th><th class="r">Value</th><th class="r">Pct</th><th>Rating</th><th>Status</th></tr></thead><tbody>${dimsHtml}</tbody></table>` : '';

        // ── Kinematic sequence (SVG redraw of the on-screen chart) ────────
        const seq = diagnosis.kinematic_sequence || lastKineSeq;
        const PR_KINE = { 'Pelvis': '#2456d6', 'Torso': '#d95926', 'Lead Arm': '#199e70', 'Hands/Bat': '#c98500' };
        let seqHtml = '';
        if (seq && seq.series && seq.time_ms && seq.time_ms.length) {
            const W = 640, H = 170, P = 30, tms = seq.time_ms;
            const present = KINE_ORDER.filter(k => Array.isArray(seq.series[k]));
            const ymax = Math.max(1, ...present.flatMap(k => seq.series[k].filter(v => v != null)));
            const x = i => P + (W - P - 8) * (tms[i] - tms[0]) / Math.max(1, tms[tms.length - 1] - tms[0]);
            const y = v => H - 18 - (H - 30) * v / ymax;
            const lines = present.map(k => `<polyline fill="none" stroke="${PR_KINE[k] || '#888'}" stroke-width="2" points="${seq.series[k].map((v, i) => v == null ? '' : `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ')}"/>`).join('');
            const contact = seq.contact_ms != null ? (() => { const cx = P + (W - P - 8) * (seq.contact_ms - tms[0]) / Math.max(1, tms[tms.length - 1] - tms[0]); return `<line x1="${cx}" x2="${cx}" y1="8" y2="${H - 18}" stroke="#8a887f" stroke-dasharray="3 3"/><text x="${cx + 3}" y="16" font-size="9" fill="#5f5d55">contact</text>`; })() : '';
            const axis = `<line x1="${P}" x2="${W - 8}" y1="${H - 18}" y2="${H - 18}" stroke="#c9c8c2"/><text x="${P}" y="${H - 4}" font-size="9" fill="#5f5d55">${Math.round(tms[0])} ms</text><text x="${W - 8}" y="${H - 4}" font-size="9" fill="#5f5d55" text-anchor="end">${Math.round(tms[tms.length - 1])} ms</text><text x="2" y="${y(ymax) + 3}" font-size="9" fill="#5f5d55">${Math.round(ymax)}°/s</text>`;
            const legend = present.map(k => { const pk = seq.peaks && seq.peaks[k]; return `<span class="pr-chip"><i style="background:${PR_KINE[k] || '#888'}"></i>${esc(k)}${pk ? ` · ${Math.round(pk.value)}°/s @ ${Math.round(pk.t_ms)} ms` : ''}</span>`; }).join('');
            const pk = seq.peaks || {};
            const lag = (pk['Pelvis'] && pk['Torso']) ? (pk['Torso'].t_ms - pk['Pelvis'].t_ms) : null;
            const verdict = seq.warning ? `<b>Sequence not measured reliably.</b> ${esc(seq.warning)}`
                : lag == null ? 'Sequence timing could not be resolved for this capture.'
                : seq.lead_ms != null ? videoLeadText(seq, 'b')
                : Math.abs(lag) < (seq.tie_ms || 0) ? `<b>Hips and torso together:</b> they peak within ${Math.round(seq.tie_ms)} ms, too close to say which leads. The goal is hips first.`
                : lag > 0 ? `<b>Proper sequence:</b> hips peak ${Math.round(lag)} ms before the torso.`
                : `<b>Sequence flag:</b> the torso peaks ${Math.abs(Math.round(lag))} ms before the hips.`;
            const armLink = armLinkHtml(m, rep);
            seqHtml = `<svg class="pr-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Kinematic sequence">${axis}${contact}${lines}</svg><div class="pr-legend">${legend}</div><p class="pr-note">${verdict} Arm and hand timing on the chart is indicative only.</p>${armLink ? `<p class="pr-note">${armLink}</p>` : ''}`;
        }

        // ── Pelvis & lower half (same tiles, same gating as the screen) ───
        const tiles = rows => rows.filter(Boolean).map(([l, v, u]) => `<div class="pr-adv-item"><span>${esc(l)}</span><b>${esc(v)}${u ? ' ' + esc(u) : ''}</b></div>`).join('');
        const plantMs = m.time_to_peak_pelvis_from_plant_ms;
        const pelvisTiles = tiles([
            m.peak_pelvis_omega_3d_deg_s > 0 && ['Peak Pelvis Speed', m.peak_pelvis_omega_3d_deg_s.toFixed(0), '°/s'],
            (plantMs !== undefined && plantMs !== 0) ? ['Pelvis Peak (from plant)', plantMs.toFixed(0), 'ms'] : (m.time_to_peak_pelvis_ms > 0 && ['Pelvis Peak (from start)', m.time_to_peak_pelvis_ms.toFixed(0), 'ms']),
            m.pelvis_rotation_at_contact_deg > 0 && ['Pelvis Open at Contact', m.pelvis_rotation_at_contact_deg.toFixed(0), '°'],
            m.pelvis_rotation_excursion_deg > 0 && ['Pelvis Rotation Swept', m.pelvis_rotation_excursion_deg.toFixed(0), '°'],
            m.x_factor_stretch_deg > 0 && ['X-Factor Stretch', m.x_factor_stretch_deg.toFixed(1), '°'],
            m.pelvis_decel_rate_deg_s2 > 0 && ['Pelvis Decel Rate', (m.pelvis_decel_rate_deg_s2 / 1000).toFixed(1), 'k°/s²'],
            m.peak_lead_hip_ir_torque_Nm > 0 && ['Lead Hip IR Torque', m.peak_lead_hip_ir_torque_Nm.toFixed(1), 'N·m'],
            m.peak_grf_vert_BW > 0 && ['Peak Vertical Force (est)', m.peak_grf_vert_BW.toFixed(2), '× body weight'],
            m.peak_contact_force_N > 0 && ['Contact Force (est)', m.peak_contact_force_N.toFixed(0), 'N'],
        ]);

        // ── Joint loads, OpenSim dynamics, leg muscle loads ───────────────
        const osRows = openSimMomentRows(diagnosis);
        const osTilesPdf = osRows ? `<div class="pr-adv">${tiles(osRows)}</div><p class="pr-note">From OpenSim inverse dynamics on the athlete's scaled model, with model-consistent ground forces.</p>` : '';
        const idTiles = (m.peak_hip_moment_id_l_Nm > 0 || m.peak_hip_moment_id_r_Nm > 0) ? tiles([
            ['Lead Hip Moment', num(m.peak_hip_moment_id_l_Nm, 0), 'N·m'], ['Trail Hip Moment', num(m.peak_hip_moment_id_r_Nm, 0), 'N·m'],
            ['Lead Knee Moment', num(m.peak_knee_moment_id_l_Nm, 0), 'N·m'], ['Trail Knee Moment', num(m.peak_knee_moment_id_r_Nm, 0), 'N·m'],
            ['Lead Ankle Moment', num(m.peak_ankle_moment_id_l_Nm, 0), 'N·m'], ['Trail Ankle Moment', num(m.peak_ankle_moment_id_r_Nm, 0), 'N·m'],
            ['Lead Hip Force', num(m.peak_hip_force_id_l_N, 0), 'N'], ['Lead Knee Force', num(m.peak_knee_force_id_l_N, 0), 'N'],
        ]) : '';
        const st = diagnosis.opensim_id_status;
        const osNote = st ? (st.ran ? (st.reliable === false ? `OpenSim inverse dynamics ran but its moments are withheld: ${esc(st.reason || '')}`
                                                            : `OpenSim inverse dynamics ran${st.grf_source === 'model_consistent' ? ' with model-consistent ground forces' : ''}.${st.reason ? ' ' + esc(st.reason) : ''}`)
                                   : `OpenSim inverse dynamics did not run: ${esc(st.reason || '')}`) : '';
        const cmp = diagnosis.dynamics_comparison;
        const cmpTable = (cmp && cmp.rows && cmp.rows.length) ? `<table class="pr-table"><thead><tr><th>Quantity</th>${cmp.sources.map(s => `<th class="r">${esc(s.label)}</th>`).join('')}<th class="r">Δ ours</th></tr></thead><tbody>`
            + cmp.rows.map(r => `<tr><td>${esc(r.quantity)} <span class="pr-src">${esc(r.unit)}</span></td>${cmp.sources.map(s => `<td class="r">${r.values[s.key] == null ? '—' : Math.round(r.values[s.key])}</td>`).join('')}<td class="r">${r.delta_pct == null ? '—' : (r.delta_pct > 0 ? '+' : '') + r.delta_pct.toFixed(0) + '%'}</td></tr>`).join('')
            + '</tbody></table>' : '';
        const ml = diagnosis.muscle_loads;
        let mlHtml = '';
        if (ml) {
            if (ml.status === 'ok' && ml.groups) {
                const rows = {};
                Object.entries(ml.groups).forEach(([name, g]) => { const side = name.split(' ')[0]; const grp = name.slice(side.length + 1); (rows[grp] = rows[grp] || {})[side] = g; });
                const sides = Object.keys(ml.groups).some(k => k.startsWith('Lead')) ? ['Lead', 'Trail'] : ['Left', 'Right'];
                const cell = g => g ? `${Math.round(g.peak_activation * 100)}% · ${Math.round(g.peak_force_N)} N` : '—';
                mlHtml = `<table class="pr-table"><thead><tr><th>Muscle group</th>${sides.map(s => `<th class="r">${s} leg</th>`).join('')}</tr></thead><tbody>`
                    + Object.keys(rows).sort().map(g => `<tr><td>${esc(g.charAt(0).toUpperCase() + g.slice(1))}</td>${sides.map(s => `<td class="r">${cell(rows[g][s])}</td>`).join('')}</tr>`).join('') + '</tbody></table>';
            } else {
                mlHtml = `<p class="pr-note">${esc(ml.status === 'failed' ? 'Muscle loads could not be computed for this capture (' + (ml.reason || 'unknown error') + ').' : (ml.reason || 'Muscle loads withheld for this capture.'))}</p>`;
            }
        }
        const jlNote = (diagnosis.joint_loads_status || {}).withheld ? `<p class="pr-note">${esc(diagnosis.joint_loads_status.reason || 'Joint loads withheld for this capture.')}</p>` : '';
        const jlReason = (diagnosis.joint_loads_status || {}).reason;
        const sameReason = jlReason && st && st.reason && jlReason === st.reason;
        const dynHtml = (idTiles ? `<div class="pr-adv">${idTiles}</div>` : '') + osTilesPdf + jlNote + (osNote && !sameReason ? `<p class="pr-note">${osNote}</p>` : '') + cmpTable;

        // ── Findings, recommendations, advanced physics ───────────────────
        const list = arr => (arr || []).map(x => `<li>${esc(x)}</li>`).join('') || '<li>—</li>';
        const grf = diagnosis.grf_estimation || {};
        const advHtml = tiles([
            ['Max Separation', num(m.max_separation_deg, 1), '°'],
            m.max_hand_speed_mph > 0 && ['Max Hand Speed', num(m.max_hand_speed_mph, 1), 'mph'],
            ['Sequence Timing', num(m.sequence_timing_ms, 0), 'ms'],
            ['Torso/Pelvis Ratio', num(m.torso_to_pelvis_rot_ratio, 2), ''],
            ['Energy Transfer (proxy)', num(m.energy_transfer_proxy_pct, 1), '%'],
            ['Stride Ratio', num(m.stride_ratio, 2), '× Ht'],
            ['Stride Efficiency', num(m.stride_efficiency_pct, 0), '%'],
            ['Proper Sequence', m.proper_sequence ? 'Yes' : 'No', ''],
            m.time_to_contact_s > 0 && ['Time to Contact', (m.time_to_contact_s * 1000).toFixed(0), 'ms'],
            ['Peak Hip Power (rough)', num(m.peak_hip_power_W, 0), 'W'],
            ['Total Chain KE (rough)', num(m.total_energy_transfer_J, 0), 'J'],
            grf.peak_grf_vert_BW && ['Peak Vertical Force (est)', grf.peak_grf_vert_BW.toFixed(2), '× body weight'],
        ]);

        const html = `
          <div class="pr-page">
            <div class="pr-head">
              <div>
                <div class="pr-brand">Biostrike</div>
                <div class="pr-sub">Baseball Swing Biomechanics Report</div>
              </div>
              <div class="pr-meta"><div>${date}</div><div>${esc(reportTitle())}</div></div>
            </div>
            <div class="pr-athlete">
              <span><b>Skill:</b> ${esc(skill)}</span>
              <span><b>Height:</b> ${esc(val('height-ft'))}'${esc(val('height-in'))}"</span>
              <span><b>Weight:</b> ${esc(val('weight-lbs'))} lb</span>
              <span><b>Age:</b> ${esc(val('athlete-age'))}</span>
              ${handed ? `<span><b>Bats:</b> ${esc(handed.charAt(0).toUpperCase() + handed.slice(1))}</span>` : ''}
              <span><b>Bat:</b> ${esc(val('bat-weight-oz'))} oz / ${esc(val('bat-length-in'))}"</span>
            </div>
            <div class="pr-scores">
              <div class="pr-score-main"><div class="pr-score-num">${score}</div><div class="pr-score-lbl">Swing Score / 100</div></div>
              <div class="pr-stat"><div>${hand}</div><span>${measuredHand ? 'Hand speed (mph)' : 'Est. hand speed (mph)'}</span></div>
              <div class="pr-stat"><div>${mechScore}</div><span>Mechanics score</span></div>
              <div class="pr-stat"><div>${pct}</div><span>${pctBasis}</span></div>
              <div class="pr-stat"><div>${pelvis}</div><span>Peak pelvis speed (°/s)</span></div>
            </div>
            ${scoreNote ? `<p class="pr-note">${scoreNote}</p>` : ''}${avgLine}
            ${section('Swing Score Breakdown', scoreTable)}
            ${section('Mechanics Score', mechTable, mechNote)}
            ${section('Coaching Focus', focusHtml)}
            ${section('Phase Report', phaseTable)}
            ${section('Kinematic Sequence', seqHtml)}
            ${section('Pelvis &amp; Lower Half', pelvisTiles ? `<div class="pr-adv">${pelvisTiles}</div>` : '')}
            ${section('Joint Loads &amp; Dynamics', dynHtml)}
            ${section('Leg Muscle Loads <span class="pr-tag">experimental</span>', mlHtml)}
            <section class="pr-section"><div class="pr-cols">
              <div><h3 class="pr-h3">Mechanical Findings</h3><ul>${list(diagnosis.findings)}</ul></div>
              <div><h3 class="pr-h3">Recommendations</h3><ul>${list(diagnosis.recommendations)}</ul></div>
            </div></section>
            ${section('Advanced Physics', advHtml ? `<div class="pr-adv">${advHtml}</div>` : '')}
            <p class="pr-note pr-legend-note"><b>Evidence tiers:</b> A research-backed · B published, weaker link · C coaching consensus. Measurements the capture cannot support are shown as "not measured" or "withheld" rather than scored.</p>
            <div class="pr-foot">Generated by Biostrike · For performance training use only, not a medical diagnosis.</div>
          </div>`;

        const host = document.getElementById('print-report');
        host.innerHTML = html;
        const prevTitle = document.title;
        document.title = 'Biostrike_' + reportTitle().replace(/[^A-Za-z0-9]+/g, '_');
        window.addEventListener('afterprint', () => { document.title = prevTitle; }, { once: true });
        window.print();
    }

    // -----------------------------------------
    // API Calls
    // -----------------------------------------
    // The server sleeps when idle and takes up to a minute to start. Report that
    // quietly in the top bar instead of interrupting with an error before the
    // visitor has done anything; upload errors still use the toast.
    async function checkBackendHealth(attempt = 0) {
        const status = document.getElementById('server-status');
        const set = (state, text) => { if (status) { status.dataset.state = state; status.textContent = text; } };
        try {
            const controller = new AbortController();
            const timeout = setTimeout(() => controller.abort(), 15000);
            const res = await fetch(`${API_BASE}/api/health`, { signal: controller.signal });
            clearTimeout(timeout);
            if (!res.ok) throw new Error('not ok');
            set('ready', 'Analysis server ready');
        } catch (err) {
            set('waking', 'Analysis server starting, up to a minute');
            if (attempt < 6) setTimeout(() => checkBackendHealth(attempt + 1), 10000);
            else set('waking', 'Analysis server not responding. The demo still works.');
        }
    }

    // Each view of a batch shows its own swing's video; the average view shows
    // the first swing, matching the skeleton it replays.
    function assignViewVideos(data, videoByName) {
        const firstName = data.swings?.[0]?.name;
        analysisViews.forEach(v => {
            const sw = v.id === 'average' ? firstName : data.swings?.find(x => `swing_${x.index}` === v.id)?.name;
            v.video = sw ? (videoByName(sw) || null) : null;
        });
    }
    // Saved reports keep their videos on this device, keyed by report (and
    // swing, for a batch), so History can replay them here.
    const videoKey = (rid, kind, name) => kind === 'batch'
        ? `${rid}:${window.BiostrikeVideo.stemOf(name)}` : String(rid);
    function keepVideos(rid, kind, items) {
        const BV = window.BiostrikeVideo;
        if (!BV) return;
        const withVideo = items.filter(it => it.video && it.video.blob);
        withVideo.forEach(it => {
            const key = videoKey(rid, kind, it.name);
            it.video.onOffset = off => BV.setOffset(key, off);
            BV.saveVideo(key, it.video.blob, it.video.offset);
        });
        if (withVideo.length) window.BiostrikeAccount?.markHasVideo(rid);
    }
    // Reopen a report saved to the account (called from account.js).
    async function openSaved(rec, athleteName) {
        const BV = window.BiostrikeVideo;
        const load = async name => {
            if (!BV || !rec.has_local_video) return null;
            const key = videoKey(rec.id, rec.kind, name);
            const r = await BV.loadVideo(key);
            return r ? { blob: r.blob, url: BV.urlFor(r.blob), offset: r.offset, onOffset: off => BV.setOffset(key, off) } : null;
        };
        reportMeta = { athlete: athleteName || null, date: rec.created_at };
        if (rec.kind === 'batch') {
            const data = rec.payload;
            const vids = new Map();
            for (const s of (data.swings || [])) vids.set(s.name, await load(s.name));
            analysisViews = buildViews(data);
            assignViewVideos(data, name => vids.get(name));
            showViewSelector(analysisViews);
            selectView('average');
        } else {
            hideViewSelector();
            currentVideo = await load(rec.label);
            renderDashboard(rec.payload, rec.label);
        }
    }

    function videoFor(motName, nSwings) {
        const BV = window.BiostrikeVideo;
        const blob = BV && BV.pickVideoFor(motName, pendingVideoFiles, nSwings);
        return blob ? { blob, url: BV.urlFor(blob), offset: 0, onOffset: null } : null;
    }

    async function handleUpload(file) {
        if (!file.name.endsWith('.mot')) {
            showError("Please upload a .mot file");
            return;
        }
        
        showLoading();
        
        const formData = new FormData();
        formData.append('file', file);

        const trcFile = trcInput.files[0];
        if (trcFile) formData.append('trc_file', trcFile);
        if (refInput && refInput.files[0]) formData.append('reference_file', refInput.files[0]);
        if (modelInput && modelInput.files[0]) formData.append('model_file', modelInput.files[0]);

        const demo = getDemographics();
        formData.append('height_m', demo.height_m);
        formData.append('weight_kg', demo.weight_kg);
        formData.append('skill_level', selectedSkillLevel);
        formData.append('bat_mass_kg', demo.bat_mass_kg);
        formData.append('bat_length_m', demo.bat_length_m);
        if (demo.handedness) formData.append('handedness', demo.handedness);
        const athleteId = window.BiostrikeAccount?.uploadAthleteId();
        if (athleteId) formData.append('athlete_id', athleteId);

        const doUpload = () => fetch(`${API_BASE}/api/analyze/upload`, { method: 'POST', body: formData, headers: uploadHeaders(), credentials: 'same-origin' });
        try {
            let response;
            try {
                response = await doUpload();
            } catch (_) {
                // Backend may have been sleeping — wait and retry once
                await new Promise(r => setTimeout(r, 5000));
                response = await doUpload();
            }
            let data;
            try { data = await response.json(); }
            catch (_) { throw new Error('bad response'); }

            if (data.success) {
                hideViewSelector();
                reportMeta = { athlete: window.BiostrikeAccount?.uploadAthleteName() || null, date: null };
                currentVideo = videoFor(file.name, 1);
                if (data.report_id) keepVideos(data.report_id, 'single', [{ name: file.name, video: currentVideo }]);
                renderDashboard(data.data, data.filename);
            } else {
                showError(data.error || UPLOAD_FAILED);
                hideLoading();
            }
        } catch (err) {
            showError("We couldn't reach the analysis server. It may be starting up. Please try again in a minute.");
            console.error(err);
            hideLoading();
        }
    }

    // -----------------------------------------
    // Conversational coach
    // -----------------------------------------
    // The coach only ever explains numbers the physics engine already computed —
    // the current view's report is sent along as grounding on every question.
    let coachEnabled = false;
    let coachReason = '';
    let coachHistory = [];
    let coachBusy = false;

    async function initCoach() {
        try {
            const s = await fetch(`${API_BASE}/api/coach/status`).then(r => r.json());
            coachEnabled = !!s.enabled;
            coachReason = s.reason || '';
        } catch (_) { coachEnabled = false; coachReason = ''; }
        const why = document.getElementById('coach-cta-reason');
        if (why) why.textContent = coachReason || COACH_OFFLINE;

        // Always show the entry points. Hiding them when no key is configured
        // made the feature look missing rather than unconfigured — people went
        // looking for it and found nothing. Show it, and say what it needs.
        document.getElementById('coach-dock')?.classList.remove('hidden');
        document.getElementById('coach-fab')?.classList.toggle('coach-fab-off', !coachEnabled);
        document.getElementById('coach-cta-disabled')?.classList.toggle('hidden', coachEnabled);
        document.getElementById('coach-cta-chips')?.classList.toggle('coach-chips-off', !coachEnabled);
    }

    function toggleCoach(open) {
        const panel = document.getElementById('coach-panel');
        const fab = document.getElementById('coach-fab');
        if (!panel || !fab) return;
        const show = open ?? panel.classList.contains('hidden');
        panel.classList.toggle('hidden', !show);
        fab.setAttribute('aria-expanded', String(show));
        if (show) {
            const ctx = document.getElementById('coach-context');
            if (ctx) ctx.textContent = currentViewFilename || reportTitle();
            document.getElementById('coach-question')?.focus();
        }
    }

    function coachAppend(role, text) {
        document.getElementById('coach-empty')?.classList.add('hidden');
        const log = document.getElementById('coach-log');
        const el = document.createElement('div');
        el.className = `coach-msg coach-${role}`;
        el.textContent = text;
        log.appendChild(el);
        log.scrollTop = log.scrollHeight;
        return el;
    }

    async function askCoach(question, dimKey) {
        if (coachBusy || !question.trim()) return;
        // Explain the gap rather than doing nothing when a click lands unconfigured.
        if (!coachEnabled) {
            toggleCoach(true);
            coachAppend('error', coachReason || COACH_OFFLINE);
            return;
        }
        if (!lastAnalysis) { coachAppend('error', 'Run an analysis first.'); return; }
        coachBusy = true;
        toggleCoach(true);
        coachAppend('user', question);

        const bubble = coachAppend('assistant', '');
        bubble.classList.add('coach-streaming');
        let answer = '';

        try {
            const res = await fetch(`${API_BASE}/api/coach`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    question,
                    dim_key: dimKey || null,
                    report: lastAnalysis.diagnosis?.phase_report || {},
                    metrics: lastAnalysis.diagnosis?.metrics || {},
                    capture_note: captureNote || null,
                    history: coachHistory.slice(-8),
                }),
            });
            if (!res.ok || !res.body) throw new Error('coach request failed');

            // Parse the SSE stream frame by frame.
            const reader = res.body.getReader();
            const decoder = new TextDecoder();
            let buf = '';
            for (;;) {
                const { value, done } = await reader.read();
                if (done) break;
                buf += decoder.decode(value, { stream: true });
                const frames = buf.split('\n\n');
                buf = frames.pop() || '';
                for (const frame of frames) {
                    const ev = /^event:\s*(.+)$/m.exec(frame)?.[1];
                    const raw = /^data:\s*(.+)$/m.exec(frame)?.[1];
                    if (!ev || !raw) continue;
                    let data; try { data = JSON.parse(raw); } catch (_) { continue; }
                    if (ev === 'delta') {
                        answer += data.text || '';
                        bubble.textContent = answer;
                        document.getElementById('coach-log').scrollTop = 1e9;
                    } else if (ev === 'error') {
                        bubble.classList.add('coach-error');
                        bubble.textContent = data.message || COACH_OFFLINE;
                    }
                }
            }
            if (answer) {
                coachHistory.push({ role: 'user', content: question });
                coachHistory.push({ role: 'assistant', content: answer });
            } else if (!bubble.textContent) {
                bubble.classList.add('coach-error');
                bubble.textContent = 'No response from the coach.';
            }
        } catch (err) {
            bubble.classList.add('coach-error');
            console.error(err);
            bubble.textContent = 'The coach couldn\u2019t answer just now. Try again in a moment.';
        } finally {
            bubble.classList.remove('coach-streaming');
            coachBusy = false;
        }
    }

    document.getElementById('coach-fab')?.addEventListener('click', () => toggleCoach());
    document.getElementById('coach-close')?.addEventListener('click', () => toggleCoach(false));
    document.getElementById('coach-form')?.addEventListener('submit', (e) => {
        e.preventDefault();
        const input = document.getElementById('coach-question');
        const q = input.value;
        input.value = '';
        askCoach(q);
    });
    // Suggestion chips work from both the in-panel empty state and the inline
    // "Ask the Coach" section in the report.
    document.addEventListener('click', (e) => {
        const chip = e.target.closest('.coach-chip');
        if (chip && chip.dataset.q) askCoach(chip.dataset.q);
    });
    // "Explain this" on a dimension tile asks about that metric specifically.
    document.addEventListener('click', (e) => {
        const btn = e.target.closest('.dim-explain');
        if (!btn) return;
        e.stopPropagation();
        askCoach(`Explain my ${btn.dataset.label} in plain language — what does this number mean for my swing, and what should I do about it?`, btn.dataset.key);
    });

    // -----------------------------------------
    // Multi-swing analysis
    // -----------------------------------------
    async function handleBatchUpload(files) {
        showLoading();

        const formData = new FormData();
        files.forEach(f => formData.append('files', f));
        const trcs = (trcInput.files && trcInput.files.length)
            ? Array.from(trcInput.files) : droppedTrcFiles;
        trcs.forEach(f => formData.append('trc_files', f));
        if (refInput && refInput.files) Array.from(refInput.files).forEach(f => formData.append('reference_files', f));
        if (modelInput && modelInput.files[0]) formData.append('model_file', modelInput.files[0]);

        const demo = getDemographics();
        formData.append('height_m', demo.height_m);
        formData.append('weight_kg', demo.weight_kg);
        formData.append('skill_level', selectedSkillLevel);
        formData.append('bat_mass_kg', demo.bat_mass_kg);
        formData.append('bat_length_m', demo.bat_length_m);
        if (demo.handedness) formData.append('handedness', demo.handedness);
        const athleteId = window.BiostrikeAccount?.uploadAthleteId();
        if (athleteId) formData.append('athlete_id', athleteId);
        if (pendingFolder) {
            if (pendingFolder.osim && !(modelInput && modelInput.files[0])) formData.append('model_file', pendingFolder.osim);
            if (window.BiostrikeHip.hasVideos(pendingFolder)) {
                const note = document.getElementById('loading-note'), usual = note.textContent;
                try {
                    const r = await window.BiostrikeHip.readHips(pendingFolder, demo.handedness || '', (n, of, first) => {
                        note.textContent = first ? 'Getting the video reader ready. The first time takes about a minute.'
                            : `Reading the hips from swing video ${n + 1} of ${of}, on this device.`;
                    });
                    if (r.total) formData.append('hip_video', JSON.stringify(r.hips));
                    if (Object.keys(r.skipped).length) console.info('[hip] skipped', r.skipped);
                } catch (e) { console.warn('[hip] not available, continuing without video', e); }
                note.textContent = usual;
            }
        }

        const doUpload = () => fetch(`${API_BASE}/api/analyze/batch`, { method: 'POST', body: formData, headers: uploadHeaders(), credentials: 'same-origin' });
        try {
            let response;
            try { response = await doUpload(); }
            catch (_) { await new Promise(r => setTimeout(r, 5000)); response = await doUpload(); }

            let data;
            try { data = await response.json(); }
            catch (_) { throw new Error('bad response'); }

            if (!data.success) {
                showError(data.error || UPLOAD_FAILED);
                hideLoading();
                return;
            }
            if (data.errors && data.errors.length) {
                console.warn('Some swings failed to analyze:', data.errors);
            }
            analysisViews = buildViews(data);
            reportMeta = { athlete: window.BiostrikeAccount?.uploadAthleteName() || null, date: null };
            const nSw = (data.swings || []).length;
            const vids = new Map((data.swings || []).map(x => [x.name, videoFor(x.name, nSw)]));
            assignViewVideos(data, name => vids.get(name));
            if (data.report_id) keepVideos(data.report_id, 'batch', [...vids].map(([name, video]) => ({ name, video })));
            showViewSelector(analysisViews);
            selectView('average');
        } catch (err) {
            showError("We couldn't reach the analysis server. It may be starting up. Please try again in a minute.");
            console.error(err);
            hideLoading();
        }
    }

    // Turn a batch response into selectable views: the average first, then each
    // individual swing. Each view carries a diagnosis shaped like a single-swing
    // response so the existing render path works unchanged.
    function buildViews(data) {
        const swings = data.swings || [];
        const first = swings[0] || {};
        const libDims = dims => Object.values(dims || {})
            .filter(d => typeof d.percentile_n === 'number').length;
        const mean = arr => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;

        const views = [];
        const avg = data.average;
        if (avg) {
            views.push({
                id: 'average',
                label: `Average — ${data.n_swings} swings`,
                hint: avg.variation ? variationText(avg.variation) : '',
                diagnosis: {
                    swing_score: avg.swing_score,
                    efficiency_score: Math.round(mean(swings.map(s => s.efficiency_score || 0))),
                    mechanics_score: (m => m && avg.score_note ? { ...m, score: null, note: avg.score_note } : m)(averageMechanics(swings.map(s => s.mechanics_score))),
                    metrics: data.average_metrics || {},
                    phase_report: { ...avg, percentile_library_dims: libDims(avg.dimensions) },
                    findings: [], recommendations: [],
                    skeleton_frames: first.skeleton_frames,
                    bones: first.bones,
                    // One real swing's curves. With video-read hips: a swing that has them,
                    // captioned with the player's average timing.
                    kinematic_sequence: (() => {
                        const v = swings.find(s => s.kinematic_sequence?.lead_ms != null);
                        const ms = avg.dimensions?.sequence_quality?.value;
                        return v && ms != null ? { ...v.kinematic_sequence, lead_ms: ms } : first.kinematic_sequence;
                    })(),
                    grf_estimation: {},
                    // Per-swing evidence blocks were assembled from server output but
                    // never made it into these wrappers, so tiles rendered without
                    // any badge on multi-swing uploads. The average uses the first
                    // swing's evidence, since evidence is per-metric not per-value.
                    metric_evidence: first.metric_evidence || {},
                },
            });
        }
        swings.forEach(s => {
            views.push({
                id: `swing_${s.index}`,
                label: `Swing ${s.index}`,
                hint: s.swing_score != null ? `Score ${Math.round(s.swing_score)}` : 'No score',
                diagnosis: {
                    swing_score: s.swing_score,
                    efficiency_score: s.efficiency_score,
                    mechanics_score: s.mechanics_score || null,
                    metrics: s.metrics || {},
                    phase_report: {
                        swing_score: s.swing_score,
                        swing_score_detail: s.swing_score_detail || null,
                        overall_percentile: s.overall_percentile,
                        percentile_basis: s.percentile_basis,
                        percentile_library_dims: libDims(s.dimensions),
                        skill_level: data.skill_level,
                        phases: s.phases,
                        dimensions: s.dimensions,
                        prescriptions: s.prescriptions,
                        lead_leg_block: s.lead_leg_block,
                    },
                    findings: s.findings || [], recommendations: s.recommendations || [],
                    skeleton_frames: s.skeleton_frames,
                    bones: s.bones,
                    kinematic_sequence: s.kinematic_sequence,
                    grf_estimation: s.grf_estimation || {},
                    metric_evidence: s.metric_evidence || {},
                    dynamics_comparison: s.dynamics_comparison || null,
                    dynamics_reference_error: s.dynamics_reference_error || null,
                    opensim_id_status: s.opensim_id_status || null,
                    joint_loads_status: s.joint_loads_status || null,
                    opensim_id_magnitudes: s.opensim_id_magnitudes || null,
                    muscle_loads: s.muscle_loads || null,
                },
            });
        });
        return views;
    }

    function showViewSelector(views) {
        const panel = document.getElementById('view-selector');
        const sel = document.getElementById('swing-view');
        if (!panel || !sel) return;
        sel.innerHTML = views.map(v =>
            `<option value="${v.id}">${v.label.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]))}</option>`
        ).join('');
        panel.classList.remove('hidden');
    }

    function hideViewSelector() {
        analysisViews = [];
        document.getElementById('view-selector')?.classList.add('hidden');
    }

    function selectView(id) {
        const v = analysisViews.find(x => x.id === id);
        if (!v) return;
        const sel = document.getElementById('swing-view');
        if (sel && sel.value !== id) sel.value = id;
        const hint = document.getElementById('view-hint');
        if (hint) hint.textContent = v.hint || '';
        currentViewFilename = v.label;
        currentVideo = v.video || null;
        renderDashboard(v.diagnosis, v.label);
    }


    // -----------------------------------------
    // Rendering
    // -----------------------------------------
    
    // Joint and muscle loads stay hidden until proven against force plates (see
    // SHOW_JOINT_LOADS in backend/main.py). Done here as well so reports saved
    // before that don't show them. Returns a copy; the saved report is untouched.
    const LOADS_HIDDEN = "Joint and muscle loads are hidden for now. In lab tests against force plates they read much too high, so we're fixing the method and checking it on more hitters first.";
    function hideLoads(d) {
        const metrics = { ...(d.metrics || {}) };
        Object.keys(metrics).forEach(k => {
            if (/^peak_(ankle|knee|hip)_(moment|force)_id_/.test(k) || k === 'peak_lead_hip_ir_torque_Nm') metrics[k] = 0;
        });
        return { ...d, metrics, joint_loads_status: { withheld: true, code: 'not_validated', reason: LOADS_HIDDEN },
                 opensim_id: null, opensim_id_status: null, opensim_id_magnitudes: null, muscle_loads: null, dynamics_comparison: null };
    }

    function renderDashboard(diagnosis, filename) {
        diagnosis = hideLoads(diagnosis);
        hideLoading();
        document.getElementById('account-section')?.classList.add('hidden');
        uploadSection.classList.add('hidden');
        resultsSection.classList.remove('hidden');
        window.scrollTo({ top: 0, behavior: 'instant' });

        // Remember the latest analysis so the report can be exported to PDF.
        lastAnalysis = { diagnosis, filename };

        // Re-trigger animations
        document.querySelectorAll('.anim-slide-up').forEach(el => {
            el.style.animation = 'none';
            el.offsetHeight;
            el.style.animation = null; 
        });
        
        // Smoothly count a number up to its target (respects reduced-motion).
        function animateCount(el, target, decimals) {
            if (!el) return;
            target = Number(target) || 0;
            decimals = decimals || 0;
            const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            if (reduce) { el.textContent = target.toFixed(decimals); return; }
            const duration = 900, start = performance.now();
            (function tick(now) {
                const t = Math.min((now - start) / duration, 1);
                const eased = 1 - Math.pow(1 - t, 3); // easeOutCubic
                el.textContent = (target * eased).toFixed(decimals);
                if (t < 1) requestAnimationFrame(tick);
                else el.textContent = target.toFixed(decimals);
            })(start);
        }

        // ---- SWING SCORE HERO ----
        document.getElementById('filename-display').textContent = reportTitle();
        const swingScore = diagnosis.swing_score || 0;
        const swingDetail = diagnosis.phase_report?.swing_score_detail || null;
        const effScore = diagnosis.efficiency_score || 0;
        const mech = diagnosis.mechanics_score || null;
        const handSpeed = diagnosis.metrics.estimated_hand_speed_mph || 0;

        // Score ring animation
        const ringFill = document.getElementById('ring-fill');
        const circumference = 2 * Math.PI * 52;
        const dashVal = (swingScore / 100) * circumference;
        ringFill.style.strokeDasharray = `${dashVal} ${circumference}`;
        ringFill.style.visibility = diagnosis.swing_score == null ? 'hidden' : '';
        ringFill.classList.remove('clr-green', 'clr-yellow', 'clr-red');
        if (swingScore >= 70) ringFill.classList.add('clr-green');
        else if (swingScore >= 45) ringFill.classList.add('clr-yellow');
        else ringFill.classList.add('clr-red');

        const swingEl = document.getElementById('swing-score-number');
        if (diagnosis.swing_score == null) {
            // Too little of this capture was reliable to score it honestly.
            swingEl.textContent = '—';
            swingEl.title = diagnosis.phase_report?.score_note || (swingDetail && swingDetail.note) || 'Not enough reliable measurements to score this swing.';
        } else {
            swingEl.title = swingDetail ? `Scored on ${swingDetail.parts_scored} of ${swingDetail.parts_total} research-backed parts` : '';
            animateCount(swingEl, swingScore, 0);
        }
        animateCount(document.getElementById('exit-velo-number'), handSpeed, 1);
        const mechEl = document.getElementById('efficiency-number');
        if (mech && mech.score != null) animateCount(mechEl, mech.score, 0); else mechEl.textContent = '—';
        renderMechanics(mech);

        // Overall cohort percentile + basis (your own library vs research benchmarks)
        const overallPct = diagnosis.phase_report?.overall_percentile;
        const opEl = document.getElementById('overall-pct-number');
        if (typeof overallPct === 'number') {
            animateCount(opEl, overallPct, 0);
            opEl.classList.remove('accent');
            opEl.classList.add(overallPct >= 65 ? 'val-good' : overallPct >= 40 ? 'val-warn' : 'val-bad');
        } else { opEl.textContent = '--'; }

        const basis = diagnosis.phase_report?.percentile_basis;
        const libDims = diagnosis.phase_report?.percentile_library_dims || 0;
        const opLabel = document.getElementById('overall-pct-label');
        const note = document.getElementById('pct-basis-note');

        // Averaged multi-swing view: say so explicitly, since these numbers mean
        // something different from a single trial.
        const rep = diagnosis.phase_report || {};
        const avgNote = document.getElementById('avg-basis-note');
        if (avgNote) {
            if (rep.is_average) {
                const rng = rep.swing_score_range;
                avgNote.innerHTML = (rep.score_note ? `<strong>${rep.score_note}</strong><br>` : '')
                    + `<span class="accent">◆</span> Averaged across <strong>${rep.n_swings} swings</strong>`
                    + (rng ? ` (scores ${rng[0]}–${rng[1]})` : '')
                    + (rep.variation ? ` · ${variationText(rep.variation)}` : '')
                    + ` — outlier trials excluded. Use the <em>Viewing</em> menu to inspect any single swing.`;
                avgNote.classList.remove('hidden');
            } else {
                avgNote.classList.add('hidden');
            }
        }
        if (basis === 'blended') {
            if (opLabel) opLabel.textContent = 'Overall Percentile (your swings + research)';
            if (note) note.innerHTML = `<span class="val-good">●</span> Blended ranking: <strong>your own library</strong> anchored by research benchmarks (${libDims} of 15 metrics use your own swings, and they count for more as you log more).`;
        } else {
            if (opLabel) opLabel.textContent = 'Overall Percentile (vs research)';
            if (note) note.innerHTML = `Percentiles compare you with <strong>published research benchmarks</strong> for hitters at your level.`;
        }

        // Skill badge
        const skillLabels = {
            youth: 'Youth', high_school: 'High School',
            college: 'College', professional: 'Professional'
        };
        const skillLevel = diagnosis.phase_report?.skill_level || selectedSkillLevel;
        document.getElementById('skill-badge-display').textContent = skillLabels[skillLevel] || skillLevel;

        // Hide data-warning (no longer needed without exit velo guess)
        document.getElementById('data-warning').classList.add('hidden');

        // ---- PELVIS ANGULAR VELOCITY ----
        const pelvisOmega = diagnosis.metrics?.peak_pelvis_omega_3d_deg_s || 0;
        const pelvisEl = document.getElementById('pelvis-omega-value');
        if (pelvisOmega > 0) animateCount(pelvisEl, pelvisOmega, 0); else pelvisEl.textContent = '—';

        // ---- KINEMATIC SEQUENCE ----
        // Prefer the backend's computed sequence; otherwise derive it client-side
        // from the per-frame skeleton joints already in the response.
        renderKinematicSequence(diagnosis.kinematic_sequence || computeSequenceFromSkeleton(diagnosis.skeleton_frames));
        const armLinkEl = document.getElementById('kinematic-arm');
        if (armLinkEl) armLinkEl.innerHTML = armLinkHtml(diagnosis.metrics, diagnosis.phase_report);

        // ---- 4-PHASE CARDS ----
        if (diagnosis.phase_report) {
            renderPhaseReport(diagnosis.phase_report);
            renderCoachingFocus(diagnosis.phase_report);
            const video = currentVideo;
            setTimeout(() => init3DSkeleton(diagnosis.skeleton_frames, diagnosis.bones, video), 100);
            attachSkeletonClickHandlers();
        }
        setTimeout(observeReveals, 60);

        // ---- FINDINGS & RECOMMENDATIONS ----
        setMetricEvidence(diagnosis.metric_evidence);
        const findingsList = document.getElementById('findings-list');
        const recList = document.getElementById('recommendation-list');
        
        findingsList.innerHTML = '';
        diagnosis.findings.forEach(f => {
            const li = document.createElement('li');
            li.textContent = f;
            findingsList.appendChild(li);
        });
        
        recList.innerHTML = '';
        diagnosis.recommendations.forEach(r => {
            const li = document.createElement('li');
            const chip = prescriptionChip(r, diagnosis.metrics);
            li.innerHTML = `<span class="rx-text"></span>${chip}`;
            li.querySelector('.rx-text').textContent = r;
            recList.appendChild(li);
        });

        // ---- ADVANCED PHYSICS ----
        setMetricEvidence(diagnosis.metric_evidence);
        const m = diagnosis.metrics;
        let handSpeedHtml = '';
        if (m.max_hand_speed_mph > 0) {
            handSpeedHtml = createMetric('Max Hand Speed', m.max_hand_speed_mph.toFixed(1), 'mph', false, 'max_hand_speed_mph');
        }
        
        document.getElementById('rotational-metrics').innerHTML = `
            ${createMetric('Max Separation', (m.max_separation_deg || 0).toFixed(1), '°', false, 'max_separation_deg')}
            ${handSpeedHtml}
            ${createMetric('Peak Hip Power', (m.peak_hip_power_W || 0).toFixed(0), 'W', false, 'peak_hip_power_W')}
            ${createMetric('Rel. Hip Power', (m.hip_power_per_kg || 0).toFixed(1), 'W/kg', false, 'hip_power_per_kg')}
            ${createMetric('Sequence Timing', (m.sequence_timing_ms || 0).toFixed(0), 'ms', false, 'sequence_timing_ms')}
            ${createMetric('Energy Transfer', (m.energy_transfer_proxy_pct || 0).toFixed(1), '%', false, 'energy_transfer_proxy_pct')}
            ${createMetric('Torso/Pelvis Ratio', (m.torso_to_pelvis_rot_ratio || 0).toFixed(2), '', false, 'torso_to_pelvis_rot_ratio')}
            ${createMetric('Total Chain KE', (m.total_energy_transfer_J || 0).toFixed(0), 'J', false, 'total_energy_transfer_J')}
            ${m.time_to_contact_s > 0 ? createMetric('Time to Contact', (m.time_to_contact_s * 1000).toFixed(0), 'ms', false, 'time_to_contact_s') : ''}
            ${m.rotational_acceleration_deg_s2 > 0 ? createMetric('Rotational Accel', (m.rotational_acceleration_deg_s2 / 1000).toFixed(1), 'k°/s²', false, 'rotational_acceleration_deg_s2') : ''}
            ${m.pelvis_torso_contribution_pct > 0 ? createMetric('Pelvis Rotation Share', (m.pelvis_torso_contribution_pct || 0).toFixed(1), '%', false, 'pelvis_torso_contribution_pct') : ''}
        `;

        const grf = diagnosis.grf_estimation || {};
        document.getElementById('stride-metrics').innerHTML = `
            ${createMetric('Stride Efficiency', (m.stride_efficiency_pct || 0).toFixed(0), '%', false, 'stride_efficiency_pct')}
            ${createMetric('Stride Ratio', (m.stride_ratio || 0).toFixed(2), 'x Ht', false, 'stride_ratio')}
            ${createMetric('Proper Sequence', m.proper_sequence ? 'Yes' : 'No', '', true, 'proper_sequence')}
            ${createMetric('Pelvis KE', (m.pelvis_ke_J || 0).toFixed(1), 'J', false, 'pelvis_ke_J')}
            ${createMetric('Torso KE', (m.torso_ke_J || 0).toFixed(1), 'J', false, 'torso_ke_J')}
            ${createMetric('Arm KE', (m.arm_ke_J || 0).toFixed(1), 'J', false, 'arm_ke_J')}
            ${createMetric('Bat KE', (m.bat_ke_J || 0).toFixed(1), 'J', false, 'bat_ke_J')}
            ${grf.peak_grf_vert_BW ? createMetric('Peak Vertical Force (est)', grf.peak_grf_vert_BW.toFixed(2), '× body weight', false, 'peak_grf_vert_BW') : ''}
        `;

        // ---- PELVIS & LOWER HALF ----
        // Each tile is gated on its own value rather than on the panel as a whole:
        // these come from different signals and fail independently. Lead-hip torque
        // in particular is 0 whenever handedness is unknown, and an empty tile is
        // more honest there than a zero that reads like a measurement.
        //
        // Timing is shown from foot plant when the plant frame was found, since that
        // is the anchor the literature uses; otherwise it falls back to swing start
        // and the label says so, so the two are never mistaken for each other.
        const plantMs = m.time_to_peak_pelvis_from_plant_ms;
        const pelvisTimingHtml = (plantMs !== undefined && plantMs !== 0)
            ? createMetric('Pelvis Peak (from plant)', plantMs.toFixed(0), 'ms')
            : (m.time_to_peak_pelvis_ms > 0
                ? createMetric('Pelvis Peak (from start)', m.time_to_peak_pelvis_ms.toFixed(0), 'ms', false, 'time_to_peak_pelvis_ms')
                : '');

        const pelvisPanelEl = document.getElementById('pelvis-metrics');
        if (pelvisPanelEl) {
            pelvisPanelEl.innerHTML = `
                ${m.peak_pelvis_omega_3d_deg_s > 0 ? createMetric('Peak Pelvis Speed', m.peak_pelvis_omega_3d_deg_s.toFixed(0), '°/s', false, 'peak_pelvis_omega_3d_deg_s') : ''}
                ${pelvisTimingHtml}
                ${m.pelvis_rotation_at_contact_deg > 0 ? createMetric('Pelvis Open at Contact', m.pelvis_rotation_at_contact_deg.toFixed(0), '°', false, 'pelvis_rotation_at_contact_deg') : ''}
                ${m.pelvis_rotation_excursion_deg > 0 ? createMetric('Pelvis Rotation Swept', m.pelvis_rotation_excursion_deg.toFixed(0), '°', false, 'pelvis_rotation_excursion_deg') : ''}
                ${m.x_factor_stretch_deg > 0 ? createMetric('X-Factor Stretch', m.x_factor_stretch_deg.toFixed(1), '°', false, 'x_factor_stretch_deg') : ''}
                ${m.pelvis_decel_rate_deg_s2 > 0 ? createMetric('Pelvis Decel Rate', (m.pelvis_decel_rate_deg_s2 / 1000).toFixed(1), 'k°/s²', false, 'pelvis_decel_rate_deg_s2') : ''}
                ${m.peak_lead_hip_ir_torque_Nm > 0 ? createMetric('Lead Hip IR Torque', m.peak_lead_hip_ir_torque_Nm.toFixed(1), 'N·m', false, 'peak_lead_hip_ir_torque_Nm') : ''}
                ${m.peak_grf_vert_BW > 0 ? createMetric('Peak Vertical Force (est)', m.peak_grf_vert_BW.toFixed(2), '× body weight', false, 'peak_grf_vert_BW') : ''}
                ${m.peak_contact_force_N > 0 ? createMetric('Contact Force (est)', m.peak_contact_force_N.toFixed(0), 'N', false, 'peak_contact_force_N') : ''}
            `;
        }

        // ── JOINT LOADS (bottom-up ID) ───────────────────────────────────
        // Rendered only when we actually computed it (needs a .trc). Hides the
        // whole heading + grid when absent so the panel doesn't show empty
        // tiles that read as data problems.
        const idEl = document.getElementById('id-metrics');
        const idHeader = document.getElementById('id-heading');
        const idHasData = m.peak_hip_moment_id_l_Nm > 0 || m.peak_hip_moment_id_r_Nm > 0;
        const jl = diagnosis.joint_loads_status || {};
        const osTiles = openSimMomentRows(diagnosis);
        if (idEl) {
            if (jl.withheld || (!idHasData && osTiles)) {
                // The simpler estimate is withheld (or absent). OpenSim's moments,
                // when they passed their own ground-force check, stand on their own;
                // otherwise say why there are no joint loads.
                if (idHeader) idHeader.style.display = jl.code === 'not_validated' ? 'none' : '';
                idEl.style.display = '';
                idEl.innerHTML = osTiles ? osTiles.map(([l, v, u]) => createMetric(l, v, u)).join('') : '';
                const p = document.createElement('p');
                p.className = 'small text-muted';
                p.style.gridColumn = '1 / -1';
                p.textContent = osTiles
                    ? 'From OpenSim inverse dynamics on the athlete\'s scaled model, with model-consistent ground forces.'
                      + (jl.withheld ? ' The simpler estimate is withheld: ' + (jl.reason || '') : '')
                    : (jl.reason || 'Joint loads withheld for this capture.');
                idEl.appendChild(p);
            } else if (idHasData) {
                if (idHeader) idHeader.style.display = '';
                idEl.style.display = '';
                idEl.innerHTML = `
                    ${createMetric('Lead Hip Moment',   m.peak_hip_moment_id_l_Nm.toFixed(0),   'N·m', false, 'peak_hip_moment_id_l_Nm')}
                    ${createMetric('Trail Hip Moment',  m.peak_hip_moment_id_r_Nm.toFixed(0),   'N·m', false, 'peak_hip_moment_id_r_Nm')}
                    ${createMetric('Lead Knee Moment',  m.peak_knee_moment_id_l_Nm.toFixed(0),  'N·m', false, 'peak_knee_moment_id_l_Nm')}
                    ${createMetric('Trail Knee Moment', m.peak_knee_moment_id_r_Nm.toFixed(0),  'N·m', false, 'peak_knee_moment_id_r_Nm')}
                    ${createMetric('Lead Ankle Moment', m.peak_ankle_moment_id_l_Nm.toFixed(0), 'N·m', false, 'peak_ankle_moment_id_l_Nm')}
                    ${createMetric('Trail Ankle Moment',m.peak_ankle_moment_id_r_Nm.toFixed(0), 'N·m', false, 'peak_ankle_moment_id_r_Nm')}
                    ${createMetric('Lead Hip Force',    m.peak_hip_force_id_l_N.toFixed(0),    'N',   false, 'peak_hip_force_id_l_N')}
                    ${createMetric('Lead Knee Force',   m.peak_knee_force_id_l_N.toFixed(0),   'N',   false, 'peak_knee_force_id_l_N')}
                `;
            } else {
                if (idHeader) idHeader.style.display = 'none';
                idEl.style.display = 'none';
                idEl.innerHTML = '';
            }
        }
        renderDynamicsComparison(diagnosis);
        renderMuscleLoads(diagnosis);

        saveToHistory({ filename, date: new Date().toLocaleDateString(), score: swingScore, efficiency: effScore, handSpeed: handSpeed.toFixed(1), skill: skillLabels[skillLevel] || skillLevel });
        renderHistory();
        updateSummaries(diagnosis);
    }

    // -----------------------------------------
    // Longitudinal History (localStorage)
    // -----------------------------------------
    const HISTORY_KEY = 'swingopt_history';

    function saveToHistory(entry) {
        const history = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
        history.push(entry);
        if (history.length > 50) history.shift(); // cap at 50 sessions
        localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
    }

    function renderHistory() {
        const history = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
        const panel = document.getElementById('history-panel');
        // Signed-in users have their saved History page instead.
        if (window.BiostrikeAccount?.user) { panel.style.display = 'none'; return; }
        if (history.length < 2) { panel.style.display = 'none'; return; }
        panel.style.display = '';

        // Sparkline
        const canvas = document.getElementById('history-chart');
        const ctx = canvas.getContext('2d');
        canvas.width = canvas.offsetWidth || 600;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        const scores = history.map(h => h.score);
        const minS = Math.min(...scores), maxS = Math.max(...scores);
        const range = maxS - minS || 1;
        const W = canvas.width, H = canvas.height, pad = 12;
        const accent = cssVar('--accent', '#2456d6');
        ctx.strokeStyle = accent;
        ctx.lineWidth = 2;
        ctx.beginPath();
        scores.forEach((s, i) => {
            const x = pad + (i / (scores.length - 1)) * (W - 2 * pad);
            const y = H - pad - ((s - minS) / range) * (H - 2 * pad);
            i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        });
        ctx.stroke();
        // Dots
        scores.forEach((s, i) => {
            const x = pad + (i / (scores.length - 1)) * (W - 2 * pad);
            const y = H - pad - ((s - minS) / range) * (H - 2 * pad);
            ctx.beginPath();
            ctx.arc(x, y, 3, 0, Math.PI * 2);
            ctx.fillStyle = accent;
            ctx.fill();
        });

        // Table (last 10)
        const recent = history.slice(-10).reverse();
        document.getElementById('history-table').innerHTML = `
            <table style="width:100%;border-collapse:collapse;">
                <thead><tr style="color:var(--text-muted,#888);text-align:left;">
                    <th style="padding:4px 8px;">Date</th>
                    <th style="padding:4px 8px;">Level</th>
                    <th style="padding:4px 8px;">Score</th>
                    <th style="padding:4px 8px;">Mechanics</th>
                    <th style="padding:4px 8px;">Hand Speed</th>
                </tr></thead>
                <tbody>${recent.map(h => `
                    <tr>
                        <td style="padding:4px 8px;">${h.date}</td>
                        <td style="padding:4px 8px;">${h.skill}</td>
                        <td style="padding:4px 8px;font-weight:600;">${h.score}</td>
                        <td style="padding:4px 8px;">${h.efficiency}</td>
                        <td style="padding:4px 8px;">${h.handSpeed} mph</td>
                    </tr>`).join('')}
                </tbody>
            </table>`;

        document.getElementById('clear-history').onclick = () => {
            localStorage.removeItem(HISTORY_KEY);
            panel.style.display = 'none';
        };
    }

    // -----------------------------------------
    // Drill / Cue Tags per dimension
    // -----------------------------------------
    const DIM_CUES = {
        'head_movement_load':               ['Stride-to-hold', 'Head over the back hip'],
        'head_movement_swing':              ['Quiet-head tee work', 'Turn under the head'],
        'com_balance':                      ['Stride to a balance hold', 'Swing from the hold'],
        'finish_balance':                   ['Finish-and-freeze swings', '2-second hold'],
        'negative_move':                    ['Hip hinge load drill', 'Toe tap rhythm'],
        'torso_coil_at_plant':              ['Shoulder coil drill', 'Show-the-number at plant'],
        'pelvis_speed':                     ['Rear-hip med-ball scoop toss', 'Step-behind rotational throw'],
        'torso_speed':                      ['Hip-hold med-ball throw', 'Overload/underload swings'],
        'stride_length':                    ['Stride length marker drill', 'Soft front foot landing'],
        'forward_move':                     ['Linear momentum drill', 'Step-and-hit tee work'],
        'max_hip_shoulder_separation':      ['X-Factor stretch drill', 'Hip-shoulder separation tee'],
        'pelvis_rotation_range':            ['Hip turn drill', 'Pivot & rotate med ball'],
        'upper_torso_rotation_range':       ['Shoulder turn drill', 'Rotational med ball throw'],
        'pelvis_direction_at_contact':      ['Hip clearing drill', 'Open hips at contact cue'],
        'upper_torso_direction_at_contact': ['Shoulder square drill', 'Contact point extension'],
        'kinetic_chain_efficiency':         ['Whip drill', 'Decelerate hips — fire torso'],
        'sequence_quality':                 ['Sequence timing drill', 'Pelvis-first cue'],
        'hand_speed':                       ['Bat speed overload/underload', 'Wrist snap drill'],
        'follow_through_quality':           ['Full finish drill', 'High hands follow-through'],
    };

    // -----------------------------------------
    // Kinematic Sequence Chart (Canvas 2D)
    // -----------------------------------------
    // Segment colours live in style.css (--seg-*), validated for colour-vision
    // deficiency on both light and dark panels. HTML marks use the variables so
    // they follow the theme; the canvas resolves them when it draws.
    const KINE_VARS = { 'Pelvis': '--seg-pelvis', 'Torso': '--seg-torso', 'Lead Arm': '--seg-arm', 'Hands/Bat': '--seg-hands' };
    const KINE_COLORS = new Proxy({}, { get: (_, k) => `var(${KINE_VARS[k] || '--muted'})` });
    const kineColor = k => cssVar(KINE_VARS[k] || '--muted', '#888');
    const KINE_ORDER = ['Pelvis', 'Torso', 'Lead Arm', 'Hands/Bat'];
    let lastKineSeq = null;

    // Fallback: derive a kinematic sequence from the 3D skeleton frames
    // (per-frame joint positions) when the backend didn't supply one. Each
    // segment's rotation about the vertical axis is differentiated into deg/s.
    function computeSequenceFromSkeleton(sk) {
        if (!sk || !Array.isArray(sk.frames) || sk.frames.length < 5) return null;
        const frames = sk.frames;
        const fps = (sk.fps && sk.fps > 0) ? sk.fps : 60;
        const dt = 1 / fps;
        const segs = {
            'Pelvis': ['LHip', 'RHip'],
            'Torso': ['LShoulder', 'RShoulder'],
            'Lead Arm': ['LShoulder', 'LElbow'],
            'Hands/Bat': ['LElbow', 'LWrist'],
        };
        const horizAngle = (f, a, b) => {
            const pa = f[a], pb = f[b];
            if (!pa || !pb) return null;
            return Math.atan2(pb[2] - pa[2], pb[0] - pa[0]); // rotation about vertical (Y up)
        };
        const series = {}, peaks = {}, present = [];
        for (const k in segs) {
            const [a, b] = segs[k];
            const ang = [];
            let ok = true;
            for (const f of frames) { const v = horizAngle(f, a, b); if (v === null) { ok = false; break; } ang.push(v); }
            if (!ok) continue;
            for (let i = 1; i < ang.length; i++) {
                while (ang[i] - ang[i - 1] > Math.PI) ang[i] -= 2 * Math.PI;
                while (ang[i] - ang[i - 1] < -Math.PI) ang[i] += 2 * Math.PI;
            }
            const w = ang.map((_, i) => {
                let d;
                if (i === 0) d = (ang[1] - ang[0]) / dt;
                else if (i === ang.length - 1) d = (ang[i] - ang[i - 1]) / dt;
                else d = (ang[i + 1] - ang[i - 1]) / (2 * dt);
                return Math.abs(d * 180 / Math.PI);
            });
            const sm = w.map((_, i) => (w[Math.max(0, i - 1)] + w[i] + w[Math.min(w.length - 1, i + 1)]) / 3);
            series[k] = sm.map(x => Math.round(x));
            present.push(k);
        }
        if (!present.length) return null;
        const time_ms = frames.map((_, i) => Math.round(i * dt * 1000));
        for (const k of present) {
            let pi = 0;
            for (let i = 1; i < series[k].length; i++) if (series[k][i] > series[k][pi]) pi = i;
            peaks[k] = { t_ms: time_ms[pi], value: series[k][pi] };
        }
        const cf = sk.contact_frame;
        const contact_ms = (cf != null && time_ms[cf] != null) ? time_ms[cf]
            : (peaks['Hands/Bat'] || peaks['Lead Arm'] || peaks['Pelvis']).t_ms;
        return { time_ms, series, peaks, contact_ms, units: 'deg/s' };
    }

    function renderKinematicSequence(seq) {
        const panel = document.getElementById('kinematic-panel');
        if (!seq || !seq.series || !seq.time_ms || !seq.time_ms.length) {
            lastKineSeq = null;
            panel.style.display = 'none';
            return;
        }
        panel.style.display = '';
        lastKineSeq = seq;

        // Legend
        const present = KINE_ORDER.filter(k => Array.isArray(seq.series[k]));
        document.getElementById('kinematic-legend').innerHTML = present.map(k => {
            const pk = seq.peaks && seq.peaks[k];
            const detail = pk ? ` <span class="kine-peak">${Math.round(pk.value)}°/s @ ${Math.round(pk.t_ms)}ms</span>` : '';
            return `<span class="kine-chip"><span class="kine-dot" style="background:${KINE_COLORS[k]}"></span>${k}${detail}</span>`;
        }).join('');

        // Caption: the verdict comes from the pelvis→torso lag only, because that is
        // the pair the Sequence Quality metric actually measures. Arm and hand peak
        // timing from 60Hz monocular joint angles is too noisy to judge on (observed
        // >300ms of scatter across one athlete's consecutive swings), so those curves
        // are shown for shape but must not decide a pass/fail the athlete reads.
        const pk = seq.peaks || {};
        const lag = (pk['Pelvis'] && pk['Torso']) ? (pk['Torso'].t_ms - pk['Pelvis'].t_ms) : null;
        const proper = lag != null && lag > 0;
        const together = lag != null && Math.abs(lag) < (seq.tie_ms || 0);
        const markerNote = seq.tie_ms === 15 ? ' Phone markers miss the start of the hip turn, so the hips can look later than they are.' : '';
        const cap = document.getElementById('kinematic-caption');
        cap.innerHTML = seq.warning
            ? `<span class="val-warn" style="font-weight:500;">Sequence not measured reliably</span> <span class="text-muted">— ${seq.warning}</span>`
            : seq.lead_ms != null
            ? videoLeadText(seq, 'span')
            : together
            ? `<span class="val-warn" style="font-weight:500;">Hips and torso together</span> <span class="text-muted">— they peak within ${Math.round(seq.tie_ms)}ms of each other, too close to say which leads. The goal is hips first.${markerNote} Arm and hand timing is indicative only at this capture rate.</span>`
            : proper
            ? `<span class="val-good" style="font-weight:600;">Proper sequence</span> <span class="text-muted">— hips peak ${Math.round(lag)}ms before the torso, building speed up the chain. Arm and hand timing is indicative only at this capture rate.</span>`
            : (lag == null
                ? '<span class="text-muted">Sequence timing could not be resolved for this capture.</span>'
                : `<span class="val-warn" style="font-weight:500;">Sequence flag</span> <span class="text-muted">— the torso peaks ${Math.abs(Math.round(lag))}ms <em>before</em> the hips rather than after, so the chain isn't building from the ground up.${markerNote} Arm and hand timing is indicative only at this capture rate.</span>`);

        renderSequenceTimeline(seq, present);

        const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        if (reduce) { drawKine(1); return; }
        // Draw the curves when the chart scrolls into view, not off screen.
        drawKine(0);
        const play = () => {
            const start = performance.now(), dur = 1400;
            (function step(now) {
                const p = Math.min((now - start) / dur, 1);
                drawKine(1 - Math.pow(1 - p, 3));
                if (p < 1 && lastKineSeq === seq) requestAnimationFrame(step);
            })(start);
        };
        const chart = document.getElementById('kinematic-chart');
        if (chart && 'IntersectionObserver' in window) {
            const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); play(); } }, { threshold: 0.35 });
            io.observe(chart);
        } else play();
    }

    // Panels rise in as they scroll into view, and percentile bars fill when
    // their card arrives. Content stays visible if script or the observer is
    // missing: the hidden start state only applies under html.reveal-ready.
    function observeReveals() {
        const calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        if (calm || !('IntersectionObserver' in window)) return;
        document.documentElement.classList.add('reveal-ready');
        const io = new IntersectionObserver(entries => entries.forEach(e => {
            if (e.isIntersecting) { e.target.classList.add('in-view'); io.unobserve(e.target); }
        }), { threshold: 0.12, rootMargin: '0px 0px -6% 0px' });
        // Only elements registered here start hidden (class "reveal"), so anything
        // rendered later, such as a re-drawn list, is never left invisible.
        document.querySelectorAll('.reading > *, .phase-card, .metric-item, .priority-item').forEach(el => {
            el.classList.remove('in-view'); el.classList.add('reveal'); io.observe(el);
        });
    }

    // Compact proximal-to-distal peak-order timeline: each segment's peak on a
    // shared time axis, with the timing gaps that make the "whip" legible.
    function renderSequenceTimeline(seq, present) {
        const host = document.getElementById('kine-timeline');
        if (!host) return;
        const pts = present
            .map(k => ({ k, t: seq.peaks && seq.peaks[k] ? seq.peaks[k].t_ms : null }))
            .filter(p => p.t != null);
        if (pts.length < 2) { host.innerHTML = ''; return; }

        const times = pts.map(p => p.t);
        const min = Math.min(...times), max = Math.max(...times);
        const span = Math.max(1, max - min);
        const pad = 6; // % padding each side
        const pos = t => pad + (1 - (2 * pad) / 100) * ((t - min) / span) * 100;

        const ordered = [...pts].sort((a, b) => a.t - b.t);
        const dots = pts.map(p => {
            const left = pos(p.t);
            return `<div class="kine-tl-dot" style="left:${left}%;">
                        <span class="kine-tl-mark" style="background:${KINE_COLORS[p.k]}"></span>
                        <span class="kine-tl-lbl">${p.k}</span>
                        <span class="kine-tl-t">${Math.round(p.t)}ms</span>
                    </div>`;
        }).join('');
        // Gap chips between consecutive peaks.
        let gaps = '';
        for (let i = 1; i < ordered.length; i++) {
            const mid = (pos(ordered[i - 1].t) + pos(ordered[i].t)) / 2;
            const gap = Math.round(ordered[i].t - ordered[i - 1].t);
            const bad = gap <= 0;
            gaps += `<span class="kine-tl-gap ${bad ? 'bad' : ''}" style="left:${mid}%;">${bad ? '↺' : '+' + gap + 'ms'}</span>`;
        }
        host.innerHTML = `<div class="kine-tl-track">${gaps}${dots}</div>`;
    }

    function drawKine(progress) {
        const seq = lastKineSeq;
        const canvas = document.getElementById('kinematic-chart');
        if (!seq || !canvas) return;
        const wrap = canvas.parentElement;
        const cssW = wrap.clientWidth || 600, cssH = 300;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = cssW * dpr; canvas.height = cssH * dpr;
        canvas.style.width = cssW + 'px'; canvas.style.height = cssH + 'px';
        const ctx = canvas.getContext('2d');
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, cssW, cssH);

        const padL = 46, padR = 14, padT = 14, padB = 32;
        const plotW = cssW - padL - padR, plotH = cssH - padT - padB;
        const present = KINE_ORDER.filter(k => Array.isArray(seq.series[k]));
        const tMax = seq.time_ms[seq.time_ms.length - 1] || 1;
        let vMax = 0;
        present.forEach(k => seq.series[k].forEach(v => { if (v > vMax) vMax = v; }));
        vMax = vMax * 1.08 || 1;
        const X = t => padL + (t / tMax) * plotW;
        const Y = v => padT + plotH - (v / vMax) * plotH;
        const css = getComputedStyle(document.documentElement);
        const muted = (css.getPropertyValue('--muted') || '#5f5d55').trim();
        const grid = (css.getPropertyValue('--chart-grid') || '#d4d3ce').trim();
        const panel = (css.getPropertyValue('--panel') || '#ebeae6').trim();
        const font = (css.getPropertyValue('--font') || 'sans-serif').trim();

        // Gridlines + Y labels (deg/s)
        ctx.font = `12px ${font}`; ctx.textBaseline = 'middle';
        const ySteps = 4;
        for (let i = 0; i <= ySteps; i++) {
            const v = (vMax / ySteps) * i, y = Y(v);
            ctx.strokeStyle = grid; ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(cssW - padR, y); ctx.stroke();
            ctx.fillStyle = muted; ctx.textAlign = 'right';
            ctx.fillText(Math.round(v), padL - 6, y);
        }
        // X labels (ms)
        ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        const xSteps = 5;
        for (let i = 0; i <= xSteps; i++) {
            const t = (tMax / xSteps) * i;
            ctx.fillStyle = muted; ctx.fillText(Math.round(t), X(t), cssH - padB + 8);
        }
        ctx.fillText('Time (ms)', padL + plotW / 2, cssH - 12);
        ctx.save(); ctx.translate(12, padT + plotH / 2); ctx.rotate(-Math.PI / 2);
        ctx.fillText('Angular velocity (°/s)', 0, 0); ctx.restore();

        // Contact line
        if (seq.contact_ms != null) {
            const cx = X(seq.contact_ms);
            ctx.strokeStyle = muted; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
            ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + plotH); ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = muted; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
            ctx.fillText('contact', cx, padT + 1);
        }

        const tReveal = tMax * progress;
        present.forEach(k => {
            const data = seq.series[k], times = seq.time_ms;
            ctx.strokeStyle = kineColor(k); ctx.lineWidth = 2;
            ctx.lineJoin = 'round'; ctx.beginPath();
            let started = false;
            for (let i = 0; i < times.length; i++) {
                if (times[i] > tReveal) break;
                const x = X(times[i]), y = Y(data[i]);
                if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
            }
            ctx.stroke();
            // Peak marker (once revealed)
            const pk = seq.peaks && seq.peaks[k];
            if (pk && pk.t_ms <= tReveal) {
                ctx.fillStyle = kineColor(k);
                ctx.beginPath(); ctx.arc(X(pk.t_ms), Y(pk.value), 4.5, 0, Math.PI * 2); ctx.fill();
                ctx.strokeStyle = panel; ctx.lineWidth = 2; ctx.stroke();
            }
        });
    }

    // Follow the system theme while the page is open.
    if (window.matchMedia) {
        window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
            if (lastKineSeq) drawKine(1);
            if (skeletonScene && skeletonScene.redraw) skeletonScene.redraw();
        });
    }

    // Redraw on resize (debounced) so the chart stays crisp & responsive.
    let kineResizeTimer = null;
    window.addEventListener('resize', () => {
        if (!lastKineSeq) return;
        clearTimeout(kineResizeTimer);
        kineResizeTimer = setTimeout(() => drawKine(1), 150);
    });

    // -----------------------------------------
    // 4-Phase Report Renderer
    // -----------------------------------------
    const PHASE_ORDER = ['balance_load', 'stride', 'power_move', 'contact'];

    function renderPhaseReport(report) {
        const grid = document.getElementById('phase-cards-grid');
        grid.innerHTML = '';

        PHASE_ORDER.forEach((phaseKey, i) => {
            const phase = report.phases[phaseKey];
            if (!phase) return;
            const card = buildPhaseCard(phase, i);
            grid.appendChild(card);
        });
    }

    // Map each body region (in body.svg) to the dimensions that load it.
    const REGION_DIMS = {
        'region-head':     ['head_movement_load', 'head_movement_swing'],
        'region-neck':     ['head_movement_load', 'head_movement_swing'],
        'region-pelvis':   ['pelvis_speed', 'pelvis_rotation_range', 'pelvis_direction_at_contact', 'negative_move', 'com_balance'],
        'region-torso':    ['torso_speed', 'torso_coil_at_plant', 'upper_torso_rotation_range', 'upper_torso_direction_at_contact', 'max_hip_shoulder_separation'],
        'region-shoulders':['max_hip_shoulder_separation', 'upper_torso_rotation_range', 'sequence_quality'],
        'region-arm-r':    ['kinetic_chain_efficiency', 'hand_speed'],
        'region-arm-l':    ['kinetic_chain_efficiency', 'hand_speed'],
        'region-forearm-r':['hand_speed', 'kinetic_chain_efficiency'],
        'region-forearm-l':['hand_speed', 'kinetic_chain_efficiency'],
        'region-hand-r':   ['hand_speed'],
        'region-hand-l':   ['hand_speed'],
        'region-thigh-r':  ['stride_length', 'forward_move'],
        'region-thigh-l':  ['stride_length', 'forward_move'],
        'region-shin-r':   ['forward_move', 'follow_through_quality'],
        'region-shin-l':   ['forward_move', 'follow_through_quality'],
        'region-foot-r':   ['stride_length', 'finish_balance', 'com_balance'],
        'region-foot-l':   ['stride_length', 'finish_balance', 'com_balance'],
    };

    let _bodySvgCache = null;

    async function renderCoachingFocus(report) {
        const panel = document.getElementById('focus-panel');
        if (!panel) return;
        const esc = s => String(s == null ? '' : s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

        // Flatten dimensions → percentile lookup.
        const pct = {};
        Object.values(report.phases || {}).forEach(ph =>
            (ph.dimensions || []).forEach(d => { if (typeof d.percentile === 'number') pct[d.key] = d.percentile; }));

        // Attribute the lead-leg block to the detected lead side's leg segments.
        const leadSide = (report.lead_leg_block && report.lead_leg_block.lead_side) || 'l';
        const regionDims = JSON.parse(JSON.stringify(REGION_DIMS));
        ['thigh', 'shin', 'foot'].forEach(seg => {
            const key = `region-${seg}-${leadSide}`;
            if (regionDims[key] && typeof pct['lead_leg_block'] === 'number') regionDims[key] = ['lead_leg_block', ...regionDims[key]];
        });

        // Inject the body SVG once, then colour regions by average percentile.
        const host = document.getElementById('body-heatmap');
        try {
            if (!_bodySvgCache) _bodySvgCache = await (await fetch('body.svg')).text();
            host.innerHTML = _bodySvgCache;
        } catch (e) { host.innerHTML = ''; }

        Object.entries(regionDims).forEach(([regionId, keys]) => {
            const el = host.querySelector('#' + regionId);
            if (!el) return;
            const vals = keys.map(k => pct[k]).filter(v => typeof v === 'number');
            if (!vals.length) return;
            const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
            const tone = avg < 40 ? '--bad' : avg < 65 ? '--warn' : '--good';
            el.style.fill = `color-mix(in srgb, var(${tone}) 42%, transparent)`;
            el.style.stroke = `var(${tone})`;
            el.dataset.pct = Math.round(avg);
            el.querySelector && (el.innerHTML += '');
            el.setAttribute('title', `${Math.round(avg)}th pct`);
        });

        // Top-priorities list from the prescription engine.
        const list = document.getElementById('priorities-list');
        list.innerHTML = '';
        const rx = (report.prescriptions || []).slice(0, 4);
        if (!rx.length) {
            list.innerHTML = '<li class="priority-empty">No major weaknesses flagged — every dimension is on target. Keep reinforcing your strengths.</li>';
        } else {
            rx.forEach(p => {
                const li = document.createElement('li');
                li.className = 'priority-item';
                li.innerHTML = `
                    <div class="priority-rank">${p.priority}</div>
                    <div class="priority-body">
                        <div class="priority-title">${esc(p.label)} <span class="priority-pct">${p.percentile}<sup>th</sup> pct</span></div>
                        <div class="priority-cue">${esc(p.cue)}</div>
                        <button class="priority-toggle" type="button" aria-expanded="false">Drill &amp; why</button>
                        <div class="priority-more" inert>
                            <div class="priority-more-inner">
                                <div class="priority-drill"><strong>Drill:</strong> ${esc(p.drill)}</div>
                                <div class="priority-why">${esc(p.why)}</div>
                            </div>
                        </div>
                    </div>`;
                const tgl = li.querySelector('.priority-toggle');
                tgl.addEventListener('click', () => {
                    const open = !li.classList.contains('is-open');
                    li.classList.toggle('is-open', open);
                    tgl.setAttribute('aria-expanded', String(open));
                    li.querySelector('.priority-more').toggleAttribute('inert', !open);
                });
                list.appendChild(li);
            });
        }
        panel.classList.remove('hidden');
    }

    function buildPhaseCard(phase, index) {
        const card = document.createElement('div');
        card.className = 'phase-card';
        card.style.animationDelay = `${0.05 + index * 0.08}s`;

        // A phase with nothing measured (e.g. balance without the .trc) shows no stars.
        const phaseStars = phase.avg_stars == null
            ? '<span class="dim-unavailable-why">needs the .trc file</span>'
            : renderStars(Math.round(phase.avg_stars));
        const badgeClass = badgeCssClass(phase.badge);
        
        // Folded row: the phase name, then one dot per dimension and a count.
        const counts = { excellent: 0, satisfactory: 0, off_target: 0, na: 0 };
        const dots = phase.dimensions.map(d => {
            if (d.available === false) { counts.na++; return '<i class="sum-dot badge-unavailable"></i>'; }
            counts[d.badge in counts ? d.badge : 'satisfactory']++;
            return `<i class="sum-dot ${badgeCssClass(d.badge)}"></i>`;
        }).join('');
        const parts = [];
        if (counts.excellent) parts.push(`${counts.excellent} excellent`);
        if (counts.satisfactory) parts.push(`${counts.satisfactory} good`);
        if (counts.off_target) parts.push(`${counts.off_target} off target`);
        if (counts.na) parts.push(`${counts.na} not measured`);
        const key = `phase-${PHASE_ORDER[index] || index}`;
        card.classList.add('disc');
        card.dataset.disc = key;
        card.innerHTML = `
            <button class="disc-head" type="button" aria-expanded="false" aria-controls="disc-body-${key}">
                <span class="disc-title phase-label">${phase.label}</span>
                <span class="disc-summary"><span class="sum-dots" aria-hidden="true">${dots}</span><span class="sum-muted">${parts.join(' · ')}</span></span>
                <svg class="disc-chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
            </button>
            <div class="disc-body" id="disc-body-${key}" inert>
                <div class="disc-inner">
                    <div class="phase-avg-stars">${phaseStars}</div>
                    <div class="phase-dimensions" id="phase-dims-${index}"></div>
                </div>
            </div>
        `;

        const dimsContainer = card.querySelector(`#phase-dims-${index}`);
        phase.dimensions.forEach(dim => {
            dimsContainer.appendChild(buildDimTile(dim));
        });
        if (openDiscs.has(key)) setDisc(card, true);

        return card;
    }

    // Shown in the report but not in the Swing Score: no published batting values
    // to score them against (backend/swing_score.py INFORMATIONAL).
    const UNSCORED_DIMS = new Set(['negative_move', 'forward_move', 'kinetic_chain_efficiency', 'follow_through_quality',
                                   'head_movement_load', 'head_movement_swing', 'com_balance', 'finish_balance']);

    function buildDimTile(dim) {
        const tile = document.createElement('div');
        tile.className = 'dim-tile';
        if (dim.key) tile.dataset.dimKey = dim.key;

        // A dimension the capture couldn't measure: say so plainly rather than
        // showing a confident low rating for something that was never observed.
        if (dim.available === false) {
            tile.classList.add('dim-unavailable');
            tile.innerHTML = `
                <div class="dim-badge badge-unavailable"></div>
                <div class="dim-info">
                    <div class="dim-name">${dim.label}</div>
                    <div class="dim-value">Not measured</div>
                    <div class="dim-unavailable-why">${dim.unavailable_reason || 'unavailable in this capture'}</div>
                </div>
                <div class="dim-pill badge-unavailable">N/A</div>
                <div class="dim-tooltip">${dim.description || ''}</div>
            `;
            return tile;
        }

        const badgeClass = badgeCssClass(dim.badge);
        const pillLabel = pillText(dim.badge);
        const stars = renderStars(dim.stars);

        const cues = (dim.badge !== 'excellent' && DIM_CUES[dim.key])
            ? `<div class="dim-cues">${DIM_CUES[dim.key].map(c => `<span class="dim-cue-tag">${c}</span>`).join('')}</div>`
            : '';

        const blended = (typeof dim.percentile_weight === 'number');
        const pctTitle = blended
            ? `${dim.percentile}th percentile. Your past swings: ${dim.percentile_library}th (${dim.percentile_n} swings). Research: ${dim.percentile_benchmark}th.`
            : `${dim.percentile}th percentile — research benchmark estimate`;
        const pctBar = (typeof dim.percentile === 'number')
            ? `<div class="dim-pct" title="${pctTitle}">
                   <div class="dim-pct-track">
                       <span class="dim-pct-median"></span>
                       <span class="dim-pct-fill ${badgeClass}" style="width:${Math.max(2, Math.min(100, dim.percentile))}%"></span>
                   </div>
                   <span class="dim-pct-label">${dim.percentile}<sup>th</sup> pct${blended ? ' <span class="dim-pct-lib">·blend</span>' : ''}</span>
               </div>`
            : '';

        // Averaged view only: how repeatable this metric was across the swings.
        // A wide range with a good average is a consistency problem, not a range one.
        let spread = '';
        if (dim.variation && Array.isArray(dim.range)) {
            const v = dim.variation;
            const cls = ['spread-good', 'spread-ok', 'spread-poor'][v.level] || 'spread-ok';
            const unit = dim.unit ? ' ' + dim.unit : '';
            spread = `<div class="dim-spread" title="Typical swing-to-swing spread over ${dim.n_swings || '—'} swings. ${v.cv_pct != null ? 'Steady is under 10%; a lot is 20% or more.' : 'Steady is under half a star on this part; a lot is a full star or more.'} Range ${dim.range[0]}–${dim.range[1]}${unit}.">
                          <span class="${cls}">${v.label}</span>
                          <span class="dim-range">±${v.sd}${unit}${v.cv_pct != null ? ` (${Math.round(v.cv_pct)}%)` : ''}</span>
                      </div>`;
        }

        tile.innerHTML = `
            <div class="dim-badge ${badgeClass}"></div>
            <div class="dim-info">
                <div class="dim-name">${dim.label}</div>
                <div class="dim-value">${dim.value}${dim.unit ? ' ' + dim.unit : ''}</div>
                ${UNSCORED_DIMS.has(dim.key) ? '<div class="dim-unavailable-why">Not in the Swing Score: no published batting values</div>' : ''}
                ${pctBar}
                ${spread}
                ${cues}
            </div>
            <div class="dim-stars">${stars}</div>
            <div class="dim-pill ${badgeClass}">${pillLabel}</div>
            <button class="dim-explain" data-key="${dim.key || ''}" data-label="${dim.label}"
                    title="Ask the coach about this">Explain</button>
            <div class="dim-tooltip">${dim.description}</div>
        `;

        return tile;
    }

    function renderStars(filled) {
        filled = Math.max(1, Math.min(5, filled));
        let html = '';
        for (let i = 1; i <= 5; i++) {
            html += i <= filled
                ? '<span class="star-filled">★</span>' // taste-skill-ignore: hidden on screen, kept for the print view
                : '<span class="star-empty">★</span>'; // taste-skill-ignore
        }
        return html;
    }

    function badgeCssClass(badge) {
        const map = {
            'excellent': 'badge-excellent',
            'satisfactory': 'badge-satisfactory',
            'off_target': 'badge-off-target',
        };
        return map[badge] || 'badge-satisfactory';
    }

    function pillText(badge) {
        const map = {
            'excellent': 'Excellent',
            'satisfactory': 'Good',
            'off_target': 'Off Target',
        };
        return map[badge] || humanize(badge);
    }

    // -----------------------------------------
    // Advanced Metric Tile
    // -----------------------------------------
    // Evidence badge: A research-backed, B literature-based/our definition,
    // C our own measure. A separate ! marks a metric this capture cannot support,
    // which is independent of the citation — see backend/metric_evidence.py.
    let __evidence = {};
    function setMetricEvidence(ev) { __evidence = ev || {}; }
    function evidenceBadge(key) {
        const e = __evidence[key];
        if (!e) return '';
        const warn = e.reliable ? '' :
            `<span class="ev-warn" title="${(e.caveat||'').replace(/"/g,'&quot;')}">!</span>`;
        const tip = `${e.tier === 'A' ? 'Research-backed' : e.tier === 'B' ? 'Literature-based, our definition' : 'Our own measure'} — ${(e.citation||'').replace(/"/g,'&quot;')}`;
        return `<span class="ev-badge ev-${e.tier}" title="${tip}">${e.tier}</span>${warn}`;
    }

    // ── Dynamics comparison table ─────────────────────────────────────────
    // Each column is an independent source (see backend/dynamics_compare.py).
    // Hidden entirely when fewer than two sources have data. A reference that
    // failed to parse, or an OpenSim run that could not happen, is explained in
    // the notes line rather than left as a silently missing column.
    // Leg muscle loads from static optimization. Withheld runs show only why:
    // muscle numbers built on an unbalanced ground force would look precise
    // and mean nothing.
    // OpenSim joint moments as [label, value, unit] rows, lead side first, or
    // null when OpenSim did not run or its moments were withheld.
    function openSimMomentRows(diagnosis) {
        const st = diagnosis.opensim_id_status || {};
        const mg = diagnosis.opensim_id_magnitudes;
        if (!st.ran || st.reliable === false || !mg || !(mg.hip_moment_l_Nm > 0 || mg.hip_moment_r_Nm > 0)) return null;
        const leadSide = (diagnosis.phase_report && diagnosis.phase_report.lead_leg_block && diagnosis.phase_report.lead_leg_block.lead_side)
            || ((document.getElementById('athlete-handedness') || {}).value === 'left' ? 'r' : 'l');
        const trail = leadSide === 'l' ? 'r' : 'l';
        const v = k => (mg[k] || mg[k] === 0) ? Math.round(mg[k]).toString() : '—';
        const rows = [];
        ['hip', 'knee', 'ankle'].forEach(j => {
            const J = j.charAt(0).toUpperCase() + j.slice(1);
            rows.push([`Lead ${J} Moment (OpenSim)`, v(`${j}_moment_${leadSide}_Nm`), 'N·m']);
            rows.push([`Trail ${J} Moment (OpenSim)`, v(`${j}_moment_${trail}_Nm`), 'N·m']);
        });
        if (mg.pelvis_residual_moment_Nm != null) rows.push(['Pelvis Residual Moment', v('pelvis_residual_moment_Nm'), 'N·m']);
        return rows;
    }

    function renderMuscleLoads(diagnosis) {
        const wrap = document.getElementById('muscle-loads');
        const table = document.getElementById('muscle-table');
        const notesEl = document.getElementById('muscle-notes');
        if (!wrap || !table) return;
        const ml = diagnosis.muscle_loads;
        if (!ml) { wrap.style.display = 'none'; return; }
        const esc = t => String(t).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
        wrap.style.display = '';
        if (ml.status !== 'ok' || !ml.groups) {
            table.innerHTML = '';
            notesEl.textContent = ml.reason || 'Muscle loads aren\u2019t available for this swing.';
            return;
        }
        // Rows by muscle group, lead and trail side by side.
        const rows = {};
        Object.entries(ml.groups).forEach(([name, g]) => {
            const side = name.split(' ')[0];
            const group = name.slice(side.length + 1);
            rows[group] = rows[group] || {};
            rows[group][side] = g;
        });
        const sides = Object.keys(ml.groups).some(k => k.startsWith('Lead')) ? ['Lead', 'Trail'] : ['Left', 'Right'];
        const cell = g => g ? `${Math.round(g.peak_activation * 100)}% <span class="dyn-unit">${Math.round(g.peak_force_N)} N</span>` : '<span class="dyn-na">—</span>';
        let html = '<thead><tr><th>Muscle group</th>' + sides.map(s => `<th>${s} leg</th>`).join('') + '</tr></thead><tbody>';
        Object.keys(rows).sort().forEach(group => {
            html += `<tr><td>${esc(group.charAt(0).toUpperCase() + group.slice(1))}</td>` + sides.map(s => `<td>${cell(rows[group][s])}</td>`).join('') + '</tr>';
        });
        table.innerHTML = html + '</tbody>';
        const rc = ml.residual_moment_check || {};
        notesEl.textContent = 'Peak activation of the group\'s most active muscle, and the group\'s peak combined force. '
            + 'These are experimental estimates.';
    }

    function renderDynamicsComparison(diagnosis) {
        const wrap = document.getElementById('dyn-compare');
        const table = document.getElementById('dyn-table');
        const notesEl = document.getElementById('dyn-notes');
        if (!wrap || !table) return;
        const cmp = diagnosis.dynamics_comparison;
        const notes = [];
        if (diagnosis.dynamics_reference_error) notes.push(diagnosis.dynamics_reference_error);
        const st = diagnosis.opensim_id_status;
        if (st && st.reason) notes.push(st.reason);
        if (!cmp || !cmp.rows || !cmp.rows.length) {
            // Still surface why nothing could be compared when the user asked for it.
            if (notes.length && (diagnosis.dynamics_reference_error || (st && st.reliable === false))) {
                wrap.style.display = '';
                table.innerHTML = '';
                notesEl.textContent = notes.join('  ');
            } else {
                wrap.style.display = 'none';
            }
            return;
        }
        (cmp.notes || []).forEach(n => notes.push(n));
        const res = cmp.residuals || {};
        if (res.pelvis_residual_force_N) {
            const bw = res.pelvis_residual_force_BW != null ? ` (${(res.pelvis_residual_force_BW * 100).toFixed(0)}% BW)` : '';
            notes.push(`OpenSim pelvis residual ${res.pelvis_residual_force_N.toFixed(0)} N${bw} — small means the applied ground force agrees with the motion.`);
        }
        const esc = t => String(t).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
        const baseLabel = (cmp.sources.find(x => x.key === cmp.baseline) || {}).label || cmp.baseline;
        let html = '<thead><tr><th>Quantity</th>';
        cmp.sources.forEach(src => { html += `<th>${esc(src.label)}</th>`; });
        html += `<th title="Ours relative to ${esc(baseLabel)}">Δ ours</th></tr></thead><tbody>`;
        cmp.rows.forEach(r => {
            html += `<tr><td>${esc(r.quantity)} <span class="dyn-unit">${esc(r.unit)}</span></td>`;
            cmp.sources.forEach(src => {
                const v = r.values[src.key];
                html += `<td>${v == null ? '<span class="dyn-na">—</span>' : Math.round(v)}</td>`;
            });
            const d = r.delta_pct;
            const cls = d == null ? '' : Math.abs(d) <= 15 ? 'dyn-good' : Math.abs(d) <= 30 ? 'dyn-warn' : 'dyn-bad';
            html += `<td class="${cls}">${d == null ? '<span class="dyn-na">—</span>' : (d > 0 ? '+' : '') + d.toFixed(0) + '%'}</td></tr>`;
        });
        table.innerHTML = html + '</tbody>';
        notesEl.textContent = notes.join('  ');
        wrap.style.display = '';
    }

    function createMetric(label, value, unit, isText = false, evKey = null) {
        let valClass = '';
        if (!isText) {
            const num = parseFloat(value);
            if (!isNaN(num)) {
                if (label.includes('Efficiency') && num < 70) valClass = 'val-bad';
                else if (label.includes('Timing') && num < 20) valClass = 'val-warn';
            }
        }
        if (value === 'NO') valClass = 'val-bad';
        if (value === 'YES') valClass = 'val-good';

        const ev = evKey ? __evidence[evKey] : null;
        // Description comes from the evidence registry rather than a second list,
        // so the explanation and the citation can never drift apart.
        const desc = ev && ev.note ? `<div class="metric-desc">${ev.note}</div>` : '';
        const warnLine = ev && !ev.reliable && ev.caveat
            ? `<div class="metric-caveat">${ev.caveat}</div>` : '';
        return `
        <div class="metric-item${ev && !ev.reliable ? ' metric-unreliable' : ''}">
            <div class="metric-label">${label}${evidenceBadge(evKey)}</div>
            <div class="metric-value ${valClass}">${value}<span style="font-size:0.6em; margin-left:2px">${unit}</span></div>
            ${desc}${warnLine}
        </div>
        `;
    }

    // Ties each prescription to the number that triggered it. The backend emits
    // findings and recommendations as prose; this matches a recommendation to the
    // metric it is about so the athlete sees their own value next to the advice
    // instead of generic guidance with no anchor.
    // Ordered most-specific first: recommendations often mention a general term
    // like "rotational power" while actually being about a specific joint, so a
    // loose pattern placed early mislabels them.
    const RX_METRIC_PATTERNS = [
        [/trail knee|front knee|lead knee|blocking|post up|knee/i, 'peak_knee_torque_l_Nm', 'Your lead knee torque'],
        [/lateral sway|rotational axis|near center|centered|lateral displacement/i, 'lateral_sway_range_m', 'Your lateral sway'],
        [/separation|x-?factor|obliques|coil/i,  'max_separation_deg',  'Your separation'],
        [/sequence|pelvis.?first|ground up|proximal/i, 'sequence_timing_ms', 'Your pelvis\u2192torso lag'],
        [/hand speed|bat speed|barrel/i,         'max_hand_speed_mph',  'Your hand speed'],
        [/stride/i,                              'stride_ratio',        'Your stride'],
        [/pelvis (speed|velocity|rotation)/i,    'peak_pelvis_omega_3d_deg_s', 'Your pelvis speed'],
        [/hip power|rotational power/i,          'hip_power_per_kg',    'Your hip power'],
    ];
    const RX_UNITS = {
        sequence_timing_ms: 'ms', max_separation_deg: '\u00b0', max_hand_speed_mph: 'mph',
        lateral_sway_range_m: 'm', stride_ratio: '\u00d7 Ht', hip_power_per_kg: 'W/kg',
        peak_knee_torque_l_Nm: 'N\u00b7m', peak_pelvis_omega_3d_deg_s: '\u00b0/s',
    };
    function prescriptionChip(text, metrics) {
        for (const [re, key, label] of RX_METRIC_PATTERNS) {
            if (!re.test(text)) continue;
            const v = metrics ? metrics[key] : undefined;
            if (v === undefined || v === null || v === 0) continue;
            const ev = __evidence[key];
            const dp = Math.abs(v) < 10 ? 2 : 0;
            const cls = ev && !ev.reliable ? 'rx-chip rx-chip-warn' : 'rx-chip';
            const warn = ev && !ev.reliable ? ' \u2014 not reliable on this capture' : '';
            return `<span class="${cls}">${label}: <strong>${Number(v).toFixed(dp)}${RX_UNITS[key] || ''}</strong>${warn}</span>`;
        }
        return '';
    }

    // -----------------------------------------
    // Utilities
    // -----------------------------------------
    function promptDemographicsForUpload(files) {
        pendingFolder = null;
        if (folderLabel) folderLabel.textContent = '';
        const list = Array.isArray(files) ? files : [files];
        const mots = list.filter(f => f.name.endsWith('.mot'));
        if (!mots.length) {
            showError("Please upload at least one .mot file");
            return;
        }
        // .trc files dropped alongside the .mot files are used as markers.
        const trcs = list.filter(f => f.name.endsWith('.trc'));
        if (trcs.length) {
            droppedTrcFiles = trcs;
            trcLabel.textContent = trcs.length === 1 ? `Added ${trcs[0].name}` : `Added ${trcs.length} marker files`;
        }
        // Videos dropped with the motion files are matched to swings by name.
        const vids = list.filter(f => window.BiostrikeVideo?.isVideo(f));
        if (vids.length) setPendingVideos(vids);
        pendingUploadFiles = mots;
        showDemoModal();
    }

    function showDemoModal() { document.getElementById('demo-modal').classList.remove('hidden'); }
    function hideDemoModal() { document.getElementById('demo-modal').classList.add('hidden'); }
    
    // -----------------------------------------
    // Body Skeleton Canvas (static marker positions, highlight on metric click)
    // -----------------------------------------

    // Hardcoded marker positions — mid-swing contact pose (right-handed batter, front view)
    // Pelvis open to pitcher, lead arm extended forward, back arm bent, slight squat
    // Bones to highlight per metric key
    const METRIC_HIGHLIGHTS = {
        'head_movement_load':               { bones: [['Neck','midHip'],['Neck','RShoulder'],['Neck','LShoulder']], seg: 'torso', desc: 'Head & upper trunk — how far the head travels during the load and stride.' },
        'head_movement_swing':              { bones: [['Neck','midHip'],['Neck','RShoulder'],['Neck','LShoulder']], seg: 'torso', desc: 'Head & upper trunk — how far the head travels from foot plant to contact.' },
        'com_balance':                      { bones: [['midHip','RHip'],['midHip','LHip'],['RHip','RKnee'],['RKnee','RAnkle'],['LHip','LKnee'],['LKnee','LAnkle']], seg: 'pelvis', desc: 'Whole body over the feet — where the centre of mass sits between them at contact.' },
        'finish_balance':                   { bones: [['LHip','LKnee'],['LKnee','LAnkle'],['RHip','RKnee'],['RKnee','RAnkle'],['Neck','midHip']], seg: 'pelvis', desc: 'Base and trunk — whether the body holds the finish or keeps moving.' },
        'pelvis_speed':                     { bones: [['midHip','RHip'],['midHip','LHip']], seg: 'pelvis', desc: 'Pelvis — fastest hip rotation in the swing.' },
        'negative_move':                    { bones: [['midHip','RHip'],['midHip','LHip'],['RHip','RKnee'],['LHip','LKnee']], seg: 'pelvis', desc: 'Pelvis & legs — backward weight shift before stride.' },
        'torso_coil_at_plant':              { bones: [['Neck','RShoulder'],['Neck','LShoulder'],['midHip','RHip'],['midHip','LHip']], seg: 'torso', desc: 'Shoulders vs hips — how closed the shoulders stay as the front foot lands.' },
        'torso_speed':                      { bones: [['Neck','RShoulder'],['Neck','LShoulder'],['Neck','midHip']], seg: 'torso', desc: 'Torso & shoulders — fastest chest rotation in the swing.' },
        'stride_length':                    { bones: [['LHip','LKnee'],['LKnee','LAnkle']], seg: 'pelvis', desc: 'Lead leg — stride length from load to foot plant.' },
        'forward_move':                     { bones: [['midHip','LHip'],['LHip','LKnee']], seg: 'pelvis', desc: 'Pelvis & lead leg — forward linear momentum into the ball.' },
        'max_hip_shoulder_separation':      { bones: [['midHip','RHip'],['midHip','LHip'],['Neck','RShoulder'],['Neck','LShoulder']], seg: 'torso', desc: 'Pelvis vs shoulders — X-Factor separation angle.' },
        'pelvis_rotation_range':            { bones: [['midHip','RHip'],['midHip','LHip']], seg: 'pelvis', desc: 'Pelvis — total axial rotation from load to contact.' },
        'upper_torso_rotation_range':       { bones: [['Neck','RShoulder'],['Neck','LShoulder'],['Neck','midHip']], seg: 'torso', desc: 'Torso & shoulders — total rotation from load to contact.' },
        'pelvis_direction_at_contact':      { bones: [['midHip','RHip'],['midHip','LHip']], seg: 'pelvis', desc: 'Pelvis — alignment at front foot plant. Should be square to pitcher.' },
        'upper_torso_direction_at_contact': { bones: [['Neck','RShoulder'],['Neck','LShoulder']], seg: 'torso', desc: 'Shoulders — alignment at contact.' },
        'kinetic_chain_efficiency':         { bones: [['midHip','RHip'],['midHip','LHip'],['Neck','midHip'],['RShoulder','RElbow'],['RElbow','RWrist']], seg: 'arm', desc: 'Full kinetic chain — energy flow from pelvis through torso to hands.' },
        'sequence_quality':                 { bones: [['midHip','RHip'],['midHip','LHip'],['Neck','midHip'],['RShoulder','RElbow']], seg: 'arm', desc: 'Proximal-to-distal sequence: pelvis → torso → arm.' },
        'hand_speed':                       { bones: [['RShoulder','RElbow'],['RElbow','RWrist'],['LShoulder','LElbow'],['LElbow','LWrist']], seg: 'hands', desc: 'Hands & forearms — peak bat/hand speed at contact.' },
        'follow_through_quality':           { bones: [['midHip','RHip'],['midHip','LHip'],['Neck','midHip']], seg: 'torso', desc: 'Pelvis & torso — deceleration arc after contact.' },
    };
    // A highlighted region takes its body segment's colour, the same one the
    // kinematic-sequence chart uses, so the 3-D view and the chart read alike.
    Object.values(METRIC_HIGHLIGHTS).forEach(h => Object.defineProperty(h, 'color', {
        get: () => cssVar(`--seg-${h.seg}`, '#888888'), enumerable: true,
    }));

    // ── 3D SKELETON ─────────────────────────────────────────────────────────
    let skeletonScene = null;
    // One render loop and one replay at a time: a new analysis replaces them.
    let skeletonRaf = 0;
    let stopReplay = () => {};

    const BONE_CONNECTIONS = [
        ['Neck','RShoulder'],['Neck','LShoulder'],
        ['RShoulder','RElbow'],['RElbow','RWrist'],
        ['LShoulder','LElbow'],['LElbow','LWrist'],
        ['Neck','midHip'],
        ['midHip','RHip'],['midHip','LHip'],
        ['RHip','RKnee'],['RKnee','RAnkle'],
        ['LHip','LKnee'],['LKnee','LAnkle'],
    ];

    // Visual palette for the skeleton (kept brighter than the panel bg for contrast)
    // Figure colours come from style.css (--skel-*), so the skeleton reads on the
    // stone field in light mode and on the dark field in dark mode.
    let SKEL_BONE = 0x8c8a80, SKEL_JOINT = 0xf4f3ef, SKEL_HEAD = 0x9c9a90;
    const SKEL_BAT = 0xb08850;      // wood bat
    function refreshSkeletonColors() {
        const hex = (name, fallback) => new THREE.Color(cssVar(name, fallback)).getHex();
        SKEL_BONE = hex('--skel-bone', '#8c8a80');
        SKEL_JOINT = hex('--skel-joint', '#f4f3ef');
        SKEL_HEAD = hex('--skel-head', '#9c9a90');
    }
    const JOINT_NAMES = ['Neck','RShoulder','LShoulder','RElbow','LElbow','RWrist','LWrist','midHip','RHip','LHip','RKnee','LKnee','RAnkle','LAnkle'];

    // Anatomically-tapered limb radii (metres) keyed by "proximal|distal".
    const BONE_RADII = {
        'Neck|midHip':[0.05,0.066],                                   // trunk
        'Neck|RShoulder':[0.03,0.028],'Neck|LShoulder':[0.03,0.028],  // clavicle
        'RShoulder|RElbow':[0.034,0.025],'LShoulder|LElbow':[0.034,0.025],
        'RElbow|RWrist':[0.025,0.018],'LElbow|LWrist':[0.025,0.018],
        'midHip|RHip':[0.055,0.045],'midHip|LHip':[0.055,0.045],
        'RHip|RKnee':[0.058,0.04],'LHip|LKnee':[0.058,0.04],          // thigh
        'RKnee|RAnkle':[0.04,0.026],'LKnee|LAnkle':[0.04,0.026],      // shank
        'RAnkle|RToe':[0.03,0.02],'LAnkle|LToe':[0.03,0.02],          // foot
    };
    const JOINT_RADII = {
        midHip:0.05, RShoulder:0.04, LShoulder:0.04, RHip:0.044, LHip:0.044,
        RKnee:0.04, LKnee:0.04, RElbow:0.034, LElbow:0.034,
        RWrist:0.032, LWrist:0.032, RAnkle:0.036, LAnkle:0.036, Neck:0.034,
    };

    // Default reference pose: a right-handed hitter at contact (hips fired open,
    // lead leg braced, hands extended out front, bat through the zone). Metres,
    // Y up, +Z toward the pitcher. Shown when no captured marker data is present.
    const RIGHTY_SWING_POSE = {
        midHip:[0,0.92,0], Neck:[-0.05,1.46,-0.02],
        RHip:[0.13,0.93,-0.05], LHip:[-0.13,0.91,0.05],
        RKnee:[0.16,0.48,-0.16], LKnee:[-0.16,0.50,0.10],
        RAnkle:[0.22,0.07,-0.30], LAnkle:[-0.18,0.05,0.16],
        RToe:[0.24,0.02,-0.16], LToe:[-0.18,0.03,0.30],
        RShoulder:[0.18,1.44,-0.10], LShoulder:[-0.20,1.42,0.06],
        RElbow:[0.20,1.18,-0.02], LElbow:[0.05,1.22,0.14],
        RWrist:[0.31,1.16,0.18], LWrist:[0.28,1.14,0.18],
    };
    const BAT_TIP = [0.64,1.42,0.30];

    function init3DSkeleton(skeletonFrames, bones, video) {
        const container = document.getElementById('skeleton-3d');
        if (!container) return;
        // A new report always opens on the 3-D view; video mode is chosen below.
        container.hidden = false;
        const videoEl = document.getElementById('swing-video');
        if (videoEl) { videoEl.pause(); videoEl.hidden = true; }
        const syncEl = document.getElementById('replay-sync');
        if (syncEl) syncEl.hidden = true;
        const hintEl = document.getElementById('viewport-hint');
        if (hintEl) hintEl.hidden = false;
        if (typeof THREE === 'undefined') {
            container.innerHTML = '<p class="small text-muted" style="padding:1rem;text-align:center;">3D viewer unavailable — could not load Three.js (check your connection, then reload).</p>';
            return;
        }
        container.innerHTML = '';

        const W = container.clientWidth || 260;
        const H = container.clientHeight || 460;

        let renderer;
        try {
            renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        } catch (err) {
            console.error('[skeleton] WebGL unavailable:', err);
            container.innerHTML = '<p class="small text-muted" style="padding:1rem;text-align:center;">3D viewer needs WebGL, which appears to be disabled or unsupported in this browser.</p>';
            return;
        }
        renderer.setSize(W, H);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        container.appendChild(renderer.domElement);

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(45, W / H, 0.001, 5000);
        camera.position.set(0, 0, 5);

        // pivot rotates on drag; figure holds the meshes and is recentered each build
        const pivot = new THREE.Group();
        const figure = new THREE.Group();
        pivot.add(figure);
        scene.add(pivot);

        let rotX = 0.1, rotY = 0.3;
        pivot.rotation.set(rotX, rotY, 0);

        function render() { renderer.render(scene, camera); }

        // Orbit controls via mouse / touch drag — re-render on move so it updates
        // even if the rAF loop is throttled (e.g. background tab).
        let isDragging = false, prevX = 0, prevY = 0;
        function startDrag(x, y) { isDragging = true; prevX = x; prevY = y; container.style.cursor = 'grabbing'; }
        function moveDrag(x, y) {
            if (!isDragging) return;
            rotY += (x - prevX) * 0.01;
            rotX = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, rotX + (y - prevY) * 0.01));
            prevX = x; prevY = y;
            pivot.rotation.y = rotY; pivot.rotation.x = rotX;
            render();
        }
        function endDrag() { isDragging = false; container.style.cursor = 'grab'; }
        renderer.domElement.addEventListener('mousedown', e => startDrag(e.clientX, e.clientY));
        renderer.domElement.addEventListener('touchstart', e => { startDrag(e.touches[0].clientX, e.touches[0].clientY); }, { passive: true });
        window.addEventListener('mouseup', endDrag);
        window.addEventListener('touchend', endDrag);
        window.addEventListener('mousemove', e => moveDrag(e.clientX, e.clientY));
        window.addEventListener('touchmove', e => { if (isDragging) { moveDrag(e.touches[0].clientX, e.touches[0].clientY); e.preventDefault(); } }, { passive: false });

        const contactFrame = skeletonFrames?.contact_frame || 0;
        const frames = skeletonFrames?.frames || null;

        function getPose(frameIdx) {
            if (!frames || !frames.length) return null;
            return frames[Math.min(frameIdx, frames.length - 1)];
        }

        // Detect coordinate scale once (TRC markers in mm ~hundreds/thousands → m).
        const sampleVals = frames && frames.length
            ? Object.values(frames[0]).filter(Array.isArray).flat().map(Math.abs) : [];
        const maxAbs = sampleVals.length ? Math.max(...sampleVals) : 0;
        const scale = maxAbs > 10 ? 0.001 : 1.0;

        function toV3(pose, name) {
            const p = pose && pose[name];
            return p ? new THREE.Vector3(p[0] * scale, p[1] * scale, p[2] * scale) : null;
        }

        const Y_AXIS = new THREE.Vector3(0, 1, 0);

        // A tapered, lit limb segment between two joints (rA = radius at va end).
        function addBone(va, vb, rA, rB, color, hl) {
            const dir = new THREE.Vector3().subVectors(vb, va);
            const len = dir.length();
            if (len < 1e-6) return;
            const k = hl ? 1.5 : 1;
            const geo = new THREE.CylinderGeometry(rB * k, rA * k, len, 14, 1);
            const mat = new THREE.MeshStandardMaterial({
                color, roughness: 0.55, metalness: 0.12,
                emissive: hl ? new THREE.Color(color) : 0x000000, emissiveIntensity: hl ? 0.45 : 0,
            });
            const mesh = new THREE.Mesh(geo, mat);
            mesh.position.copy(va).add(vb).multiplyScalar(0.5);
            mesh.quaternion.setFromUnitVectors(Y_AXIS, dir.normalize());
            figure.add(mesh);
        }

        // A spherical joint marker (mocap-style).
        function addJoint(v, r, color, hl) {
            const mat = new THREE.MeshStandardMaterial({
                color, roughness: 0.35, metalness: 0.2,
                emissive: hl ? new THREE.Color(color) : 0x000000, emissiveIntensity: hl ? 0.55 : 0,
            });
            const mesh = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 16), mat);
            mesh.position.copy(v);
            figure.add(mesh);
        }

        // Draw every segment of a pose-like map {jointName: Vector3}, with taper.
        function addBonesFor(getV, connections, hlBones, hlColor) {
            for (const [a, b] of connections) {
                const va = getV(a), vb = getV(b);
                if (!va || !vb) continue;
                const isHL = hlBones && (hlBones.has(`${a}|${b}`) || hlBones.has(`${b}|${a}`));
                const [rA, rB] = BONE_RADII[`${a}|${b}`] || [0.022, 0.018];
                addBone(va, vb, rA, rB, isHL ? new THREE.Color(hlColor) : SKEL_BONE, isHL);
            }
        }

        // Joint markers + a hand bulge at each wrist + an ellipsoid head along the spine.
        function addJointsAndExtras(getV, hlBones, hlColor) {
            for (const name of JOINT_NAMES) {
                const v = getV(name);
                if (!v) continue;
                const isHL = hlBones && [...(hlBones || [])].some(k => k.includes(name));
                addJoint(v, (JOINT_RADII[name] || 0.03) * (isHL ? 1.4 : 1), isHL ? new THREE.Color(hlColor) : SKEL_JOINT, isHL);
            }
            // Hands: a small fist just past each wrist along the forearm.
            for (const [w, e] of [['RWrist', 'RElbow'], ['LWrist', 'LElbow']]) {
                const vw = getV(w), ve = getV(e);
                if (!vw) continue;
                const reach = ve ? new THREE.Vector3().subVectors(vw, ve).normalize().multiplyScalar(0.05) : new THREE.Vector3();
                addJoint(new THREE.Vector3().addVectors(vw, reach), 0.042, SKEL_JOINT, false);
            }
            const neck = getV('Neck'), hip = getV('midHip');
            if (neck) {
                const up = hip ? new THREE.Vector3().subVectors(neck, hip).normalize() : Y_AXIS.clone();
                const head = new THREE.Mesh(new THREE.SphereGeometry(0.092, 22, 22),
                    new THREE.MeshStandardMaterial({ color: SKEL_HEAD, roughness: 0.5, metalness: 0.1 }));
                head.scale.set(0.84, 1.08, 0.84);
                head.quaternion.setFromUnitVectors(Y_AXIS, up);
                head.position.copy(neck).add(up.clone().multiplyScalar(0.14));
                figure.add(head);
            }
        }

        function buildSkeleton(pose, hlBones, hlColor) {
            refreshSkeletonColors();
            // Free the GPU buffers of the previous figure: the replay rebuilds it
            // every frame, and detached meshes would otherwise pile up.
            while (figure.children.length) {
                const child = figure.children[0];
                figure.remove(child);
                child.traverse(o => {
                    if (o.geometry) o.geometry.dispose();
                    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m.dispose());
                });
            }

            if (pose) {
                const getV = (n) => toV3(pose, n);
                addBonesFor(getV, BONE_CONNECTIONS, hlBones, hlColor);
                addJointsAndExtras(getV, hlBones, hlColor);
            }
            // Safety net: no pose, or captured data had no joints matching the
            // expected marker names → never leave the box blank, show the
            // reference right-handed swing instead.
            usingFallback = !figure.children.length;
            if (usingFallback) drawStaticFallback(hlBones, hlColor);
            frameCamera();
        }

        // Add a tapered wooden bat from the hands out to the barrel tip, with a knob.
        function addBat(getV) {
            const rw = getV('RWrist'), lw = getV('LWrist');
            if (!rw || !lw) return;
            const grip = new THREE.Vector3().addVectors(rw, lw).multiplyScalar(0.5);
            const tip = getV('BatTip');
            if (!tip) return;
            const axis = new THREE.Vector3().subVectors(tip, grip).normalize();
            const knob = grip.clone().add(axis.clone().multiplyScalar(-0.06));
            addBone(knob, tip, 0.016, 0.034, new THREE.Color(SKEL_BAT), false); // handle → barrel
            addJoint(knob, 0.026, SKEL_BAT, false);                              // knob
            addJoint(tip, 0.034, SKEL_BAT, false);                              // barrel end cap
        }

        function drawStaticFallback(hlBones, hlColor) {
            // Default reference figure: a right-handed swing at contact (with bat).
            const P = RIGHTY_SWING_POSE;
            const getV = (n) => (n === 'BatTip' ? new THREE.Vector3(...BAT_TIP) : (P[n] ? new THREE.Vector3(...P[n]) : null));
            const conns = BONE_CONNECTIONS.concat([['RAnkle', 'RToe'], ['LAnkle', 'LToe']]);
            addBonesFor(getV, conns, hlBones, hlColor);
            addJointsAndExtras(getV, hlBones, hlColor);
            addBat(getV);
        }

        // Recenter the figure on its bounding box and pull the camera back so the
        // whole skeleton fills the frame — robust to any units or world offset.
        function frameCamera() {
            const savedRot = pivot.rotation.clone();
            pivot.rotation.set(0, 0, 0);
            figure.position.set(0, 0, 0);
            pivot.updateMatrixWorld(true);

            // During a replay the camera fits the whole swing once, so the figure
            // moves through a still frame instead of the view re-zooming each frame.
            const box = (replayBox && !usingFallback) ? replayBox.clone() : new THREE.Box3().setFromObject(figure);
            if (box.isEmpty()) { pivot.rotation.copy(savedRot); return; }

            const center = box.getCenter(new THREE.Vector3());
            figure.position.copy(center).multiplyScalar(-1);

            // Fit the actual box on BOTH axes. Fitting only the vertical FOV clipped
            // the figure left/right; fitting the bounding SPHERE left a standing
            // figure tiny, because the sphere is far larger than the body is wide.
            // Width uses max(x, z) so the figure still fits while being rotated.
            const size = box.getSize(new THREE.Vector3());
            const halfH = Math.max(size.y / 2, 0.05);
            const halfW = Math.max(Math.max(size.x, size.z) / 2, 0.05);
            const vFov = (camera.fov * Math.PI) / 180;
            const hFov = 2 * Math.atan(Math.tan(vFov / 2) * (camera.aspect || 1));
            const radius = Math.max(box.getBoundingSphere(new THREE.Sphere()).radius, 0.1);
            // Fit the NEAR face of the box, not its centre plane. Under a
            // perspective camera the parts of the figure closest to the lens
            // project larger; fitting the centre let a swing with ~1 m of depth
            // (arms and lead leg reaching toward the camera) overflow the frame
            // top and bottom by roughly a third. halfD uses max(x, z) because the
            // pivot is rotated, so either horizontal extent can face the camera.
            const halfD = Math.max(Math.max(size.x, size.z) / 2, 0.05);
            const dist = (Math.max(halfH / Math.tan(vFov / 2),
                                   halfW / Math.tan(hFov / 2)) + halfD) * 1.06;
            camera.position.set(0, 0, dist);
            camera.near = Math.max(dist - radius * 2, 0.001);
            camera.far = dist + radius * 4;
            camera.updateProjectionMatrix();

            pivot.rotation.copy(savedRot);
            pivot.updateMatrixWorld(true);
            render();
        }

        const pose = getPose(contactFrame);
        let usingFallback = false;
        // The extent of the whole swing, for a camera that holds still during replay.
        let replayBox = null;
        if (frames && frames.length >= 5) {
            const pts = [];
            frames.forEach(f => JOINT_NAMES.concat(['BatTip']).forEach(n => { const v = toV3(f, n); if (v) pts.push(v); }));
            if (pts.length > 20) replayBox = new THREE.Box3().setFromPoints(pts).expandByScalar(0.06);
        }
        // Diagnostics so an empty/blank viewer can be traced from the console.
        console.info('[skeleton] frames:', frames ? frames.length : 0,
            '| markers in frame 0:', pose ? Object.keys(pose) : '(none)',
            '| matched joints:', pose ? JOINT_NAMES.filter(n => Array.isArray(pose[n])).length : 0,
            '| scale:', scale);

        // Lighting rig (fixed to the scene, so shading shifts as the figure rotates).
        scene.add(new THREE.AmbientLight(0xffffff, 0.8));
        const keyLight = new THREE.DirectionalLight(0xffffff, 1.0); keyLight.position.set(2, 4, 3); scene.add(keyLight);
        const rimLight = new THREE.DirectionalLight(0xffffff, 0.35); rimLight.position.set(-3, 1.5, -2.5); scene.add(rimLight);

        try {
            buildSkeleton(pose, null, '#ffffff');
        } catch (err) {
            console.error('[skeleton] build failed, showing reference pose:', err);
            try { buildSkeleton(null, null, '#ffffff'); } catch (e) { /* give up gracefully */ }
        }

        // The viewport is responsive (aspect-ratio driven), so the renderer and
        // camera must follow it — otherwise the figure stretches or gets clipped
        // whenever the panel width changes.
        if (typeof ResizeObserver !== 'undefined') {
            const ro = new ResizeObserver(() => {
                const w = container.clientWidth, h = container.clientHeight;
                if (!w || !h) return;
                renderer.setSize(w, h);
                camera.aspect = w / h;
                camera.updateProjectionMatrix();
                frameCamera();
            });
            ro.observe(container);
        }

        cancelAnimationFrame(skeletonRaf);
        function animate() { skeletonRaf = requestAnimationFrame(animate); renderer.render(scene, camera); }
        animate();

        // ── Swing replay ────────────────────────────────────────────────────
        // The report carries the swing from load to follow-through; play it back
        // on the figure, keeping any highlighted body region lit. The same
        // controls drive the stick figure or, when a bone export is present, the
        // athlete's OpenSim bones.
        let mode = 'stick';
        const stickTrack = (frames && frames.length >= 5 && !usingFallback)
            ? { n: frames.length, contact: contactFrame, fps: skeletonFrames?.fps || 60 } : null;
        let track = stickTrack;
        let current = contactFrame, hl = null, hlColor = null;
        const stickBox = replayBox;

        // OpenSim bones (biostrike.bones.v1 motion + mesh pack), placed per frame
        // at each body's transform in ground, as OpenCap's viewer renders a trial.
        let boneBodies = null;      // name → { group, materials }
        const BONE_BODIES_FOR = {
            'midHip|RHip': ['pelvis'], 'midHip|LHip': ['pelvis'],
            'Neck|midHip': ['torso'], 'Neck|RShoulder': ['torso', 'humerus_r'], 'Neck|LShoulder': ['torso', 'humerus_l'],
            'RHip|RKnee': ['femur_r'], 'LHip|LKnee': ['femur_l'],
            'RKnee|RAnkle': ['tibia_r', 'talus_r', 'calcn_r', 'toes_r'], 'LKnee|LAnkle': ['tibia_l', 'talus_l', 'calcn_l', 'toes_l'],
            'RShoulder|RElbow': ['humerus_r'], 'LShoulder|LElbow': ['humerus_l'],
            'RElbow|RWrist': ['ulna_r', 'radius_r', 'hand_r'], 'LElbow|LWrist': ['ulna_l', 'radius_l', 'hand_l'],
        };
        function litBodies() {
            const lit = new Set();
            if (hl) hl.forEach(pair => (BONE_BODIES_FOR[pair] || []).forEach(b => lit.add(b)));
            return lit;
        }
        function decode(b64, Type) {
            const bin = atob(b64), bytes = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
            return new Type(bytes.buffer);
        }
        function clearFigure() {
            while (figure.children.length) {
                const child = figure.children[0];
                figure.remove(child);
                child.traverse(o => {
                    if (o.geometry) o.geometry.dispose();
                    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m.dispose());
                });
            }
        }
        function buildBones(pack) {
            clearFigure();
            boneBodies = {};
            const boneColor = new THREE.Color(cssVar('--bone', '#d8dfeb'));
            Object.entries(bones.motion.bodies).forEach(([name, body]) => {
                const group = new THREE.Group(), materials = [];
                body.geometries.forEach(g => {
                    const m = pack.meshes[g];
                    if (!m) return;
                    const geo = new THREE.BufferGeometry();
                    geo.setAttribute('position', new THREE.BufferAttribute(decode(m.positions, Float32Array), 3));
                    geo.setIndex(new THREE.BufferAttribute(decode(m.indices, m.index_type === 'u32' ? Uint32Array : Uint16Array), 1));
                    geo.computeVertexNormals();
                    const mat = new THREE.MeshStandardMaterial({ color: boneColor, roughness: 0.55, metalness: 0.05 });
                    const mesh = new THREE.Mesh(geo, mat);
                    mesh.scale.set(body.scale[0], body.scale[1], body.scale[2]);
                    group.add(mesh); materials.push(mat);
                });
                figure.add(group);
                boneBodies[name] = { group, materials };
            });
        }
        function applyBoneFrame(i) {
            const lit = litBodies();
            const boneColor = new THREE.Color(cssVar('--bone', '#d8dfeb'));
            const litColor = hlColor ? new THREE.Color(hlColor) : boneColor;
            Object.entries(bones.motion.bodies).forEach(([name, body]) => {
                const b = boneBodies[name]; if (!b) return;
                const t = body.translation[i], r = body.rotation[i];
                b.group.position.set(t[0], t[1], t[2]);
                b.group.quaternion.setFromEuler(new THREE.Euler(r[0], r[1], r[2]));
                const on = lit.has(name);
                b.materials.forEach(m => {
                    m.color.copy(on ? litColor : boneColor);
                    m.emissive.copy(on ? litColor : new THREE.Color(0x000000));
                    m.emissiveIntensity = on ? 0.35 : 0;
                });
            });
        }
        function boneTrackBox() {
            const box = new THREE.Box3(), n = bones.motion.time.length;
            [0, Math.floor(n / 3), Math.floor(2 * n / 3), n - 1].forEach(i => {
                applyBoneFrame(i); figure.position.set(0, 0, 0); pivot.updateMatrixWorld(true);
                const saved = pivot.rotation.clone(); pivot.rotation.set(0, 0, 0); pivot.updateMatrixWorld(true);
                box.union(new THREE.Box3().setFromObject(figure));
                pivot.rotation.copy(saved); pivot.updateMatrixWorld(true);
            });
            return box.expandByScalar(0.04);
        }

        // ── Real video ──────────────────────────────────────────────────────
        // The video runs on the same frames as the stick figure. Frame i shows
        // at video time frame_times[i] + offset: OpenCap's synced videos start
        // at capture time zero, so the offset is 0 unless the athlete marks
        // contact by hand (saved with the report).
        const vTimes = (stickTrack && skeletonFrames?.frame_times?.length === stickTrack.n)
            ? skeletonFrames.frame_times
            : (stickTrack ? Array.from({ length: stickTrack.n }, (_, k) => k / stickTrack.fps) : null);
        const hasVideo = !!(video && video.url && videoEl && stickTrack && vTimes);
        let vOffset = hasVideo ? (+video.offset || 0) : 0;
        let videoHolding = false;
        const vTime = i => Math.max(0, vTimes[Math.max(0, Math.min(stickTrack.n - 1, i))] + vOffset);
        function frameAtVideoTime(t) {
            let best = 0, bestD = Infinity;
            for (let k = 0; k < stickTrack.n; k++) {
                const d = Math.abs(vTimes[k] + vOffset - t);
                if (d < bestD) { bestD = d; best = k; }
            }
            return best;
        }
        if (hasVideo && videoEl.src !== video.url) { videoEl.src = video.url; videoEl.load(); }

        const showFrame = i => {
            if (!track) return;
            current = Math.max(0, Math.min(track.n - 1, Math.round(i)));
            if (mode === 'video') { if (!playing) videoEl.currentTime = vTime(current); }
            else if (mode === 'bones') { applyBoneFrame(current); render(); }
            else buildSkeleton(getPose(current), hl, hlColor);
            updateReplayUi();
        };
        const ui = {
            wrap: document.getElementById('replay'),
            play: document.getElementById('replay-play'),
            speed: document.getElementById('replay-speed'),
            scrub: document.getElementById('replay-scrub'),
            time: document.getElementById('replay-time'),
            view: document.getElementById('replay-view'),
            mark: document.getElementById('replay-mark'),
        };
        let playing = false, slowmo = true, playHead = contactFrame, lastT = 0, rafReplay = 0, holdUntil = 0;
        function updateReplayUi() {
            if (!ui.wrap || !track) return;
            const trackEl = ui.scrub.parentElement || ui.scrub;
            let ms, atContact;
            if (mode === 'video') {
                // In video mode the timeline runs in milliseconds of video, not
                // capture frames, so any moment of the swing can be picked.
                const t0 = vTime(0), t1 = vTime(track.n - 1), tc = vTime(track.contact);
                const t = Math.min(t1, Math.max(t0, videoEl.currentTime));
                ui.scrub.min = String(Math.round(t0 * 1000));
                ui.scrub.max = String(Math.round(t1 * 1000));
                ui.scrub.value = String(Math.round(t * 1000));
                trackEl.style.setProperty('--contact', `${((tc - t0) / Math.max(1e-6, t1 - t0)) * 100}%`);
                ms = Math.round((t - tc) * 1000);
                atContact = Math.abs(t - tc) < 0.5 / track.fps;
            } else {
                ui.scrub.min = '0';
                ui.scrub.max = String(track.n - 1);
                ui.scrub.value = String(current);
                trackEl.style.setProperty('--contact', `${(track.contact / (track.n - 1)) * 100}%`);
                ms = Math.round((current - track.contact) / track.fps * 1000);
                atContact = current === track.contact;
            }
            ui.time.textContent = atContact ? 'Contact' : (ms < 0 ? `${ms} ms` : `+${ms} ms`);
            ui.wrap.classList.toggle('at-contact', atContact);
        }
        function tickVideo(t) {
            // The video is the clock: read its time back into the frame index.
            if (t < holdUntil) { rafReplay = requestAnimationFrame(tick); return; }
            if (videoHolding) { videoHolding = false; videoEl.currentTime = vTime(0); videoEl.play().catch(() => {}); }
            if (videoEl.ended || videoEl.currentTime >= vTime(track.n - 1)) {
                videoEl.pause();
                if (autoplayOnce) { autoplayOnce = false; setPlaying(false); showFrame(track.contact); return; }
                current = track.n - 1; updateReplayUi();
                holdUntil = t + 500; videoHolding = true;
            } else {
                current = frameAtVideoTime(videoEl.currentTime);
                updateReplayUi();   // every tick, so the handle glides with the video
            }
            rafReplay = requestAnimationFrame(tick);
        }
        function tick(t) {
            if (!playing) return;
            if (mode === 'video') return tickVideo(t);
            const dt = lastT ? (t - lastT) / 1000 : 0; lastT = t;
            if (t < holdUntil) { rafReplay = requestAnimationFrame(tick); return; }
            playHead += dt * track.fps * (slowmo ? 0.25 : 1);
            if (playHead >= track.n - 1) {
                if (autoplayOnce) { autoplayOnce = false; setPlaying(false); showFrame(track.contact); return; }
                playHead = 0; holdUntil = t + 500;
            }
            if (Math.round(playHead) !== current) showFrame(playHead);
            rafReplay = requestAnimationFrame(tick);
        }
        function setPlaying(on) {
            playing = on && !!track;
            if (ui.play) { ui.play.textContent = playing ? 'Pause' : 'Play'; ui.play.setAttribute('aria-pressed', String(playing)); }
            if (ui.wrap) ui.wrap.classList.toggle('is-playing', playing);
            cancelAnimationFrame(rafReplay);
            if (mode === 'video') {
                videoHolding = false; holdUntil = 0;
                if (playing) {
                    if (current >= track.n - 1) current = 0;
                    videoEl.playbackRate = slowmo ? 0.25 : 1;
                    videoEl.currentTime = vTime(current);
                    videoEl.play().catch(() => setPlaying(false));
                } else videoEl.pause();
            }
            if (playing) { lastT = 0; playHead = current >= track.n - 1 ? 0 : current; rafReplay = requestAnimationFrame(tick); }
        }
        function setMode(next) {
            if (next === 'bones' && !(bones && bones.pack)) return;
            if (next === 'video' && !hasVideo) return;
            const wasPlaying = playing; setPlaying(false);
            mode = next;
            const isVideo = mode === 'video';
            container.hidden = isVideo;
            if (videoEl) videoEl.hidden = !isVideo;
            if (hintEl) hintEl.hidden = isVideo;
            if (syncEl) syncEl.hidden = !isVideo;
            if (isVideo) {
                track = stickTrack;
            } else if (mode === 'bones') {
                buildBones(bones.pack);
                const m = bones.motion;
                track = { n: m.time.length, contact: m.contact_frame ?? Math.floor(m.time.length / 2), fps: m.fps || 60 };
                replayBox = boneTrackBox();
            } else {
                track = stickTrack; replayBox = stickBox;
                clearFigure();
            }
            current = Math.min(current, track ? track.n - 1 : 0);
            if (ui.view) ui.view.value = mode;
            try { localStorage.setItem('bs_view', mode); } catch (e) { /* preference only */ }
            showFrame(track ? (current || track.contact) : 0);
            if (!isVideo) frameCamera();
            if (wasPlaying) setPlaying(true);
        }
        // Show the view switch once there is more than one view to switch between.
        // Options are added only for views this report has (hidden <option>s
        // still show in some browsers' menus).
        function refreshViews() {
            if (!ui.view) return;
            const opts = [['stick', 'Stick figure', !!stickTrack], ['bones', 'Skeleton', !!(bones && bones.pack)], ['video', 'Video', hasVideo]]
                .filter(o => o[2]);
            ui.view.innerHTML = opts.map(([v, label]) => `<option value="${v}">${label}</option>`).join('');
            ui.view.value = mode;
            (ui.view.closest('.replay-select') || ui.view).hidden = opts.length < 2;
        }
        let autoplayOnce = false;
        stopReplay(); stopReplay = () => { autoplayOnce = false; setPlaying(false); if (videoEl) videoEl.pause(); };
        if (ui.wrap) {
            ui.wrap.hidden = !track;
            ui.play.onclick = () => { autoplayOnce = false; setPlaying(!playing); };
            ui.speed.onclick = () => {
                slowmo = !slowmo;
                ui.speed.textContent = slowmo ? 'Slow-mo' : 'Real time';
                ui.speed.setAttribute('aria-pressed', String(slowmo));
                if (mode === 'video') videoEl.playbackRate = slowmo ? 0.25 : 1;
            };
            ui.scrub.oninput = () => {
                autoplayOnce = false; setPlaying(false);
                if (mode === 'video') {
                    // Seek to the exact millisecond; the nearest capture frame
                    // follows for the contact marker and label.
                    videoEl.currentTime = +ui.scrub.value / 1000;
                    current = frameAtVideoTime(videoEl.currentTime);
                    updateReplayUi();
                } else showFrame(+ui.scrub.value);
            };
            if (ui.view) ui.view.onchange = () => { autoplayOnce = false; setMode(ui.view.value); };
            // Line the video up by hand: whatever frame of video is showing now
            // is the moment of contact.
            if (ui.mark) ui.mark.onclick = () => {
                if (mode !== 'video') return;
                setPlaying(false);
                vOffset = videoEl.currentTime - vTimes[stickTrack.contact];
                video.offset = vOffset;
                current = stickTrack.contact; updateReplayUi();
                if (typeof video.onOffset === 'function') video.onOffset(vOffset);
            };
            refreshViews();
            updateReplayUi();
        }
        // Play the swing once, in slow motion, the first time it comes into view,
        // then settle on contact. Never for reduced-motion users.
        const calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        function armAutoplay() {
            if (calm || !track || !('IntersectionObserver' in window)) return;
            const io = new IntersectionObserver(entries => {
                if (entries.some(e => e.isIntersecting)) { io.disconnect(); autoplayOnce = true; showFrame(0); setPlaying(true); }
            }, { threshold: 0.5 });
            io.observe(container);
        }

        // Load the bone meshes when an export is present; switch to bones unless
        // the viewer chose the stick figure before.
        if (bones && bones.motion && (bones.pack || bones.geometry_url)) {
            const ready = bones.pack ? Promise.resolve(bones.pack)
                : fetch(bones.geometry_url).then(r => r.ok ? r.json() : Promise.reject(r.status));
            ready.then(pack => {
                bones.pack = pack;
                if (ui.wrap) ui.wrap.hidden = false;
                refreshViews();
                let pref = 'bones';
                try { pref = localStorage.getItem('bs_view') || 'bones'; } catch (e) { /* default */ }
                if (pref === 'video' && hasVideo) setMode('video');
                else if (pref !== 'stick') setMode('bones');
                armAutoplay();
            }).catch(err => {
                console.warn('[skeleton] bone meshes unavailable, keeping the stick figure:', err);
                refreshViews();
                if (hasVideo && readPref() === 'video') setMode('video');
                armAutoplay();
            });
        } else {
            if (hasVideo && readPref() === 'video') setMode('video');
            armAutoplay();
        }
        function readPref() { try { return localStorage.getItem('bs_view'); } catch (e) { return null; } }

        skeletonScene = {
            buildSkeleton, frames, contactFrame,
            get pose() { return getPose(current); },
            highlight(bonesSet, color) { hl = bonesSet; hlColor = color; showFrame(current); if (!track) buildSkeleton(getPose(current), hl, hlColor); },
            redraw() { if (mode === 'bones') showFrame(current); else buildSkeleton(getPose(current), hl, hlColor); },
        };
    }

    function attachSkeletonClickHandlers() {
        document.querySelectorAll('.dim-tile').forEach(tile => {
            tile.style.cursor = 'pointer';
            tile.addEventListener('click', () => {
                const key = tile.dataset.dimKey;
                const hit = METRIC_HIGHLIGHTS[key];
                if (!hit) return;
                if (skeletonScene) {
                    const hlBones = new Set();
                    for (const [a,b] of hit.bones) { hlBones.add(`${a}|${b}`); hlBones.add(`${b}|${a}`); }
                    skeletonScene.highlight(hlBones, hit.color);
                }
                document.getElementById('skeleton-label').textContent = tile.querySelector('.dim-name')?.textContent || humanize(key);
                document.getElementById('skeleton-metric-desc').textContent = hit.desc;
                document.getElementById('skeleton-panel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            });
        });
    }

    // ── Mechanics score v2 (backend/mechanics_score.py) ─────────────────
    // Average several swings part by part: a part counts where it was scored.
    // Overall swing-to-swing spread: the word first, then the number.
    function variationText(v) { return `${v.label}: swings vary ${Math.round(v.cv_pct)}% overall`; }

    // Hip timing read from the swing video: when each turn starts, not where it peaks.
    function videoLeadText(seq, tag) {
        const ms = Math.round(seq.lead_ms), first = ms >= 15, late = ms <= -15;
        const head = first ? 'Hips first' : late ? 'Sequence flag' : 'Hips and torso together';
        const cls = tag === 'span' ? ` class="${first ? 'val-good' : 'val-warn'}" style="font-weight:600;"` : '';
        const what = first ? `the hips start turning ${ms} ms before the torso` : late
            ? `the torso starts turning ${-ms} ms before the hips` : 'they start turning within 15 ms of each other';
        return `<${tag}${cls}>${head}</${tag}> <span class="text-muted">— ${what}, read from the swing video. In our lab swings most hitters are 25–130 ms hips-first.</span>`;
    }

    // Torso → lead arm, the second link of the kinematic sequence. Its own number:
    // not part of the hips → torso timing and not scored. '' when not measured.
    function armLinkHtml(m, rep) {
        const ms = m && m.torso_arm_sequence_gap_ms;
        if (!ms) return '';
        const when = Math.abs(ms) < 15 ? 'the lead arm and torso peak together'
            : `the lead arm peaks ${Math.abs(Math.round(ms))} ms ${ms < 0 ? 'before' : 'after'} the torso`;
        const g = rep && rep.torso_arm_gap;
        const basis = g && g.shown ? ` Middle value of ${g.n} swings; ${g.agree_pct}% are within 25 ms of it.` : '';
        return `<b>Sequence, link 2: torso → arm.</b> Here ${when}.${basis} Separate from the hips → torso timing and not scored.`;
    }

    function averageMechanics(list) {
        const ms = (list || []).filter(Boolean);
        if (!ms.length) return null;
        const first = ms[0];
        const components = first.components.map(c => {
            const same = ms.map(m => m.components.find(x => x.key === c.key)).filter(x => x && x.status === 'scored');
            const avg = k => same.length ? same.reduce((a, x) => a + (x[k] || 0), 0) / same.length : null;
            return { ...c, score: same.length ? Math.round(avg('score') * 10) / 10 : null,
                     value: same.length ? Math.round(avg('value') * 100) / 100 : c.value,
                     status: same.length ? 'scored' : 'skipped',
                     reason: same.length ? '' : (c.reason || 'not scored on any swing') };
        });
        const scored = components.filter(c => c.status === 'scored');
        const totalW = components.reduce((a, c) => a + c.weight, 0);
        const usedW = scored.reduce((a, c) => a + c.weight, 0);
        const coverage = totalW ? usedW / totalW : 0;
        return { ...first, components, coverage: Math.round(coverage * 100) / 100,
                 parts_scored: scored.length,
                 score: coverage >= 0.5 && usedW ? Math.round(scored.reduce((a, c) => a + c.score * c.weight, 0) / usedW) : null };
    }

    function renderMechanics(ms) {
        const panel = document.getElementById('mechanics-panel');
        if (!panel) return;
        if (!ms) { panel.classList.add('hidden'); return; }
        panel.classList.remove('hidden');
        const esc = v => String(v == null ? '' : v).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
        const fmt = (v, unit) => v == null ? '—'
            : unit === 'm' ? `${(v * 100).toFixed(1)} cm` : unit === '× height' ? `${(+v).toFixed(2)} × height`
            : `${Math.round(v * 10) / 10}${unit === '°' ? '°' : ' ' + unit}`;
        document.getElementById('mech-score').textContent = ms.score == null ? '—' : ms.score;
        document.getElementById('mech-basis').textContent = ms.score == null
            ? (ms.note || 'Not enough reliable measurements to give a mechanics score.')
            : `Based on ${ms.parts_scored} of ${ms.parts_total} parts (${Math.round(ms.coverage * 100)}% of the weight). Ranges for ${humanize(ms.skill_level || '').toLowerCase()} hitters.`;
        document.getElementById('mech-parts').innerHTML = ms.components.map(c => {
            const scored = c.status === 'scored';
            const tone = !scored ? '' : c.score >= 75 ? 'good' : c.score >= 45 ? 'ok' : 'weak';
            return `<li class="mech-part ${scored ? '' : 'is-skipped'}">
                <div class="mech-head">
                    <span class="mech-label">${esc(c.label)}</span>
                    <span class="mech-weight">${Math.round(c.weight * 100)}% of score</span>
                    <span class="mech-value">${scored ? Math.round(c.score) : 'Skipped'}</span>
                </div>
                <div class="mech-track"><span class="mech-fill ${tone}" style="transform:scaleX(${scored ? c.score / 100 : 0})"></span></div>
                <p class="mech-detail">${scored
                    ? `This swing: <strong>${esc(fmt(c.value, c.unit))}</strong>. Reference: ${esc(c.reference)}.`
                    : esc(c.reason)}</p>
                <p class="mech-source">${esc(c.source)} <span class="ev-badge ev-${esc(c.tier)}">${esc(c.tier)}</span></p>
            </li>`;
        }).join('');
    }

    function getDemographics() {
        const ft = parseFloat(document.getElementById('height-ft').value) || 6;
        const inc = parseFloat(document.getElementById('height-in').value) || 0;
        const lbs = parseFloat(document.getElementById('weight-lbs').value) || 180;
        const batOz = parseFloat(document.getElementById('bat-weight-oz').value) || 0;
        const batIn = parseFloat(document.getElementById('bat-length-in').value) || 0;
        return {
            height_m: ((ft * 12) + inc) * 0.0254,
            weight_kg: lbs * 0.453592,
            bat_mass_kg: batOz * 0.0283495,   // oz → kg
            bat_length_m: batIn * 0.0254,      // in → m
            // Blank means "infer from pose" on the server.
            handedness: document.getElementById('athlete-handedness')?.value || ''
        };
    }

    // What account.js may call. Everything else stays private to this file.
    window.BiostrikeApp = {
        API_BASE, API_HEADERS, cssVar, humanize,
        openSaved,
        getDemographics,
        getSkillLevel: () => selectedSkillLevel,
        setSkillLevel(level) {
            selectedSkillLevel = level || 'high_school';
            document.querySelectorAll('.skill-pill').forEach(p => p.classList.toggle('active', p.dataset.level === selectedSkillLevel));
        },
        showHome() {
            stopReplay();
            resultsSection.classList.add('hidden');
            uploadSection.classList.remove('hidden');
        },
        refreshHistory: () => { try { renderHistory(); } catch (e) { /* no report open */ } },
    };
    
    function showLoading() { loadingOverlay.classList.remove('hidden'); }
    function hideLoading() { loadingOverlay.classList.add('hidden'); }
    
    function showError(msg) {
        errorMessage.textContent = msg;
        errorToast.classList.add('show');
        setTimeout(hideError, 5000);
    }
    function hideError() { errorToast.classList.remove('show'); }
});
