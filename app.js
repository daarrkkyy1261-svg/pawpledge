// PawPledge: feature encoder, tree evaluator, photo features, app shell (single module).

// Feature encoder + gradient-boosted tree evaluator for the long-stay model.
// Mirrors the training pipeline exactly: same category codes, same TF-IDF, same tree order.

const STOP = new Set();

export function initAssets(assets) {
  // assets: { vocab, idf, stop_words, cat_maps, age_order, n_tab }
  assets.stopSet = new Set(assets.stop_words || []);
  assets.ageIndex = new Map((assets.age_order || []).map((k, i) => [k, i]));
  assets.catMaps = new Map(Object.entries(assets.cat_maps || {}).map(
    ([k, m]) => [k, new Map(Object.entries(m))]));
  assets.tabCols = assets.columns || [];
  return assets;
}

// --- text: word 1-2 grams, sublinear tf, idf, l2 normalisation (scikit-learn defaults) ---
export function tokenize(text) {
  return (text || '').toLowerCase().match(/[a-z0-9]+/g) || [];
}

export function tfidfVector(text, assets) {
  const toks = tokenize(text).filter(t => t.length >= 2 && !assets.stopSet.has(t));
  const counts = new Map();
  const bump = k => counts.set(k, (counts.get(k) || 0) + 1);
  for (const t of toks) bump(t);
  for (let i = 0; i + 1 < toks.length; i++) bump(toks[i] + ' ' + toks[i + 1]);
  const out = new Float64Array(assets.idf.length);
  let norm = 0;
  for (const [term, c] of counts) {
    const idx = assets.vocab[term];
    if (idx === undefined) continue;
    const w = (1 + Math.log(c)) * assets.idf[idx];
    out[idx] = w;
    norm += w * w;
  }
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < out.length; i++) out[i] /= norm;
  return out;
}

export function encodeProfile(p, assets) {
  const v = new Float64Array(assets.n_tab + assets.idf.length);
  assets.tabCols.forEach((c, i) => { v[i] = 0; });
  // categorical codes
  for (const [col, map] of assets.catMaps) {
    const i = assets.tabCols.indexOf(col);
    if (i < 0) continue;
    const raw = p[col] === undefined || p[col] === null || p[col] === '' ? 'NA' : String(p[col]);
    const code = map.has(raw) ? map.get(raw) : map.get('NA');
    v[i] = code === undefined ? 0 : code;
  }
  // numeric + derived profile fields
  const set = (col, val) => { const i = assets.tabCols.indexOf(col); if (i >= 0) v[i] = val; };
  for (const c of ['Quantity', 'Fee', 'VideoAmt', 'PhotoAmt']) set(c, Number(p[c] || 0));
  set('age_bin', assets.ageIndex.has(p.AGE_BIN) ? assets.ageIndex.get(p.AGE_BIN) : 3);
  set('has_name', p.Name ? 1 : 0);
  const d = p.Description || '';
  set('desc_len', d.length);
  set('desc_words', (d.trim() ? d.trim().split(/\s+/).length : 0));
  set('desc_exclaim', (d.match(/!/g) || []).length);
  const upper = (d.match(/[A-Z]/g) || []).length;
  set('desc_upper_frac', upper / (d.length + 1));
  set('desc_digits', (d.match(/[0-9]/g) || []).length);
  // text block
  const t = tfidfVector(d, assets);
  v.set(t, assets.n_tab);
  return v;
}

function treeScore(tree, x) {
  let i = 0;
  for (let guard = 0; guard < 200; guard++) {
    const f = tree.f[i];
    if (f < 0) return tree.v[i];
    const thr = tree.t[i];
    let goLeft;
    if (typeof thr === 'string' && thr.includes('||')) {
      goLeft = thr.split('||').some(s => Number(s) === x[f]);
    } else {
      goLeft = x[f] <= thr;
    }
    i = goLeft ? tree.l[i] : tree.r[i];
  }
  return 0;
}

export function rawScore(model, x) {
  let s = 0;
  for (const t of model.trees) s += treeScore(t, x);
  return s;
}

export const sigmoid = z => 1 / (1 + Math.exp(-z));

export function predictLongStay(model, x) {
  return sigmoid(rawScore(model, x));
}


// Interpretable photo features, computed identically to the training extractor.
// Input: {data: Uint8ClampedArray RGB, width, height} of a square 256x256 render.

const SIZE = 256;
const SIGMA = 1.0, RADIUS = 3;

function gaussKernel() {
  const k = new Float32Array(2 * RADIUS + 1);
  let s = 0;
  for (let i = -RADIUS; i <= RADIUS; i++) { const v = Math.exp(-0.5 * (i / SIGMA) ** 2); k[i + RADIUS] = v; s += v; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  return k;
}
const K = gaussKernel();

function gaussBlur(a) { // a: Float32Array SIZE*SIZE, edge padding, same as numpy version
  const pad = SIZE + 2 * RADIUS;
  const p = new Float32Array(pad * pad);
  for (let y = 0; y < pad; y++) {
    const sy = Math.min(SIZE - 1, Math.max(0, y - RADIUS));
    for (let x = 0; x < pad; x++) {
      const sx = Math.min(SIZE - 1, Math.max(0, x - RADIUS));
      p[y * pad + x] = a[sy * SIZE + sx];
    }
  }
  const tmp = new Float32Array(SIZE * pad);
  for (let y = 0; y < pad; y++)
    for (let x = 0; x < SIZE; x++) {
      let acc = 0;
      for (let i = 0; i < K.length; i++) acc += p[y * pad + x + i] * K[i];
      tmp[y * SIZE + x] = acc;
    }
  const out = new Float32Array(SIZE * SIZE);
  for (let y = 0; y < SIZE; y++)
    for (let x = 0; x < SIZE; x++) {
      let acc = 0;
      for (let i = 0; i < K.length; i++) acc += tmp[(y + i) * SIZE + x] * K[i];
      out[y * SIZE + x] = acc;
    }
  return out;
}

export function photoFeatures(rgb) {
  const n = SIZE * SIZE;
  const luma = new Float32Array(n), sat = new Float32Array(n);
  const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = rgb[i * 3] / 255, g = rgb[i * 3 + 1] / 255, b = rgb[i * 3 + 2] / 255;
    R[i] = r; G[i] = g; B[i] = b;
    luma[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    sat[i] = mx > 0 ? (mx - mn) / Math.max(mx, 1e-6) : 0;
  }
  const mean = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s / a.length; };
  const std = a => { const m = mean(a); let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - m) ** 2; return Math.sqrt(s / a.length); };

  const lumaMean = mean(luma), lumaStd = std(luma);
  let dark = 0, bright = 0;
  for (let i = 0; i < n; i++) { if (luma[i] < 0.08) dark++; if (luma[i] > 0.97) bright++; }

  // sharpness: variance of the Laplacian on the blurred luma (blurred in 0-255 units)
  const sm = gaussBlur(Float32Array.from(luma, v => v * 255));
  let lapSum = 0, lapSum2 = 0, cnt = 0;
  for (let y = 1; y < SIZE - 1; y++)
    for (let x = 1; x < SIZE - 1; x++) {
      const c = y * SIZE + x;
      const lap = sm[c - SIZE] + sm[c + SIZE] + sm[c - 1] + sm[c + 1] - 4 * sm[c];
      lapSum += lap; lapSum2 += lap * lap; cnt++;
    }
  const lapMean = lapSum / cnt;
  const sharpness = lapSum2 / cnt - lapMean * lapMean;

  // edge density via central-difference gradient magnitude
  let edges = 0, ecnt = 0;
  for (let y = 1; y < SIZE - 1; y++)
    for (let x = 1; x < SIZE - 1; x++) {
      const c = y * SIZE + x;
      const gx = (sm[c + 1] - sm[c - 1]) / 2, gy = (sm[c + SIZE] - sm[c - SIZE]) / 2;
      if (Math.hypot(gx, gy) > 18) edges++;
      ecnt++;
    }

  // colourfulness (Hasler-Suesstrunk)
  const rgArr = new Float32Array(n), ybArr = new Float32Array(n);
  for (let i = 0; i < n; i++) { rgArr[i] = R[i] - G[i]; ybArr[i] = 0.5 * (R[i] + G[i]) - B[i]; }
  const rgM = mean(rgArr), ybM = mean(ybArr);
  const colorfulness = Math.sqrt(std(rgArr) ** 2 + std(ybArr) ** 2) + 0.3 * Math.sqrt(rgM ** 2 + ybM ** 2);

  // subject coverage proxy: fraction of pixels far from the mean border colour
  let br = 0, bg = 0, bb = 0, bn = 0;
  for (let x = 0; x < SIZE; x++) for (const y of [0, SIZE - 1]) { const i = y * SIZE + x; br += R[i]; bg += G[i]; bb += B[i]; bn++; }
  for (let y = 0; y < SIZE; y++) for (const x of [0, SIZE - 1]) { const i = y * SIZE + x; br += R[i]; bg += G[i]; bb += B[i]; bn++; }
  br /= bn; bg /= bn; bb /= bn;
  let cover = 0;
  for (let i = 0; i < n; i++) {
    const d = Math.hypot(R[i] - br, G[i] - bg, B[i] - bb);
    if (d > 0.28) cover++;
  }

  // luma histogram entropy, 32 bins
  const hist = new Float64Array(32);
  for (let i = 0; i < n; i++) hist[Math.min(31, Math.floor(luma[i] * 32))]++;
  let ent = 0;
  for (let i = 0; i < 32; i++) { const p = hist[i] / n; if (p > 0) ent -= p * Math.log2(p); }

  // centre vs ring mean luma
  const h = SIZE >> 1;
  let cs = 0, cn = 0;
  for (let y = h >> 1; y < (h >> 1) + h; y++) for (let x = h >> 1; x < (h >> 1) + h; x++) { cs += luma[y * SIZE + x]; cn++; }
  const centre = cs / cn;
  const ring = (lumaMean * n - cs) / (n - cn);

  return {
    luma_mean: lumaMean, luma_std: lumaStd, dark_frac: dark / n, bright_frac: bright / n,
    sharpness, edge_density: edges / ecnt, colorfulness, coverage: cover / n, entropy: ent,
    centre_ring_contrast: centre - ring, sat_mean: mean(sat), sat_std: std(sat),
    contrast: lumaStd,
  };
}


// PawPledge app shell: model loading, scoring, ranking, cards, sandbox checkout, ledger.



const state = { bundle: null, assets: null, photoModel: null, pets: [], scores: new Map(), ledger: [] };
const RM = n => 'RM ' + (Math.round(n * 100) / 100).toLocaleString('en-MY', { minimumFractionDigits: 2, maximumFractionDigits: 2 });

// ---------- assets ----------
const PETS_KEY = 'pawpledge.pets.v1';
export function savedPets() {
  try { return JSON.parse(localStorage.getItem(PETS_KEY) || '[]'); } catch { return []; }
}
export function addSavedPet(pet) {
  const rows = savedPets().filter(p => p.id !== pet.id);
  rows.unshift(pet);
  localStorage.setItem(PETS_KEY, JSON.stringify(rows));
  return rows;
}
export function removeSavedPet(id) {
  localStorage.setItem(PETS_KEY, JSON.stringify(savedPets().filter(p => p.id !== id)));
}

export async function boot({ withPhoto = true } = {}) {
  const [bundle, photoModel, petsJson] = await Promise.all([
    Promise.all([
      fetch('model_meta.json').then(r => r.json()),
      fetch('trees_1.json').then(r => r.json()),
      fetch('trees_2.json').then(r => r.json()),
      fetch('trees_3.json').then(r => r.json()),
      fetch('trees_4.json').then(r => r.json()),
      fetch('trees_5.json').then(r => r.json()),
    ]).then(([meta, a, b, c, d, e]) => ({ ...meta, model: { ...meta.model, trees: a.concat(b, c, d, e) } })),
    withPhoto ? fetch('photo_model.json').then(r => r.json()) : Promise.resolve(null),
    Promise.all([fetch('pets.json').then(r => r.json()),
                fetch('pets_cats.json').then(r => r.json()).catch(() => ({ pets: [] }))])
      .then(([a, b]) => ({ pets: a.pets.concat(b.pets || []) })),
  ]);
  state.bundle = bundle;
  state.assets = initAssets(bundle);
  state.photoModel = photoModel;
  state.pets = petsJson.pets.concat(savedPets().map(p => ({ ...p, mine: true })));
  state.ledger = readLedger();
  return state;
}

// ---------- scoring ----------
function evalTrees(model, x) {
  let s = 0;
  for (const t of model.trees) {
    let i = 0;
    for (let g = 0; g < 200; g++) {
      const f = t.f[i];
      if (f < 0) { s += t.v[i]; break; }
      const thr = t.t[i];
      const goLeft = (typeof thr === 'string' && thr.includes('||'))
        ? thr.split('||').some(v => Number(v) === x[f])
        : x[f] <= thr;
      i = goLeft ? t.l[i] : t.r[i];
    }
  }
  return s;
}

export function profileRisk(pet) {
  const x = encodeProfile(pet.profile, state.assets);
  return predictLongStay(state.bundle.model, x);
}

export function appealFromFeatures(f) {
  if (!state.photoModel) return null;
  const x = state.photoModel.features.map(k => f[k] ?? 0);
  const pLong = 1 / (1 + Math.exp(-evalTrees(state.photoModel, x)));
  const appeal = 1 - pLong;
  const q = state.photoModel.appeal_quantiles;
  let lo = 0, hi = q.length - 1;
  while (lo < hi) { const m = (lo + hi) >> 1; if (q[m] < appeal) lo = m + 1; else hi = m; }
  return { appeal: Math.round((lo / (q.length - 1)) * 100), raw: appeal };
}

const imgCache = new Map();
export function loadPhoto(url) {
  if (imgCache.has(url)) return imgCache.get(url);
  const p = new Promise((res, rej) => {
    const im = new Image();
    im.crossOrigin = 'anonymous';
    im.onload = () => res(im);
    im.onerror = rej;
    im.src = url;
  });
  imgCache.set(url, p);
  return p;
}

export function squareImageData(img, size = 256) {
  const c = document.createElement('canvas');
  c.width = size; c.height = size;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  const s = Math.min(img.width, img.height);
  ctx.drawImage(img, (img.width - s) / 2, (img.height - s) / 2, s, s, 0, 0, size, size);
  return ctx.getImageData(0, 0, size, size).data;
}

export async function photoAppealFor(url) {
  try {
    const img = await loadPhoto(url);
    const f = photoFeatures(squareImageData(img));
    return { ...appealFromFeatures(f), features: f };
  } catch (e) {
    return null;
  }
}

// ---------- ranking ----------
// Impact = need x unmet need x time pressure. All three components are shown in the UI.
export function scorePet(pet, photo) {
  const pLong = profileRisk(pet);
  const unmet = Math.max(0, 1 - pet.raised / pet.goal);
  const days = pet.care_plan.find(p => p.label === 'Kennel day')?.qty || 21;
  const impact = pLong * unmet * (1 + Math.min(days, 45) / 90);
  return {
    pLong, unmet, impact,
    appeal: photo ? photo.appeal : null,
    days,
    perDay: pet.care_plan.find(p => p.label === 'Kennel day')?.unit || 12,
  };
}

export function rankPets(pets) {
  return [...pets].sort((a, b) => (state.scores.get(b.id)?.impact || 0) - (state.scores.get(a.id)?.impact || 0));
}

export function impactLabel(v) {
  if (v >= 0.45) return { text: 'Highest impact', cls: 'red' };
  if (v >= 0.3) return { text: 'High impact', cls: 'amber' };
  if (v >= 0.15) return { text: 'Steady', cls: 'green' };
  return { text: 'Lower need', cls: '' };
}

// ---------- rendering ----------
export function petCard(pet, rank, opts = {}) {
  const s = state.scores.get(pet.id) || {};
  const pct = Math.round((pet.raised / pet.goal) * 100);
  const lab = impactLabel(s.impact || 0);
  const el = document.createElement('article');
  el.className = 'pet';
  el.innerHTML = `
    <div class="ph">
      <img src="${pet.photo}" alt="${pet.name}, ${pet.species.toLowerCase()} awaiting adoption" loading="lazy">
      ${rank ? `<span class="rank">#${rank} where it matters</span>` : ''}
      ${opts.showAppeal ? `<span class="appeal" title="Photo signal from the photo model">${s.appeal === null || s.appeal === undefined ? '<span class="skeleton" style="width:34px;height:9px"></span>' : `◐ ${s.appeal}/100 photo`}</span>` : ''}
    </div>
    <div class="body">
      <div class="name"><h3>${pet.name}</h3><span class="meta">${pet.species} · ${pet.breed}</span></div>
      <div class="meta">${pet.shelter} · ${pet.state}</div>
      <div class="score-row">
        ${pet.mine ? '<span class="chip dark">Your listing</span>' : ''}
        <span class="chip ${lab.cls}">${lab.text}</span>
        <span class="chip">${Math.round((s.pLong || 0) * 100)}% still waiting at 100 days</span>
      </div>
      <div>
        <div class="bar"><i style="width:${pct}%"></i></div>
        <div class="goal" style="margin-top:6px"><b>${RM(pet.raised)}</b> of ${RM(pet.goal)} · ${pct}%</div>
      </div>
      <div class="foot">
        <span class="tiny muted">${RM(s.perDay || 12)}/day of kennel care</span>
        <button class="btn sm rust" data-fund="${pet.id}">Fund ${pet.name}</button>
      </div>
    </div>`;
  el.querySelector('[data-fund]').addEventListener('click', () => openFund(pet));
  return el;
}

export function renderPets(container, pets, opts = {}) {
  container.innerHTML = '';
  const ranked = opts.ranked ? rankPets(pets) : pets;
  ranked.forEach((p, i) => container.appendChild(petCard(p, opts.ranked ? i + 1 : null, opts)));
}

// score every pet: profile immediately, photo when decoded
export async function scoreAll(onUpdate) {
  for (const pet of state.pets) {
    state.scores.set(pet.id, scorePet(pet));
    onUpdate && onUpdate();
    photoAppealFor(pet.photo).then(photo => {
      if (!photo) return;
      const s = state.scores.get(pet.id);
      state.scores.set(pet.id, { ...s, appeal: photo.appeal, photoFeatures: photo.features });
      onUpdate && onUpdate();
    });
  }
}

// ---------- ledger + sandbox checkout ----------
const LEDGER_KEY = 'pawpledge.ledger.v1';
export function readLedger() {
  try { return JSON.parse(localStorage.getItem(LEDGER_KEY) || '[]'); } catch { return []; }
}
export function writeLedger(rows) {
  state.ledger = rows;
  localStorage.setItem(LEDGER_KEY, JSON.stringify(rows));
}
// Donation-abuse review rules. Deliberately conservative: they queue a row for a human, they never
// block or void a gift. Evaluated on a synthetic generator in the notebook; precision 1.00 /
// recall 0.48 there, which describes that simulation and not real traffic.
export function abuseFlag(row, prior) {
  const sameCampaign = prior.filter(r => r.petId === row.petId).length;
  const deviceReuse = prior.length;
  const gap = prior.length ? (new Date(row.at) - new Date(prior[0].at)) / 1000 : Infinity;
  const flagged = deviceReuse >= 5 && sameCampaign >= 6 && (gap < 30 || deviceReuse === 0);
  return { flagged, deviceReuse, sameCampaign, gap: Math.round(gap) };
}

export function recordDonation({ pet, amount, kind = 'one-off', name = 'Anonymous' }) {
  const feeRate = 0.019, feeFixed = 1.0;
  const fee = Math.round((amount * feeRate + feeFixed) * 100) / 100;
  const prior = state.ledger.slice();
  const row = {
    id: 'd-' + Math.random().toString(36).slice(2, 9),
    at: new Date().toISOString(), petId: pet.id, petName: pet.name, shelter: pet.shelter,
    amount, fee, net: Math.round((amount - fee) * 100) / 100, kind, donor: name, status: 'settled (sandbox)',
  };
  const review = abuseFlag(row, prior);
  row.deviceReuse = review.deviceReuse;
  row.sameCampaign = review.sameCampaign;
  row.flag = review.flagged;
  writeLedger([row, ...state.ledger]);
  pet.raised = Math.min(pet.goal, pet.raised + amount);
  return row;
}

export function openFund(pet) {
  const s = state.scores.get(pet.id) || {};
  const need = Math.max(0, pet.goal - pet.raised);
  const amounts = [10, 25, 50].filter(a => a <= Math.max(need, 10));
  const sheet = document.getElementById('modal');
  sheet.innerHTML = `
  <div class="sheet">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:14px">
      <div>
        <div class="kicker">Fund ${pet.name}</div>
        <h2 style="margin:.2em 0 .3em">${RM(need)} left of ${RM(pet.goal)}</h2>
      </div>
      <button class="btn ghost sm" data-close>Close</button>
    </div>
    <p class="small muted" style="margin-top:0">Your money buys named units of care for this pet. ${Math.round((s.pLong || 0) * 100)}% chance they are still waiting in 100 days; the plan below covers ${s.days || 21} days.</p>
    <table>
      <tr><th>Care unit</th><th class="num">Unit</th><th class="num">Qty</th><th class="num">Cost</th></tr>
      ${pet.care_plan.map(p => `<tr><td>${p.label}</td><td class="num">${RM(p.unit)}</td><td class="num">${p.qty}</td><td class="num">${RM(p.unit * p.qty)}</td></tr>`).join('')}
      <tr><td colspan="3"><b>Total plan</b></td><td class="num"><b>${RM(pet.care_plan.reduce((a, p) => a + p.unit * p.qty, 0))}</b></td></tr>
    </table>
    <div id="payform">
    <div style="margin:18px 0 10px" class="row">
      <div>
        <label for="amt">Amount</label>
        <select id="amt">${amounts.map(a => `<option value="${a}">${RM(a)}</option>`).join('')}<option value="${Math.max(need, 10)}">${RM(Math.max(need, 10))} (rest of plan)</option></select>
      </div>
      <div>
        <label for="dn">Your name (optional)</label>
        <input id="dn" placeholder="Anonymous" />
      </div>
    </div>
    <label style="display:flex;gap:9px;align-items:flex-start;font-weight:500;font-size:.84rem;color:var(--ink-2)">
      <input type="checkbox" id="sb" checked style="width:auto;margin-top:3px" />
      <span>Sandbox checkout. No card is charged. The ledger records the settlement, the processor fee and the net amount that reaches ${pet.shelter}.</span>
    </label>
    <div style="display:flex;gap:10px;margin-top:18px">
      <button class="btn rust" id="pay">Pay in sandbox</button>
      <button class="btn ghost" data-close>Cancel</button>
    </div>
    </div>
    <div id="done" style="display:none;margin-top:16px"></div>
  </div>`;
  sheet.classList.add('open');
  sheet.querySelectorAll('[data-close]').forEach(b => b.addEventListener('click', () => sheet.classList.remove('open')));
  sheet.addEventListener('click', e => { if (e.target === sheet) sheet.classList.remove('open'); });
  sheet.querySelector('#pay').addEventListener('click', () => {
    const amount = Number(sheet.querySelector('#amt').value);
    const name = sheet.querySelector('#dn').value.trim() || 'Anonymous';
    const row = recordDonation({ pet, amount, name });
    const form = sheet.querySelector('#payform');
    if (form) form.style.display = 'none';
    sheet.querySelector('#done').style.display = 'block';
    sheet.querySelector('#done').innerHTML = `
      <div class="panel tint">
        <div class="tag-live">Settled in sandbox</div>
        <p style="margin:.6em 0 0"><b>${RM(row.amount)}</b> from ${row.donor} → ${RM(row.net)} to ${row.shelter} after ${RM(row.fee)} processing. Receipt <span class="mono">${row.id}</span>.</p>
        <div style="display:flex;gap:12px;align-items:center;margin-top:10px;flex-wrap:wrap">
          <a class="link small" href="ledger.html">See the ledger</a>
          <button class="btn ghost sm" data-close>Close</button>
        </div>
      </div>`;
    document.dispatchEvent(new CustomEvent('pawpledge:donation', { detail: row }));
  });
}

export { state, RM };
