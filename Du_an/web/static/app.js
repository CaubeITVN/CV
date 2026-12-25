'use strict';

// Màu vẽ lên ảnh: cố định (không theo giao diện sáng/tối) vì nền là ảnh chụp.
const DRAW_COLORS = { mser_hog_svm: '#ff8a1f', dbnet_vietocr: '#3d7bff', yolo_vietocr: '#b45cff' };
const GT_COLOR = '#22d36b';

const state = {
  methods: [],
  selected: new Set(),
  source: null,          // { type: 'upload', file } | { type: 'sample', id }
  last: null,            // phản hồi /api/predict gần nhất
  img: null,             // HTMLImageElement của ảnh đã xử lý
  hover: {},             // key -> chỉ số từ đang trỏ chuột
};

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtMs = (ms) => (ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : Math.round(ms) + ' ms');

// ---------------- Tabs ----------------
document.querySelectorAll('.tab').forEach((t) => t.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x === t));
  document.querySelectorAll('.panel').forEach((p) => p.classList.toggle('active', p.id === 'tab-' + t.dataset.tab));
  if (t.dataset.tab === 'metrics') loadMetrics();
}));

// ---------------- Phương pháp (mặc định chạy tất cả phương pháp sẵn sàng) ----------------
async function loadMethods() {
  state.methods = await (await fetch('/api/methods')).json();
  state.selected.clear();
  for (const m of state.methods) {
    if (m.status.ready) state.selected.add(m.key);
  }
  updateRun();
}

function updateRun() {
  const ok = state.source && state.selected.size > 0;
  $('#run').disabled = !ok;
  $('#run-hint').textContent = !state.source ? 'Chưa chọn ảnh.' : state.selected.size === 0 ? 'Không có phương pháp nào sẵn sàng.' : '';
}

// ---------------- Chọn ảnh ----------------
const dz = $('#dropzone');
const fileInput = $('#file-input');

function setPreview(src) {
  const p = $('#preview');
  p.src = src; p.hidden = false;
  $('#drop-hint').hidden = true;
  dz.classList.add('selected');
}

function chooseFile(file) {
  if (!file || !file.type.startsWith('image/')) { $('#run-hint').textContent = 'File không phải ảnh.'; return; }
  state.source = { type: 'upload', file };
  document.querySelectorAll('.samples button').forEach((b) => b.classList.remove('selected'));
  setPreview(URL.createObjectURL(file));
  updateRun();
}

fileInput.addEventListener('change', () => chooseFile(fileInput.files[0]));
dz.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('drag'); }));
['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('drag'); }));
dz.addEventListener('drop', (e) => chooseFile(e.dataTransfer.files[0]));
document.addEventListener('paste', (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith('image/'));
  if (item) chooseFile(item.getAsFile());
});

async function loadSamples() {
  const data = await (await fetch('/api/samples')).json();
  const box = $('#samples');
  if (!data.available) {
    box.innerHTML = '<div class="none">Không tìm thấy <code>data/raw/VinText.zip</code> nên không có ảnh mẫu.</div>';
    return;
  }
  for (const id of data.ids) {
    const b = document.createElement('button');
    b.type = 'button'; b.title = id;
    b.innerHTML = `<img loading="lazy" src="/api/samples/${id}/thumb" alt="${id}">`;
    b.addEventListener('click', () => {
      state.source = { type: 'sample', id };
      document.querySelectorAll('.samples button').forEach((x) => x.classList.toggle('selected', x === b));
      setPreview(`/api/samples/${id}/thumb`);
      updateRun();
    });
    box.appendChild(b);
  }
}

// ---------------- Chạy ----------------
$('#run').addEventListener('click', run);

async function run() {
  const keys = state.methods.map((m) => m.key).filter((k) => state.selected.has(k));
  const fd = new FormData();
  fd.append('methods', keys.join(','));
  if (state.source.type === 'upload') fd.append('file', state.source.file);
  else fd.append('sample', state.source.id);

  const grid = $('#results');
  grid.innerHTML = keys.map((k) => {
    const m = state.methods.find((x) => x.key === k);
    return `<article class="card result m-${k}"><header><h3>${esc(m.name)}</h3><span class="group">${esc(m.group)}</span></header>
      <div class="loading"><div class="spinner"></div>Đang xử lý…<br><small>Lần chạy đầu phải nạp mô hình nên có thể mất vài chục giây.</small></div></article>`;
  }).join('');
  $('#run').disabled = true;
  $('#results-toolbar').hidden = true;

  try {
    const res = await fetch('/api/predict', { method: 'POST', body: fd });
    const raw = await res.text();
    let data = {};
    try { data = JSON.parse(raw); } catch { /* lỗi HTTP dạng văn bản thuần */ }
    if (!res.ok) throw new Error(data.detail || raw || res.statusText);
    state.last = data;
    state.hover = {};
    state.img = await loadImage(data.image);
    renderResults(keys);
  } catch (err) {
    grid.innerHTML = `<div class="card error">Lỗi: ${esc(err.message)}</div>`;
  } finally {
    updateRun();
  }
}

function loadImage(src) {
  return new Promise((ok, fail) => { const i = new Image(); i.onload = () => ok(i); i.onerror = fail; i.src = src; });
}

// Thứ tự đọc: theo dòng (gần cùng tung độ tâm) rồi trái sang phải.
function readingOrder(words) {
  const info = words.map((w, i) => {
    const ys = w.polygon.map((p) => p[1]); const xs = w.polygon.map((p) => p[0]);
    return { i, cy: (Math.min(...ys) + Math.max(...ys)) / 2, h: Math.max(...ys) - Math.min(...ys), x: Math.min(...xs) };
  });
  info.sort((a, b) => (Math.abs(a.cy - b.cy) < Math.min(a.h, b.h) / 2 ? a.x - b.x : a.cy - b.cy));
  return info.map((o) => o.i);
}

function renderResults(keys) {
  const d = state.last;
  const grid = $('#results');
  grid.innerHTML = '';
  const hasGT = !!d.gt;
  $('#results-toolbar').hidden = false;
  $('#gt-toggle-wrap').hidden = !hasGT;
  $('#legend').innerHTML = (hasGT ? `<span><i class="dash"></i>Nhãn đúng</span>` : '') +
    keys.map((k) => `<span><i style="background:${DRAW_COLORS[k]}"></i>${esc(state.methods.find((m) => m.key === k).name)}</span>`).join('');

  for (const k of keys) {
    const m = state.methods.find((x) => x.key === k);
    const r = d.results[k];
    const card = document.createElement('article');
    card.className = `card result m-${k}`;
    let html = `<header><h3>${esc(m.name)}</h3><span class="group">${esc(m.group)}</span></header>`;
    if (!r.ok) {
      card.innerHTML = html + `<div class="error">${esc(r.error)}</div>`;
      grid.appendChild(card);
      continue;
    }
    const t = r.timings;
    html += `<div class="canvas-wrap"><canvas></canvas></div>
      <div class="stats">
        <div class="stat"><b>${r.words.length}</b><span>vùng chữ</span></div>
        <div class="stat"><b>${fmtMs(t.detect_ms)}</b><span>phát hiện</span></div>
        <div class="stat"><b>${fmtMs(t.recognize_ms)}</b><span>nhận diện</span></div>
        <div class="stat"><b>${fmtMs(t.total_ms)}</b><span>tổng (${esc(d.device)})</span></div>
      </div>`;
    if (r.match) {
      const mt = r.match;
      html += `<div class="match-line">So với nhãn: phát hiện đúng <b>${mt.tp}/${mt.n_gt}</b> từ, đọc đúng hoàn toàn <b>${mt.correct}</b>, phát hiện thừa <b>${mt.fp}</b>.</div>`;
    }
    if (r.notes && r.notes.length) html += `<div class="notes">${r.notes.map(esc).join('<br>')}</div>`;

    const order = readingOrder(r.words);
    const fullText = order.map((i) => r.words[i].text).filter(Boolean).join(' ');
    const anyText = r.words.some((w) => w.text);
    html += `<div class="words"><div class="label"><span>Chữ nhận được (theo thứ tự đọc)</span>
      ${fullText ? '<button class="copy-btn" type="button">Sao chép</button>' : ''}</div><div class="chips">` +
      (!order.length ? '<span class="muted">Không phát hiện vùng chữ nào.</span>'
        : !anyText ? `<span class="muted">${order.length} vùng được phát hiện nhưng chưa đọc được chữ. Rê chuột lên ảnh để xem từng vùng.</span>`
        : order.map((i) => {
        const w = r.words[i];
        const tip = [w.score != null ? `tin cậy ${w.score.toFixed(2)}` : '', w.gt_text ? `nhãn: ${w.gt_text}` : ''].filter(Boolean).join(' · ');
        return `<span class="chip ${w.match || ''} ${w.text ? '' : 'blank'}" data-i="${i}" title="${esc(tip)}">${w.text ? esc(w.text) : '(trống)'}</span>`;
      }).join('')) + '</div></div>';
    card.innerHTML = html;
    grid.appendChild(card);

    const canvas = $('canvas', card);
    draw(canvas, k);
    card.querySelectorAll('.chip').forEach((c) => {
      c.addEventListener('mouseenter', () => { state.hover[k] = +c.dataset.i; draw(canvas, k); });
      c.addEventListener('mouseleave', () => { delete state.hover[k]; draw(canvas, k); });
    });
    const copy = $('.copy-btn', card);
    if (copy) copy.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(fullText); copy.textContent = 'Đã chép'; } catch { copy.textContent = 'Không chép được'; }
      setTimeout(() => (copy.textContent = 'Sao chép'), 1500);
    });
    canvas.addEventListener('mousemove', (e) => hoverCanvas(e, canvas, k, card));
    canvas.addEventListener('mouseleave', () => { delete state.hover[k]; draw(canvas, k); markChip(card, null); });
  }
}

function markChip(card, i) {
  card.querySelectorAll('.chip').forEach((c) => c.classList.toggle('hl', i !== null && +c.dataset.i === i));
}

function hoverCanvas(e, canvas, k, card) {
  const rect = canvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) * (canvas.width / rect.width);
  const y = (e.clientY - rect.top) * (canvas.height / rect.height);
  const ctx = canvas.getContext('2d');
  const words = state.last.results[k].words;
  let hit = null;
  for (let i = words.length - 1; i >= 0; i--) {
    ctx.beginPath(); tracePoly(ctx, words[i].polygon);
    if (ctx.isPointInPath(x, y)) { hit = i; break; }
  }
  if (hit !== (state.hover[k] ?? null)) {
    if (hit === null) delete state.hover[k]; else state.hover[k] = hit;
    draw(canvas, k); markChip(card, hit);
  }
}

function tracePoly(ctx, poly) {
  poly.forEach(([x, y], j) => (j ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
}

function draw(canvas, k) {
  const d = state.last; const img = state.img;
  canvas.width = d.width; canvas.height = d.height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0, d.width, d.height);
  const unit = Math.max(d.width, d.height) / 700;   // độ dày nét/cỡ chữ tỉ lệ với ảnh
  const lw = Math.max(1.5, 2 * unit);
  const showLabels = $('#label-toggle').checked;

  if (d.gt && $('#gt-toggle').checked) {
    ctx.save(); ctx.setLineDash([5 * unit, 4 * unit]); ctx.lineWidth = lw; ctx.strokeStyle = GT_COLOR;
    for (const g of d.gt) {
      if (g.illegible) continue;
      ctx.beginPath(); tracePoly(ctx, g.polygon); ctx.stroke();
    }
    ctx.restore();
  }

  const color = DRAW_COLORS[k];
  const words = d.results[k].words;
  const hi = state.hover[k];
  if (hi !== undefined) { ctx.fillStyle = 'rgba(0,0,0,.45)'; ctx.fillRect(0, 0, d.width, d.height); }
  const fontPx = Math.max(12, Math.round(13 * unit));
  ctx.font = `600 ${fontPx}px "Segoe UI", system-ui, sans-serif`;
  ctx.textBaseline = 'bottom';

  words.forEach((w, i) => {
    const active = hi === i;
    if (hi !== undefined && !active) return;
    ctx.beginPath(); tracePoly(ctx, w.polygon);
    if (active) { ctx.save(); ctx.clip(); ctx.drawImage(img, 0, 0, d.width, d.height); ctx.restore(); ctx.beginPath(); tracePoly(ctx, w.polygon); }
    ctx.lineWidth = active ? lw * 1.8 : lw; ctx.strokeStyle = color; ctx.stroke();
    if ((showLabels || active) && w.text) {
      const xs = w.polygon.map((p) => p[0]); const ys = w.polygon.map((p) => p[1]);
      const x = Math.min(...xs); let y = Math.min(...ys) - 2;
      const tw = ctx.measureText(w.text).width + 8;
      if (y - fontPx - 4 < 0) y = Math.max(...ys) + fontPx + 6;
      ctx.fillStyle = color; ctx.fillRect(x, y - fontPx - 4, tw, fontPx + 6);
      ctx.fillStyle = '#fff'; ctx.fillText(w.text, x + 4, y);
    }
  });
}

['#gt-toggle', '#label-toggle'].forEach((s) => $(s).addEventListener('change', () => {
  document.querySelectorAll('.result').forEach((card) => {
    const k = [...card.classList].find((c) => c.startsWith('m-'))?.slice(2);
    const cv = $('canvas', card);
    if (k && cv) draw(cv, k);
  });
}));

// ---------------- Kết quả đánh giá ----------------
// Hướng tốt: 1 = càng cao càng tốt, -1 = càng thấp càng tốt, 0 = không tô (tốc độ đo trên thiết bị khác nhau).
const METRIC_ROWS = [
  ['Phát hiện chữ', [
    ['detection', 'precision', 'Precision (%)', 1], ['detection', 'recall', 'Recall (%)', 1],
    ['detection', 'f1_score', 'F1-score (%)', 1], ['detection', 'mean_iou', 'IoU trung bình (%)', 1],
    ['detection', 'fps', 'FPS phát hiện', 0]]],
  ['Nhận diện trên vùng từ chuẩn', [
    ['recognition_gt', 'word_accuracy', 'Word Accuracy (%)', 1], ['recognition_gt', 'cer', 'CER (%)', -1],
    ['recognition_gt', 'wer', 'WER (%)', -1], ['recognition_gt', 'latency_per_word_ms', 'Thời gian / từ (ms)', 0]]],
  ['Đầu-cuối', [
    ['end_to_end', 'precision', 'Precision (%)', 1], ['end_to_end', 'recall', 'Recall (%)', 1],
    ['end_to_end', 'f1_score', 'F1-score (%)', 1], ['end_to_end', 'cer', 'CER (%)', -1],
    ['end_to_end', 'wer', 'WER (%)', -1], ['end_to_end', 'fps', 'FPS toàn hệ thống', 0],
    ['end_to_end', 'latency_per_image_ms', 'Độ trễ / ảnh (ms)', 0]]],
];
const CHARTS = [['detection', 'f1_score', 'F1 phát hiện (%)'], ['recognition_gt', 'word_accuracy', 'Word Accuracy nhận diện (%)'], ['end_to_end', 'f1_score', 'F1 đầu-cuối (%)']];
const METRIC_DIRS = { mser_hog_svm: 'MSER_HOG_SVM/v2', dbnet_vietocr: 'DBNet_VietOCR/v3', yolo_vietocr: 'YOLO_VietOCR/v3' };

function deviceLabel(mData) {
  if (!mData) return 'chưa có kết quả';
  const cfg = mData.config || {};
  if (cfg.gpu) return cfg.gpu;
  if (cfg.device) return cfg.device.split(';')[0].trim();
  return '';
}

let metricsLoaded = false;
async function loadMetrics() {
  if (metricsLoaded) return;
  const data = await (await fetch('/api/metrics')).json();
  if (!state.methods.length) await loadMethods();
  const keys = state.methods.map((m) => m.key);
  const name = (k) => state.methods.find((m) => m.key === k).name;
  const val = (k, sec, f) => data[k]?.[sec]?.[f];
  const have = keys.filter((k) => data[k]);

  if (!have.length) {
    $('#metrics-charts').innerHTML = '';
    $('#metrics-table').innerHTML = `<div class="waiting">Chưa có kết quả nào. Kiểm tra các thư mục
      ${keys.map((k) => `<code>Du_an/results/${METRIC_DIRS[k]}/</code>`).join(', ')} rồi tải lại trang.</div>`;
    return;
  }
  metricsLoaded = true;

  $('#metrics-charts').innerHTML = CHARTS.map(([sec, f, title]) => `<div class="chart"><h4>${title}</h4>` +
    keys.map((k) => {
      const v = val(k, sec, f);
      return `<div class="bar-row m-${k}"><span>${esc(name(k))}</span>
        <div class="bar-track">${v != null ? `<div class="bar" style="width:${Math.max(0, Math.min(100, v))}%"></div>` : ''}</div>
        <span class="v ${v == null ? 'na' : ''}">${v != null ? v.toFixed(1) : 'chưa có'}</span></div>`;
    }).join('') + '</div>').join('');

  let html = `<div class="table-wrap"><table><thead><tr><th>Độ đo</th>` +
    keys.map((k) => `<th class="m-${k}"><span class="dot"></span>${esc(name(k))}<br><span class="dir">${esc(deviceLabel(data[k]))}</span></th>`).join('') +
    '</tr></thead><tbody>';
  for (const [title, rows] of METRIC_ROWS) {
    html += `<tr class="section"><td colspan="${keys.length + 1}">${title}</td></tr>`;
    for (const [sec, f, label, dir] of rows) {
      const vals = keys.map((k) => val(k, sec, f));
      const nums = vals.filter((v) => v != null);
      const best = dir && nums.length > 1 ? (dir > 0 ? Math.max(...nums) : Math.min(...nums)) : null;
      html += `<tr><td>${label}</td>` + vals.map((v) =>
        v == null ? '<td class="na">—</td>' : `<td class="${v === best ? 'best' : ''}">${v.toFixed(2)}</td>`).join('') + '</tr>';
    }
  }
  $('#metrics-table').innerHTML = html + '</tbody></table></div>';
}

loadMethods();
loadSamples();
