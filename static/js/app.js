/* Farmacia Universal — Doc Intelligence Pipeline · Frontend App */

const API_BASE = '';   // same origin (served by FastAPI at localhost:5000)

// ── State ──────────────────────────────────────────────────────────────────
const state = {
  selectedFile: null,
  uploading: false,
  history: [],
};

// ── DOM refs ───────────────────────────────────────────────────────────────
const dropZone       = document.getElementById('drop-zone');
const fileInput      = document.getElementById('file-input');
const dropMsg        = document.getElementById('drop-msg');
const fileInfo       = document.getElementById('file-info');
const fileName       = document.getElementById('file-name');
const fileSize       = document.getElementById('file-size');
const uploadBtn      = document.getElementById('upload-btn');
const uploadSpinner  = document.getElementById('upload-spinner');
const fileError      = document.getElementById('file-error');
const historySection = document.getElementById('history-section');
const historyBody    = document.getElementById('history-body');
const emptyHistory   = document.getElementById('empty-history');
const modal          = document.getElementById('modal-backdrop');
const modalTitle     = document.getElementById('modal-title-text');
const modalDate      = document.getElementById('modal-date');
const modalLoading   = document.getElementById('modal-loading');
const modalContent   = document.getElementById('modal-body');
const modalDownload  = document.getElementById('modal-download');
const tabBtns        = document.querySelectorAll('.tab-btn');
let   activeTab      = 'extraccion';
let   currentResult  = null;

// ── Init ───────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadHistory();
  renderHistory();
  bindEvents();
});

// ── Events ─────────────────────────────────────────────────────────────────
function bindEvents() {
  // Drop zone
  dropZone.addEventListener('click', () => fileInput.click());
  dropZone.addEventListener('dragover',  e => { e.preventDefault(); dropZone.classList.add('dragover'); });
  dropZone.addEventListener('dragleave', e => { e.preventDefault(); dropZone.classList.remove('dragover'); });
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    handleFile(e.dataTransfer.files[0]);
  });

  fileInput.addEventListener('change', e => handleFile(e.target.files[0]));
  uploadBtn.addEventListener('click', doUpload);

  // Modal close
  modal.addEventListener('click', e => { if (e.target === modal) closeModal(); });
  document.getElementById('modal-close').addEventListener('click', closeModal);

  // Tabs
  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      activeTab = btn.dataset.tab;
      tabBtns.forEach(b => b.classList.toggle('active', b === btn));
      renderTabContent();
    });
  });
}

// ── File Validation ────────────────────────────────────────────────────────
function handleFile(file) {
  if (!file) return;
  fileError.textContent = '';

  if (file.type !== 'application/pdf' && !file.name.toLowerCase().endsWith('.pdf')) {
    fileError.textContent = 'Solo se aceptan archivos PDF.';
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    fileError.textContent = 'El archivo no puede superar los 10 MB.';
    return;
  }

  state.selectedFile = file;
  dropZone.classList.add('has-file');
  dropMsg.style.display  = 'none';
  fileInfo.style.display = 'flex';
  fileName.textContent   = file.name;
  fileSize.textContent   = (file.size / 1048576).toFixed(2) + ' MB';
  uploadBtn.disabled     = false;
}

// ── Upload ─────────────────────────────────────────────────────────────────
async function doUpload() {
  if (!state.selectedFile || state.uploading) return;

  state.uploading = true;
  uploadBtn.disabled = true;
  uploadSpinner.style.display = 'flex';
  fileError.textContent = '';

  const formData = new FormData();
  formData.append('file', state.selectedFile);

  try {
    const res = await fetch(`${API_BASE}/agentes/analizar`, {
      method: 'POST',
      body: formData,
    });

    const data = await res.json();

    if (!res.ok || data.status === 'error') {
      throw new Error(data.message || `Error HTTP ${res.status}`);
    }

    // Save to history
    const record = {
      id:       Date.now(),
      filename: state.selectedFile.name,
      date:     new Date().toISOString(),
      status:   'success',
      result:   data,
    };
    state.history.unshift(record);
    saveHistory();
    renderHistory();

    // Open modal with result
    openModal(record);

    // Reset UI
    resetDropZone();

  } catch (err) {
    fileError.textContent = 'Error: ' + err.message;
    const record = {
      id:       Date.now(),
      filename: state.selectedFile.name,
      date:     new Date().toISOString(),
      status:   'error',
      error:    err.message,
      result:   null,
    };
    state.history.unshift(record);
    saveHistory();
    renderHistory();
  } finally {
    state.uploading = false;
    uploadBtn.disabled  = !state.selectedFile;
    uploadSpinner.style.display = 'none';
  }
}

function resetDropZone() {
  state.selectedFile = null;
  fileInput.value    = '';
  dropZone.classList.remove('has-file', 'dragover');
  dropMsg.style.display  = '';
  fileInfo.style.display = 'none';
  uploadBtn.disabled = true;
}

// ── History ────────────────────────────────────────────────────────────────
function loadHistory() {
  try {
    state.history = JSON.parse(localStorage.getItem('dv_analysis_history') || '[]');
  } catch { state.history = []; }
}

function saveHistory() {
  // Keep last 50 records
  state.history = state.history.slice(0, 50);
  try { localStorage.setItem('dv_analysis_history', JSON.stringify(state.history)); } catch {}
}

function renderHistory() {
  if (state.history.length === 0) {
    emptyHistory.style.display = '';
    historyBody.innerHTML = '';
    return;
  }
  emptyHistory.style.display = 'none';

  historyBody.innerHTML = state.history.map(rec => `
    <tr>
      <td>
        <div style="display:flex;align-items:center;gap:8px;">
          <svg width="16" height="16" fill="none" stroke="#ef4444" stroke-width="2" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"/>
          </svg>
          <span style="font-weight:600;color:#0f172a;font-size:13px;">${escHtml(rec.filename)}</span>
        </div>
      </td>
      <td style="color:#64748b;font-size:12px;">${new Date(rec.date).toLocaleString('es-PE')}</td>
      <td><span class="badge badge-${rec.status === 'success' ? 'success' : 'error'}">${rec.status === 'success' ? 'Completado' : 'Error'}</span></td>
      <td style="text-align:right;">
        ${rec.status === 'success' ? `
          <button onclick="openModalById(${rec.id})" class="btn-secondary" style="margin-right:6px;">
            <svg width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/><path stroke-linecap="round" stroke-linejoin="round" d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z"/></svg>
            Ver
          </button>
          <button onclick="downloadResult(${rec.id})" class="btn-secondary">
            <svg width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4"/></svg>
            JSON
          </button>
        ` : `<span style="font-size:12px;color:#ef4444;">${escHtml(rec.error || 'Error desconocido').substring(0, 60)}</span>`}
      </td>
    </tr>
  `).join('');
}

// ── Modal ──────────────────────────────────────────────────────────────────
function openModalById(id) {
  const rec = state.history.find(r => r.id === id);
  if (rec) openModal(rec);
}

function openModal(rec) {
  currentResult = rec;
  modalTitle.textContent = rec.filename;
  modalDate.textContent  = new Date(rec.date).toLocaleString('es-PE');
  modal.classList.add('open');

  // Reset to first tab
  activeTab = 'extraccion';
  tabBtns.forEach(b => b.classList.toggle('active', b.dataset.tab === 'extraccion'));

  renderTabContent();
}

function closeModal() {
  modal.classList.remove('open');
  currentResult = null;
}

function renderTabContent() {
  if (!currentResult?.result) {
    modalContent.innerHTML = '<p style="color:#64748b;font-size:14px;">Sin datos disponibles.</p>';
    return;
  }

  const agentes = currentResult.result.agentes || currentResult.result;

  if (activeTab === 'extraccion') {
    const ext = agentes.extraccion || {};
    const meds = ext.medicamentos || [];

    let html = '';

    if (meds.length > 0) {
      html += `
        <h4 style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:#64748b;margin:0 0 12px;">Medicamentos encontrados</h4>
        <div style="overflow-x:auto;border-radius:12px;border:1px solid #e2e8f0;margin-bottom:20px;">
          <table class="data-table">
            <thead><tr>
              <th>Medicamento</th><th style="text-align:right;">Cant.</th>
              <th style="text-align:right;">Precio Unit.</th><th style="text-align:right;">Subtotal</th>
            </tr></thead>
            <tbody>
              ${meds.map(m => `<tr>
                <td style="font-weight:600;">${escHtml(m.nombre || m.name || '—')}</td>
                <td style="text-align:right;">${m.cantidad ?? m.qty ?? '—'}</td>
                <td style="text-align:right;">${m.precio_unitario != null ? 'S/ ' + parseFloat(m.precio_unitario).toFixed(2) : '—'}</td>
                <td style="text-align:right;font-weight:700;">${m.subtotal != null ? 'S/ ' + parseFloat(m.subtotal).toFixed(2) : '—'}</td>
              </tr>`).join('')}
            </tbody>
          </table>
        </div>`;
    }

    const subtotal = ext.subtotal_sin_igv ?? ext.subtotal ?? 0;
    const igv      = ext.igv   ?? 0;
    const total    = ext.total ?? 0;

    html += `
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:16px;">
        ${[['Subtotal', subtotal], ['IGV (18%)', igv], ['Total', total]].map(([k, v]) => `
          <div style="background:#f8fafc;border-radius:12px;padding:14px;text-align:center;border:1px solid #e2e8f0;">
            <p style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748b;margin:0 0 6px;">${k}</p>
            <p style="font-weight:800;font-size:16px;color:#0f172a;margin:0;">S/ ${parseFloat(v).toFixed(2)}</p>
          </div>`).join('')}
      </div>`;

    if (ext.cliente || ext.numero_boleta) {
      html += `<div style="display:flex;gap:12px;">`;
      if (ext.cliente) html += `<div style="flex:1;background:#f0fdf4;border-radius:12px;padding:12px;"><p style="font-size:11px;color:#64748b;font-weight:700;margin:0 0 4px;">Cliente</p><p style="font-weight:700;color:#0f172a;margin:0;">${escHtml(ext.cliente)}</p></div>`;
      if (ext.numero_boleta) html += `<div style="flex:1;background:#eff6ff;border-radius:12px;padding:12px;"><p style="font-size:11px;color:#64748b;font-weight:700;margin:0 0 4px;">N° Boleta</p><p style="font-weight:700;color:#0f172a;margin:0;">${escHtml(ext.numero_boleta)}</p></div>`;
      html += `</div>`;
    }

    modalContent.innerHTML = html || '<p style="color:#64748b;font-size:14px;">Sin datos de extracción.</p>';

  } else if (activeTab === 'analisis') {
    const an = agentes.analisis || {};
    let html = '';

    if (an.resumen) {
      html += `<div style="background:#f8fafc;border-radius:12px;padding:16px;margin-bottom:16px;">
        <p style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748b;margin:0 0 8px;">Resumen</p>
        <p style="font-size:14px;line-height:1.7;color:#0f172a;margin:0;">${escHtml(an.resumen)}</p>
      </div>`;
    }

    const arrayField = (label, val) => {
      if (!val) return '';
      const items = Array.isArray(val) ? val : [val];
      return `<div style="margin-bottom:16px;">
        <p style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748b;margin:0 0 10px;">${label}</p>
        <div style="display:flex;flex-wrap:wrap;gap:8px;">
          ${items.map(i => `<span style="background:#eff6ff;color:#1e40af;font-size:12px;font-weight:600;padding:5px 12px;border-radius:99px;">${escHtml(String(i))}</span>`).join('')}
        </div>
      </div>`;
    };

    html += arrayField('Patrones frecuentes', an.patrones_frecuentes);
    html += arrayField('Combos frecuentes',   an.combos_frecuentes);

    if (!an.resumen && !an.patrones_frecuentes) {
      html = `<pre style="background:#f8fafc;border-radius:12px;padding:16px;font-size:12px;overflow:auto;max-height:260px;">${escHtml(JSON.stringify(an, null, 2))}</pre>`;
    }

    modalContent.innerHTML = html || '<p style="color:#64748b;font-size:14px;">Sin datos de análisis.</p>';

  } else if (activeTab === 'insights') {
    const ins = agentes.insights || {};
    let html = '';

    const recs = ins.recomendaciones;
    if (recs) {
      const arr = Array.isArray(recs) ? recs : [recs];
      html += `<div style="margin-bottom:16px;">
        <p style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748b;margin:0 0 12px;">Recomendaciones</p>
        <div style="display:flex;flex-direction:column;gap:10px;">
          ${arr.map((r, i) => `
            <div style="display:flex;gap:12px;background:#f8fafc;border-radius:12px;padding:14px;border:1px solid #e2e8f0;">
              <div style="width:24px;height:24px;background:#10B981;border-radius:50%;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:1px;">
                <span style="color:#fff;font-size:11px;font-weight:800;">${i+1}</span>
              </div>
              <p style="font-size:14px;line-height:1.6;color:#0f172a;margin:0;">${escHtml(typeof r === 'string' ? r : JSON.stringify(r))}</p>
            </div>`).join('')}
        </div>
      </div>`;
    }

    const ops = ins.oportunidades;
    if (ops) {
      const arr = Array.isArray(ops) ? ops : [ops];
      html += `<div>
        <p style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748b;margin:0 0 10px;">Oportunidades de negocio</p>
        <ul style="list-style:none;padding:0;margin:0;display:flex;flex-direction:column;gap:8px;">
          ${arr.map(o => `<li style="display:flex;gap:10px;font-size:14px;color:#0f172a;"><span style="color:#10B981;flex-shrink:0;">✓</span>${escHtml(typeof o === 'string' ? o : JSON.stringify(o))}</li>`).join('')}
        </ul>
      </div>`;
    }

    if (!recs && !ops) {
      html = `<pre style="background:#f8fafc;border-radius:12px;padding:16px;font-size:12px;overflow:auto;max-height:260px;">${escHtml(JSON.stringify(ins, null, 2))}</pre>`;
    }

    modalContent.innerHTML = html || '<p style="color:#64748b;font-size:14px;">Sin datos de insights.</p>';
  }
}

// ── Download ───────────────────────────────────────────────────────────────
function downloadResult(id) {
  const rec = state.history.find(r => r.id === id);
  if (!rec?.result) return;

  const blob = new Blob([JSON.stringify(rec.result, null, 2)], { type: 'application/json' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href     = url;
  a.download = `analisis_${rec.filename.replace('.pdf', '')}_${rec.id}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

// ── Utils ──────────────────────────────────────────────────────────────────
function escHtml(str) {
  return String(str)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
