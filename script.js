// script.js (sağlam sürüm)
let globalData = [];

document.addEventListener('DOMContentLoaded', () => {
  // Eleman referansları
  const el = {
    factorsSection: document.getElementById('Factors'),
    nextStep: document.getElementById('nextStep'),
    backToFactors: document.getElementById('backToFactors'),
    factorSelection: document.getElementById('factorSelection'),
    riskCalculation: document.getElementById('riskCalculation'),
    currentStates: document.getElementById('currentStates'),
    calculateRisk: document.getElementById('calculateRisk'),
    result: document.getElementById('result'),
    downloadExcel: document.getElementById('downloadExcel'),
  };

  // Savunmacı kontrol: ID’ler yoksa uyar ve çık
  for (const [k, v] of Object.entries(el)) {
    if (!v) {
      console.error(`DOM element not found: ${k}`);
    }
  }

  // Veriyi çek
  fetch('http://localhost:3000/api/data')
    .then(r => r.json())
    .then(data => {
      globalData = Array.isArray(data) ? data : [];
      displayKinds(globalData, el.factorsSection);
    })
    .catch(err => {
      console.error('Error fetching data:', err);
    });

  // Eventler
  el.nextStep?.addEventListener('click', () => {
    const selectedPairs = Array.from(
      document.querySelectorAll('input[type="checkbox"][data-kind][data-factor]:checked')
    ).map(cb => ({ kind: cb.dataset.kind, factor: cb.dataset.factor }));

    if (selectedPairs.length === 0) {
      alert('Lütfen en az bir faktör seçiniz.');
      return;
    }
    displayCurrentStates(selectedPairs, el);
  });

  el.backToFactors?.addEventListener('click', () => {
    el.factorSelection.style.display = 'block';
    el.riskCalculation.style.display = 'none';
    el.currentStates.innerHTML = '';
    el.result.innerHTML = '';
    el.downloadExcel.style.display = 'none';
  });

  el.calculateRisk?.addEventListener('click', () => {
    const selects = Array.from(el.currentStates.querySelectorAll('select[data-kind][data-factor]'));
    const selectedEntries = selects.map(s => {
      const kind = s.dataset.kind;
      const factor = s.dataset.factor;
      const current = s.value;
      return globalData.find(it => it.kind === kind && it.factor === factor && it.current === current);
    }).filter(Boolean);

    if (selectedEntries.length === 0) {
      alert('Seçim bulunamadı.');
      return;
    }
    displayRiskResults(selectedEntries, el.result);
    displayDownloadButton(selectedEntries, el.downloadExcel);
  });
});

// --- UI yardımcıları ---

function displayKinds(data, container) {
  container.innerHTML = '';
  const seenKind = new Set();
  const seenKindFactor = new Set();

  data.forEach(item => {
    // KIND
    if (!seenKind.has(item.kind)) {
      seenKind.add(item.kind);
      const kindDiv = document.createElement('div');
      kindDiv.className = 'kind-block';

      const h3 = document.createElement('h3');
      h3.textContent = item.kind;

      kindDiv.appendChild(h3);
      container.appendChild(kindDiv);
    }

    // FACTOR (kind+factor tekilliği)
    const kfKey = `${item.kind}::${item.factor}`;
    if (!seenKindFactor.has(kfKey)) {
      seenKindFactor.add(kfKey);

      // Son eklenen kind-block'u bul (aynı kind için)
      // Basitçe container içindeki son kind başlığını kullanıyoruz
      const kindBlocks = container.querySelectorAll('.kind-block');
      const kindBlock = kindBlocks[kindBlocks.length - 1];

      const div = document.createElement('div');
      div.className = 'factor';

      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.dataset.kind = item.kind;
      cb.dataset.factor = item.factor;
      cb.id = `chk-${hashId(item.kind + '::' + item.factor)}`;

      const label = document.createElement('label');
      label.setAttribute('for', cb.id);
      label.textContent = item.factor;

      div.appendChild(cb);
      div.appendChild(label);
      kindBlock.appendChild(div);
    }
  });
}

function displayCurrentStates(selectedPairs, el) {
  el.currentStates.innerHTML = '';

  selectedPairs.forEach(({ kind, factor }, idx) => {
    const wrap = document.createElement('div');
    wrap.classList.add('factor');

    const selId = `sel-${hashId(kind + '::' + factor)}-${idx}`;

    wrap.innerHTML = `
      <h3>${factor} <small>(${kind})</small></h3>
      <label for="${selId}">Mevcut durum:</label>
      <select id="${selId}" data-kind="${escapeHtml(kind)}" data-factor="${escapeHtml(factor)}">
        ${generateOptions(kind, factor)}
      </select>
    `;
    el.currentStates.appendChild(wrap);
  });

  el.factorSelection.style.display = 'block'; // mevcutta zaten görünüyorsa sorun etmez
  el.factorSelection.style.display = 'none';
  el.riskCalculation.style.display = 'block';
}

function generateOptions(kind, factor) {
  const filtered = globalData.filter(it => it.kind === kind && it.factor === factor);
  if (filtered.length === 0) return `<option value="" disabled>(Kayıt yok)</option>`;
  return filtered.map(it => `<option value="${escapeHtml(it.current)}">${escapeHtml(it.current)}</option>`).join('');
}

function displayRiskResults(results, resultDiv) {
  resultDiv.innerHTML = '';

  results.forEach(item => {
    // riskscore / riskClass yoksa güvenli fallback
    const sev = Number(item.severity ?? 0);
    const pos = Number(item.possibility ?? 0);
    const score = item.riskscore != null ? item.riskscore : (sev && pos ? sev * pos : '');
    const riskClass = item.riskClass != null ? item.riskClass : '';

    const html = `
      <div class="risk-item">
        <h3>${escapeHtml(item.factor)} <small>(${escapeHtml(item.kind)})</small></h3>
        <p>Mevcut durum: ${escapeHtml(item.current ?? '')}</p>
        <p>Risk Şiddeti: ${escapeHtml(String(item.severity ?? ''))}</p>
        <p>Risk Olasılığı: ${escapeHtml(String(item.possibility ?? ''))}</p>
        <p>Risk Skoru: ${escapeHtml(String(score))}</p>
        <p>Risk Sınıfı: ${escapeHtml(String(riskClass))}</p>
        <p>Risk Kaynağı: ${escapeHtml(item.risk ?? '')}</p>
        <p>Öneri: ${escapeHtml(item.suggestion ?? '')}</p>
      </div>
    `;
    resultDiv.insertAdjacentHTML('beforeend', html);
  });
}

function displayDownloadButton(results, btn) {
  btn.style.display = results.length > 0 ? 'block' : 'none';
}

// --- yardımcılar ---
function hashId(s) {
  // basit bir hash / benzersiz id üretimi
  let h = 0;
  for (let i = 0; i < s.length; i++) {
    h = ((h << 5) - h) + s.charCodeAt(i);
    h |= 0;
  }
  return Math.abs(h).toString(36);
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, s => ({
    '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
  }[s]));
}
