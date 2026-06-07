/* ═══════════════════════════════════════════════
   NewsCluster AI — main.js
   Handles: textarea, sample buttons, API call, result rendering
═══════════════════════════════════════════════ */

const textarea      = document.getElementById('news-input');
const wordCounter   = document.getElementById('word-counter');
const predictBtn    = document.getElementById('predict-btn');
const resultPanel   = document.getElementById('result-panel');
const errorMsg      = document.getElementById('error-msg');
const loadingOverlay = document.getElementById('loading-overlay');

// Category display
const catEmoji      = document.getElementById('cat-emoji');
const catName       = document.getElementById('cat-name');
const catDesc       = document.getElementById('cat-desc');
const catConfidence = document.getElementById('cat-confidence');
const confBars      = document.getElementById('conf-bars');
const kwChips       = document.getElementById('kw-chips');
const statWords     = document.getElementById('stat-words');
const statCluster   = document.getElementById('stat-cluster');
const statConf      = document.getElementById('stat-conf');

// ── Word counter ──────────────────────────────
textarea.addEventListener('input', () => {
  const words = textarea.value.trim().split(/\s+/).filter(Boolean).length;
  wordCounter.textContent = `${words} word${words !== 1 ? 's' : ''}`;
});

// ── Sample buttons ────────────────────────────
document.querySelectorAll('.sample-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const key = btn.dataset.sample;
    if (SAMPLES[key]) {
      textarea.value = SAMPLES[key];
      textarea.dispatchEvent(new Event('input'));
      textarea.focus();
      hideError();
    }
  });
});

// ── Predict button ────────────────────────────
predictBtn.addEventListener('click', runPrediction);
textarea.addEventListener('keydown', e => {
  if (e.ctrlKey && e.key === 'Enter') runPrediction();
});

async function runPrediction() {
  const text = textarea.value.trim();
  hideError();

  if (!text) { showError('Please enter some news text.'); return; }
  if (text.split(/\s+/).length < 5) {
    showError('Please enter at least 5 words for accurate clustering.'); return;
  }

  setLoading(true);

  try {
    const res = await fetch('/predict', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ text }),
    });

    const data = await res.json();

    if (!res.ok) {
      showError(data.error || 'Something went wrong. Please try again.');
      return;
    }

    renderResult(data);

  } catch (err) {
    showError('Network error — is the Flask server running?');
    console.error(err);
  } finally {
    setLoading(false);
  }
}

// ── Render result ─────────────────────────────
function renderResult(d) {
  // Category badge
  catEmoji.textContent      = d.emoji;
  catName.textContent       = d.category;
  catName.style.color       = d.color;
  catDesc.textContent       = d.description;
  catConfidence.textContent = d.top_confidence + '%';

  // Stats
  statWords.textContent   = d.word_count;
  statCluster.textContent = `#${d.cluster_id}`;
  statConf.textContent    = d.top_confidence + '%';

  // Confidence bars
  confBars.innerHTML = '';
  const sorted = Object.entries(d.confidence).sort((a, b) => b[1] - a[1]);
  sorted.forEach(([cat, pct], i) => {
    const isWinner = cat === d.category;
    const row = document.createElement('div');
    row.className = 'conf-row';
    row.innerHTML = `
      <span class="conf-label">${cat}</span>
      <div class="conf-bar-track">
        <div class="conf-bar-fill ${isWinner ? 'is-winner' : ''}"
             style="width:0%" data-target="${pct}"></div>
      </div>
      <span class="conf-val">${pct}%</span>
    `;
    confBars.appendChild(row);
    // Animate after paint
    setTimeout(() => {
      row.querySelector('.conf-bar-fill').style.width = pct + '%';
    }, 50 + i * 60);
  });

  // TF-IDF keyword chips
  kwChips.innerHTML = '';
  d.article_keywords.forEach((kw, i) => {
    const chip = document.createElement('span');
    chip.className = 'kw-chip';
    chip.style.animationDelay = `${i * 40}ms`;
    chip.innerHTML = `${kw.word} <span class="kw-score">${kw.score}</span>`;
    kwChips.appendChild(chip);
  });

  // Show panel
  resultPanel.style.display = 'block';
  resultPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ── Helpers ───────────────────────────────────
function showError(msg) {
  errorMsg.textContent = msg;
  errorMsg.classList.add('visible');
}
function hideError() {
  errorMsg.classList.remove('visible');
}
function setLoading(on) {
  predictBtn.disabled = on;
  loadingOverlay.classList.toggle('active', on);
}
