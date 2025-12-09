const base64Input = document.getElementById('base64Input');
const fileInput = document.getElementById('fileInput');
const baseFileInput = document.getElementById('baseFileInput');
const testBase64Input = document.getElementById('testBase64Input');
const matchBtn = document.getElementById('matchBtn');
const basePreview = document.getElementById('basePreview');
const uploadPreview = document.getElementById('uploadPreview');
const resultsEl = document.getElementById('results');
const statusEl = document.getElementById('status');

const state = {
  base64DataUrl: '',
  uploadDataUrl: '',
};

base64Input.addEventListener('input', () => {
  state.base64DataUrl = normalizeBase64(base64Input.value);
  renderPreview(basePreview, state.base64DataUrl, 'Awaiting base64 input…');
});

testBase64Input.addEventListener('input', () => {
  state.uploadDataUrl = normalizeBase64(testBase64Input.value);
  renderPreview(uploadPreview, state.uploadDataUrl, 'No file selected yet…');
});

baseFileInput.addEventListener('change', event => {
  const file = event.target.files?.[0];
  if (!file) return;
  if (file.size > 5 * 1024 * 1024) {
    alert('Please pick a file under 5MB.');
    baseFileInput.value = '';
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    state.base64DataUrl = reader.result;
    renderPreview(basePreview, state.base64DataUrl, 'Awaiting base64 input…');
  };
  reader.readAsDataURL(file);
});

fileInput.addEventListener('change', event => {
  const file = event.target.files?.[0];
  if (!file) return;
  if (file.size > 5 * 1024 * 1024) {
    alert('Please pick a file under 5MB.');
    fileInput.value = '';
    return;
  }

  const reader = new FileReader();
  reader.onload = () => {
    state.uploadDataUrl = reader.result;
    renderPreview(uploadPreview, state.uploadDataUrl, 'No file selected yet…');
  };
  reader.readAsDataURL(file);
});

matchBtn.addEventListener('click', async () => {
  if (!state.base64DataUrl || !state.uploadDataUrl) {
    alert('Add both images first.');
    return;
  }

  toggleLoading(true);
  setStatus('Matching with providers…');

  try {
    const response = await fetch('/api/match', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        base64Image: state.base64DataUrl,
        uploadedImage: state.uploadDataUrl,
      }),
    });

    if (!response.ok) throw new Error('Request failed');
    const data = await response.json();
    renderResults(data.results || []);
    setStatus('Complete');
    scrollToResults();
  } catch (err) {
    renderResults([]);
    setStatus('Error: ' + (err.message || 'Unable to match'));
  } finally {
    toggleLoading(false);
  }
});

function renderPreview(imgEl, dataUrl, placeholderText) {
  const placeholder = imgEl.nextElementSibling;
  if (dataUrl) {
    imgEl.src = dataUrl;
    imgEl.style.display = 'block';
    if (placeholder) placeholder.style.display = 'none';
  } else {
    imgEl.removeAttribute('src');
    imgEl.style.display = 'none';
    if (placeholder) {
      placeholder.textContent = placeholderText;
      placeholder.style.display = 'block';
    }
  }
}

function renderResults(results) {
  resultsEl.innerHTML = '';
  if (!results.length) {
    resultsEl.innerHTML = '<p class="helper">No results yet.</p>';
    return;
  }

  results.forEach(result => {
    const card = document.createElement('div');
    card.className = 'result-card';

    const top = document.createElement('div');
    top.className = 'result-top';
    top.innerHTML = `<p class="provider">${result.provider}</p><span class="source">${result.source || 'mock'}</span>`;

    const body = document.createElement('div');
    if (result.error) {
      body.innerHTML = `<p class="error">Error: ${result.error}</p>`;
    } else {
      const scoreClass = scoreColorClass(result.match);
      const note = result.note ? `<p class="helper">${result.note}</p>` : '';
      body.innerHTML = `<p class="score ${scoreClass}">${result.match}%</p>${note}`;
    }

    card.appendChild(top);
    card.appendChild(body);
    resultsEl.appendChild(card);
  });
}

function normalizeBase64(input) {
  const value = (input || '').trim();
  if (!value) return '';
  if (value.startsWith('data:')) return value;
  return `data:image/jpeg;base64,${value}`;
}

function toggleLoading(isLoading) {
  matchBtn.disabled = isLoading;
  matchBtn.textContent = isLoading ? 'Matching…' : 'Start matching';
}

function setStatus(text) {
  statusEl.textContent = text;
}

function scrollToResults() {
  const resultsSection = document.getElementById('results');
  if (!resultsSection) return;
  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function scoreColorClass(score) {
  const value = Number(score);
  if (!Number.isFinite(value)) return '';
  if (value >= 80) return 'score-green';
  if (value >= 50) return 'score-blue';
  if (value >= 30) return 'score-yellow';
  return 'score-red';
}
