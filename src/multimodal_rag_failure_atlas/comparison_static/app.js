const form = document.querySelector('#search-form');
const captionInput = document.querySelector('#caption');
const topKSelect = document.querySelector('#top-k');
const searchButton = document.querySelector('#search-button');
const comparison = document.querySelector('#comparison');
const status = document.querySelector('#status');
const querySummary = document.querySelector('#query-summary');
const indexTemplate = document.querySelector('#index-template');
const resultTemplate = document.querySelector('#result-template');
const reportLink = document.querySelector('#report-link');
const modeButtons = document.querySelectorAll('.mode-button');
const captionField = document.querySelector('#caption-field');
const imageField = document.querySelector('#image-field');
const imageInput = document.querySelector('#query-image');
const imagePreview = document.querySelector('#image-preview');
const imagePreviewImage = document.querySelector('#query-image-preview');
const clearImageButton = document.querySelector('#clear-image');

let queryMode = 'caption';
let selectedImageFile = null;
let previewUrl = null;

function gradeTone(grade) {
  if (grade === 2) return 'high';
  if (grade === 1) return 'close';
  if (grade === 0) return 'low';
  return 'pending';
}

function resultCard(result, sharedCount) {
  const card = resultTemplate.content.firstElementChild.cloneNode(true);
  const image = card.querySelector('.result-image');
  image.src = result.image_url;
  image.alt = result.primary_caption || `Rank ${result.rank} retrieval`;
  card.querySelector('.rank').textContent = `#${result.rank}`;
  card.querySelector('.similarity').textContent = Number(result.similarity).toFixed(4);

  const grade = card.querySelector('.grade');
  grade.dataset.tone = gradeTone(result.semantic_grade);
  grade.textContent = result.semantic_grade === null || result.semantic_grade === undefined
    ? 'Awaiting judge'
    : `${result.semantic_grade} · ${result.semantic_label}`;

  card.querySelector('.file-name').textContent = sharedCount > 1
    ? `${result.file_name} · shared by ${sharedCount}`
    : result.file_name;
  card.querySelector('.source-caption').textContent = result.primary_caption || 'No source caption available.';

  const reason = card.querySelector('.reason');
  reason.textContent = result.semantic_reason || '';
  reason.hidden = !reason.textContent;

  card.querySelector('.caption-count').textContent = `(${result.captions.length})`;
  const list = card.querySelector('ol');
  for (const caption of result.captions) {
    const item = document.createElement('li');
    item.textContent = caption;
    list.append(item);
  }
  return card;
}

function renderRuns(runs) {
  const imageFrequency = new Map();
  for (const run of runs) {
    for (const result of run.results) {
      imageFrequency.set(result.image_id, (imageFrequency.get(result.image_id) || 0) + 1);
    }
  }

  const columns = runs.map((run) => {
    const column = indexTemplate.content.firstElementChild.cloneNode(true);
    column.querySelector('.index-name').textContent = run.index_family;
    column.querySelector('.latency').textContent = `${Number(run.latency_ms).toFixed(2)} ms`;
    column.querySelector('.storage').textContent = `${Number(run.index.index_size_mib).toFixed(2)} MiB`;
    column.querySelector('.compression').textContent = `${Number(run.index.compression_ratio_vs_flat).toFixed(1)}×`;

    const summary = run.semantic_summary;
    column.querySelector('.relevant-score').textContent = summary
      ? `${summary.highly_relevant}/${run.results.length}`
      : '—';
    column.querySelector('.ndcg').textContent = summary?.ndcg_at_k === null || summary?.ndcg_at_k === undefined
      ? '—'
      : Number(summary.ndcg_at_k).toFixed(3);

    const resultContainer = column.querySelector('.index-results');
    resultContainer.replaceChildren(
      ...run.results.map((result) => resultCard(result, imageFrequency.get(result.image_id) || 1))
    );
    return column;
  });

  comparison.className = 'comparison-grid';
  comparison.replaceChildren(...columns);
}

function renderSkeletons(indexes, topK) {
  comparison.className = 'comparison-grid';
  comparison.replaceChildren(...indexes.map((index) => {
    const column = indexTemplate.content.firstElementChild.cloneNode(true);
    column.querySelector('.index-name').textContent = index.index_family;
    column.querySelector('.latency').textContent = 'Searching';
    column.querySelector('.storage').textContent = `${Number(index.index_size_mib).toFixed(2)} MiB`;
    column.querySelector('.compression').textContent = `${Number(index.compression_ratio_vs_flat).toFixed(1)}×`;
    const container = column.querySelector('.index-results');
    for (let rank = 0; rank < topK; rank += 1) {
      const skeleton = document.createElement('div');
      skeleton.className = 'skeleton';
      container.append(skeleton);
    }
    return column;
  }));
}

async function loadConfig() {
  const response = await fetch('/api/comparison/config');
  if (!response.ok) throw new Error('Could not load saved-index configuration.');
  const config = await response.json();

  for (let value = 1; value <= config.maximum_top_k; value += 1) {
    const option = document.createElement('option');
    option.value = String(value);
    option.textContent = String(value);
    option.selected = value === config.default_top_k;
    topKSelect.append(option);
  }
  document.querySelector('#corpus-size').textContent = `${config.indexed_images.toLocaleString()} images`;
  document.querySelector('#embedding-model').textContent = config.model.split('/').at(-1);
  document.querySelector('#index-count').textContent = String(config.indexes.length);
  document.querySelector('#judge-model').textContent = config.judge_enabled
    ? config.judge_model || 'Enabled'
    : 'Disabled';

  if (config.evaluation_report_available) {
    reportLink.href = config.evaluation_report_url;
    reportLink.classList.remove('disabled');
  }
  return config;
}

async function judgeCaption(caption, topK) {
  const parameters = new URLSearchParams({ caption, top_k: String(topK) });
  const response = await fetch(`/api/comparison/judge?${parameters}`);
  if (!response.ok) throw new Error('VLM judging failed. Check the server output.');
  const payload = await response.json();
  renderRuns(payload.runs);
  const errorCount = payload.judge?.error_count || 0;
  status.textContent = errorCount
    ? `Judging completed with ${errorCount} failed image judgments.`
    : 'Retrieval and VLM judging complete.';
}

async function judgeImage(imageFile, topK) {
  const body = new FormData();
  body.append('image', imageFile);
  const response = await fetch(`/api/comparison/image-judge?top_k=${topK}`, {
    method: 'POST',
    body,
  });
  if (!response.ok) throw new Error('VLM judging failed. Check the server output.');
  const payload = await response.json();
  renderRuns(payload.runs);
  const errorCount = payload.judge?.error_count || 0;
  status.textContent = errorCount
    ? `Judging completed with ${errorCount} failed image judgments.`
    : 'Retrieval and VLM judging complete.';
}

async function search(event) {
  event.preventDefault();
  const caption = captionInput.value.trim();
  const topK = Number(topKSelect.value);
  if (queryMode === 'caption' && !caption) {
    status.textContent = 'Enter a caption first.';
    return;
  }
  if (queryMode === 'image' && !selectedImageFile) {
    status.textContent = 'Choose an image first.';
    return;
  }

  searchButton.disabled = true;
  searchButton.textContent = queryMode === 'image' ? 'Comparing image…' : 'Retrieving…';
  status.textContent = queryMode === 'image'
    ? 'Encoding the image and searching all five indexes…'
    : 'Encoding the caption and searching all five indexes…';
  querySummary.textContent = queryMode === 'image'
    ? `Image query: “${selectedImageFile.name}”`
    : `Query: “${caption}”`;
  renderSkeletons(window.comparisonConfig.indexes, topK);

  try {
    let response;
    if (queryMode === 'image') {
      const body = new FormData();
      body.append('image', selectedImageFile);
      response = await fetch(`/api/comparison/image-search?top_k=${topK}`, {
        method: 'POST',
        body,
      });
    } else {
      const parameters = new URLSearchParams({ caption, top_k: String(topK) });
      response = await fetch(`/api/comparison/search?${parameters}`);
    }
    if (!response.ok) throw new Error('Index comparison failed. Check the server output.');
    const payload = await response.json();
    renderRuns(payload.runs);
    status.textContent = payload.judge?.enabled
      ? 'Retrieval complete. The VLM is judging unique image pairs…'
      : 'Retrieval complete. Add OPENAI_API_KEY to enable VLM judging.';

    if (payload.judge?.enabled) {
      if (queryMode === 'image') {
        await judgeImage(selectedImageFile, topK);
      } else {
        await judgeCaption(payload.query, topK);
      }
    }
  } catch (error) {
    status.textContent = error.message;
  } finally {
    searchButton.disabled = false;
    searchButton.textContent = queryMode === 'image' ? 'Compare image' : 'Compare indexes';
  }
}

function setQueryMode(mode) {
  queryMode = mode;
  modeButtons.forEach((button) => {
    button.classList.toggle('active', button.dataset.mode === mode);
  });
  const imageSelected = mode === 'image';
  captionField.hidden = imageSelected;
  imageField.hidden = !imageSelected;
  searchButton.textContent = imageSelected ? 'Compare image' : 'Compare indexes';
}

function clearImage() {
  selectedImageFile = null;
  imageInput.value = '';
  imagePreview.hidden = true;
  imagePreviewImage.removeAttribute('src');
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
}

modeButtons.forEach((button) => {
  button.addEventListener('click', () => setQueryMode(button.dataset.mode));
});

document.querySelectorAll('[data-caption]').forEach((button) => {
  button.addEventListener('click', () => {
    setQueryMode('caption');
    captionInput.value = button.dataset.caption;
    captionInput.focus();
  });
});

imageInput.addEventListener('change', () => {
  const [file] = imageInput.files;
  selectedImageFile = file || null;
  if (!selectedImageFile) {
    clearImage();
    return;
  }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(selectedImageFile);
  imagePreviewImage.src = previewUrl;
  imagePreview.hidden = false;
});

clearImageButton.addEventListener('click', clearImage);
form.addEventListener('submit', search);

loadConfig()
  .then((config) => { window.comparisonConfig = config; })
  .catch((error) => { status.textContent = error.message; });
