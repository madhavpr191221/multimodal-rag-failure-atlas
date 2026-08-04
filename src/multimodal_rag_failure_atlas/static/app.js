const form = document.querySelector('#search-form');
const captionInput = document.querySelector('#caption');
const topKSelect = document.querySelector('#top-k');
const searchButton = document.querySelector('#search-button');
const resultsContainer = document.querySelector('#results');
const resultSummary = document.querySelector('#result-summary');
const status = document.querySelector('#status');
const indexMeta = document.querySelector('#index-meta');
const template = document.querySelector('#result-template');
const judgeState = document.querySelector('#judge-state');
const benchmarkStatus = document.querySelector('#benchmark-status');
const benchmarkSummary = document.querySelector('#benchmark-summary');
const benchmarkReportLink = document.querySelector('#benchmark-report-link');
const samplePills = document.querySelectorAll('.pill[data-caption]');

const summaryHigh = document.querySelector('#summary-high');
const summaryMid = document.querySelector('#summary-mid');
const summaryLow = document.querySelector('#summary-low');
const summaryNdcg = document.querySelector('#summary-ndcg');
const summaryJudged = document.querySelector('#summary-judged');
const summaryHighRate = document.querySelector('#summary-high-rate');
const summaryMidRate = document.querySelector('#summary-mid-rate');
const summaryLowRate = document.querySelector('#summary-low-rate');

function setStatus(message = '') {
  status.textContent = message;
  status.classList.toggle('visible', Boolean(message));
}

function formatPercent(value) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '0%';
  }
  return `${Math.round(value * 100)}%`;
}

function semanticLabel(grade, label) {
  if (grade === null || grade === undefined) {
    return 'Not judged';
  }
  return `${grade} · ${label}`;
}

function semanticTone(grade) {
  if (grade === 2) return 'high';
  if (grade === 1) return 'mid';
  if (grade === 0) return 'low';
  return 'none';
}

function setEmptyState(message, detail = '') {
  resultsContainer.replaceChildren();
  const empty = document.createElement('div');
  empty.className = 'empty-state';
  const heading = document.createElement('h3');
  heading.textContent = message;
  const paragraph = document.createElement('p');
  paragraph.textContent = detail;
  empty.append(heading, paragraph);
  resultsContainer.append(empty);
}

function updateSemanticSummary(summary) {
  if (!summary) {
    summaryHigh.textContent = '0';
    summaryMid.textContent = '0';
    summaryLow.textContent = '0';
    summaryNdcg.textContent = '—';
    summaryJudged.textContent = 'Not judged yet';
    summaryHighRate.textContent = '0%';
    summaryMidRate.textContent = '0%';
    summaryLowRate.textContent = '0%';
    return;
  }

  summaryHigh.textContent = summary.highly_relevant ?? 0;
  summaryMid.textContent = summary.semantically_close ?? 0;
  summaryLow.textContent = summary.irrelevant ?? 0;
  summaryNdcg.textContent = summary.ndcg_at_k === null || summary.ndcg_at_k === undefined
    ? '—'
    : summary.ndcg_at_k.toFixed(3);
  summaryJudged.textContent = `${summary.judged_results ?? 0} judged results`;
  summaryHighRate.textContent = formatPercent(summary.highly_relevant_rate);
  summaryMidRate.textContent = formatPercent(summary.semantically_close_rate);
  summaryLowRate.textContent = formatPercent(summary.irrelevant_rate);
}

function updateBenchmarkStatus(payload) {
  if (!payload || !payload.available) {
    benchmarkStatus.textContent = 'No benchmark report found yet. Run `mmra benchmark` first.';
    benchmarkSummary.replaceChildren();
    benchmarkReportLink.classList.add('disabled');
    benchmarkReportLink.setAttribute('aria-disabled', 'true');
    benchmarkReportLink.setAttribute('href', '#');
    return;
  }

  benchmarkStatus.textContent = `Latest report in ${payload.output_directory}`;
  benchmarkReportLink.classList.remove('disabled');
  benchmarkReportLink.removeAttribute('aria-disabled');
  benchmarkReportLink.href = payload.report_url || '/benchmark/report';

  const summary = payload.summary || {};
  const items = [
    ['Queries', summary.query_count ?? 0],
    ['Results', summary.result_count ?? 0],
    ['Judged', summary.judged_result_count ?? 0],
    ['High', summary.highly_relevant ?? 0],
    ['Close', summary.semantically_close ?? 0],
    ['Irrelevant', summary.irrelevant ?? 0],
    ['Mean nDCG', summary.mean_semantic_ndcg_at_k === null || summary.mean_semantic_ndcg_at_k === undefined ? '—' : Number(summary.mean_semantic_ndcg_at_k).toFixed(3)],
  ];

  benchmarkSummary.replaceChildren();
  for (const [label, value] of items) {
    const item = document.createElement('div');
    item.className = 'meta-item';

    const caption = document.createElement('span');
    caption.textContent = label;

    const strong = document.createElement('strong');
    strong.textContent = String(value);

    item.append(caption, strong);
    benchmarkSummary.append(item);
  }
}

function createResultCard(result, index) {
  const card = template.content.firstElementChild.cloneNode(true);
  card.dataset.imageId = String(result.image_id);
  card.style.animationDelay = `${index * 55}ms`;

  const image = card.querySelector('.result-image');
  image.src = result.image_url;
  image.alt = result.primary_caption || `Retrieved image ${result.rank}`;

  card.querySelector('.rank-badge').textContent = `#${result.rank}`;
  card.querySelector('.score-badge').textContent = result.similarity.toFixed(4);

  const semanticBadge = card.querySelector('.semantic-badge');
  semanticBadge.dataset.tone = semanticTone(result.semantic_grade);
  semanticBadge.textContent = semanticLabel(result.semantic_grade, result.semantic_label);

  card.querySelector('.file-name').textContent = result.file_name;
  card.querySelector('.primary-caption').textContent = result.primary_caption || 'No source caption available.';

  const semanticNote = card.querySelector('.semantic-note');
  semanticNote.textContent = result.semantic_reason || '';
  semanticNote.hidden = !semanticNote.textContent;

  card.querySelector('.caption-count').textContent = `(${result.captions.length})`;

  const captionList = card.querySelector('ol');
  captionList.replaceChildren();
  for (const caption of result.captions) {
    const item = document.createElement('li');
    item.textContent = caption;
    captionList.append(item);
  }

  return card;
}

function renderResults(results) {
  if (!results.length) {
    setEmptyState('No results returned', 'The index returned no images for this caption.');
    return;
  }
  resultsContainer.replaceChildren(...results.map((result, index) => createResultCard(result, index)));
}

function applyJudgments(judgedResults) {
  const cards = new Map(
    [...resultsContainer.querySelectorAll('.result-card')].map((card) => [card.dataset.imageId, card])
  );

  for (const result of judgedResults) {
    const card = cards.get(String(result.image_id));
    if (!card) {
      continue;
    }

    const semanticBadge = card.querySelector('.semantic-badge');
    semanticBadge.dataset.tone = semanticTone(result.semantic_grade);
    semanticBadge.textContent = semanticLabel(result.semantic_grade, result.semantic_label);

    const semanticNote = card.querySelector('.semantic-note');
    semanticNote.textContent = result.semantic_reason || '';
    semanticNote.hidden = !semanticNote.textContent;
  }
}

async function loadConfig() {
  const response = await fetch('/api/config');
  if (!response.ok) {
    throw new Error('Could not load index configuration.');
  }

  const config = await response.json();
  topKSelect.replaceChildren();

  for (let value = 1; value <= config.maximum_top_k; value += 1) {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = value;
    option.selected = value === config.default_top_k;
    topKSelect.append(option);
  }

  const modelName = config.model.split('/').at(-1);
  judgeState.textContent = config.judge_enabled
    ? `Semantic scoring enabled · ${config.judge_model || 'default judge'}`
    : 'Semantic scoring disabled';

  indexMeta.replaceChildren();
  const items = [
    ['Images indexed', config.indexed_images],
    ['Model', modelName],
    ['Similarity', 'Cosine'],
    ['Judge', config.judge_enabled ? 'On' : 'Off'],
    ['Seed', config.seed],
  ];

  for (const [label, value] of items) {
    const item = document.createElement('div');
    item.className = 'meta-item';

    const caption = document.createElement('span');
    caption.textContent = label;

    const strong = document.createElement('strong');
    strong.textContent = String(value);

    item.append(caption, strong);
    indexMeta.append(item);
  }

  updateSemanticSummary(null);

  try {
    const benchmarkResponse = await fetch('/api/benchmark/status');
    if (benchmarkResponse.ok) {
      updateBenchmarkStatus(await benchmarkResponse.json());
    } else {
      updateBenchmarkStatus(null);
    }
  } catch (error) {
    updateBenchmarkStatus(null);
  }
}

async function judgeResults(caption, topK) {
  const parameters = new URLSearchParams({ caption, top_k: String(topK) });
  const response = await fetch(`/api/judge?${parameters}`);
  if (!response.ok) {
    throw new Error('Judging failed. Check the server output and try again.');
  }

  const payload = await response.json();
  applyJudgments(payload.results || []);
  updateSemanticSummary(payload.semantic_summary);

  const summary = payload.semantic_summary;
  if (summary) {
    resultSummary.textContent = `${payload.results.length} matches for "${payload.query}" · ${summary.highly_relevant} high, ${summary.semantically_close} close, ${summary.irrelevant} irrelevant`;
  }

  setStatus(payload.judge?.error ? `Judging finished with an error: ${payload.judge.error}` : 'Judging complete.');
}

async function search(event) {
  event.preventDefault();
  const caption = captionInput.value.trim();
  const topK = Number(topKSelect.value);

  if (!caption) {
    return;
  }

  setStatus('Retrieving images...');
  resultsContainer.replaceChildren();
  for (let index = 0; index < topK; index += 1) {
    const skeleton = document.createElement('div');
    skeleton.className = 'skeleton';
    resultsContainer.append(skeleton);
  }

  searchButton.disabled = true;
  searchButton.querySelector('span').textContent = 'Searching...';
  resultSummary.textContent = `Searching for "${caption}"`;

  try {
    const parameters = new URLSearchParams({ caption, top_k: String(topK) });
    const response = await fetch(`/api/search?${parameters}`);
    if (!response.ok) {
      throw new Error('Search failed. Check the server output and try again.');
    }

    const payload = await response.json();
    const results = Array.isArray(payload.results) ? payload.results : [];
    renderResults(results);

    if (results.length === 0) {
      updateSemanticSummary(null);
      resultSummary.textContent = `No images found for "${caption}"`;
      setStatus('No results returned.');
      return;
    }

    resultSummary.textContent = `${results.length} retrieved images for "${payload.query}"`;
    if (payload.judge?.enabled) {
      setStatus('Retrieval complete. Judging results...');
      void judgeResults(payload.query, topK).catch((error) => {
        setStatus(error.message);
      });
    } else {
      updateSemanticSummary(null);
      setStatus('Retrieval complete. Semantic judge is off.');
    }
  } catch (error) {
    setEmptyState('Search unavailable', 'Check the server logs and try again.');
    updateSemanticSummary(null);
    setStatus(error.message);
    resultSummary.textContent = 'Search unavailable';
  } finally {
    searchButton.disabled = false;
    searchButton.querySelector('span').textContent = 'Search index';
  }
}

samplePills.forEach((pill) => {
  pill.addEventListener('click', () => {
    captionInput.value = pill.dataset.caption || '';
    captionInput.focus();
    captionInput.setSelectionRange(captionInput.value.length, captionInput.value.length);
  });
});

form.addEventListener('submit', search);
loadConfig().catch((error) => setStatus(error.message));
