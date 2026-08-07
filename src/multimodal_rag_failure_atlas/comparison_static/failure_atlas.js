const caseContainer = document.querySelector('#atlas-cases');
const status = document.querySelector('#atlas-status');
const caseCount = document.querySelector('#case-count');
const queryCount = document.querySelector('#query-count');
const filters = {
  index_family: document.querySelector('#filter-index'),
  mechanical_cause: document.querySelector('#filter-cause'),
  severity: document.querySelector('#filter-severity'),
  approximate_grade: document.querySelector('#filter-grade'),
};

function addOptions(select, values, labels = {}) {
  for (const value of values) {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = labels[value] || value;
    select.append(option);
  }
}

function card(caseData) {
  const article = document.createElement('article');
  article.className = 'atlas-card';
  const comparison = caseData;
  article.innerHTML = `
    <header class="atlas-card-header">
      <div><p class="eyebrow">${caseData.index_family}</p><h2>${caseData.query}</h2></div>
      <span class="atlas-badge">${caseData.mechanical_cause || 'unexplained'}</span>
    </header>
    <div class="atlas-pair">
      <figure><img src="${caseData.flat_image_url}" alt="Flat retrieval"><figcaption>Flat reference</figcaption></figure>
      <figure><img src="${caseData.approximate_image_url}" alt="Approximate retrieval"><figcaption>${caseData.index_family} retrieval</figcaption></figure>
    </div>
    <div class="atlas-details">
      <p><strong>VLM grade:</strong> ${comparison.approximate_grade ?? 'not judged'} · <strong>Severity:</strong> ${comparison.severity || 'not judged'}</p>
      <p><strong>Visual cause:</strong> ${comparison.visual_failure_type || 'not judged'}</p>
      <p>${comparison.reason || 'No saved VLM explanation.'}</p>
    </div>`;
  return article;
}

async function loadCases() {
  const params = new URLSearchParams();
  for (const [name, select] of Object.entries(filters)) {
    if (select.value) params.set(name, select.value);
  }
  const response = await fetch(`/api/failure-atlas/cases?${params}`);
  if (!response.ok) throw new Error('Could not load saved failure cases.');
  const payload = await response.json();
  caseContainer.replaceChildren(...payload.cases.map(card));
  caseCount.textContent = String(payload.cases.length);
  status.textContent = payload.cases.length
    ? 'Showing saved VLM-audited failures.'
    : 'No cases match these filters.';
}

async function init() {
  const response = await fetch('/api/failure-atlas/config');
  if (!response.ok) throw new Error('Could not load Failure Atlas configuration.');
  const config = await response.json();
  if (!config.available) {
    status.textContent = 'No saved failure analysis found. Run analyze-index-failures first.';
    return;
  }
  caseCount.textContent = String(config.case_count);
  queryCount.textContent = `${Number(config.query_count).toLocaleString()} captions`;
  addOptions(filters.index_family, config.indexes);
  addOptions(filters.mechanical_cause, config.mechanical_causes);
  addOptions(filters.severity, config.severities);
  addOptions(filters.approximate_grade, config.grades.map(String), {'0': '0 · irrelevant', '1': '1 · close', '2': '2 · highly relevant'});
  await loadCases();
}

for (const select of Object.values(filters)) select.addEventListener('change', loadCases);
init().catch((error) => { status.textContent = error.message; });
