const form = document.querySelector("#search-form");
const captionInput = document.querySelector("#caption");
const topKSelect = document.querySelector("#top-k");
const searchButton = document.querySelector("#search-button");
const resultsContainer = document.querySelector("#results");
const resultSummary = document.querySelector("#result-summary");
const status = document.querySelector("#status");
const indexMeta = document.querySelector("#index-meta");
const template = document.querySelector("#result-template");

function setStatus(message = "") {
  status.textContent = message;
  status.classList.toggle("visible", Boolean(message));
}

function showSkeletons(count) {
  resultsContainer.replaceChildren();
  for (let index = 0; index < count; index += 1) {
    const skeleton = document.createElement("div");
    skeleton.className = "skeleton";
    resultsContainer.append(skeleton);
  }
}

function createResultCard(result, index) {
  const card = template.content.firstElementChild.cloneNode(true);
  card.style.animationDelay = `${index * 55}ms`;

  const image = card.querySelector(".result-image");
  image.src = result.image_url;
  image.alt = result.primary_caption || `Retrieved image ${result.rank}`;

  card.querySelector(".rank-badge").textContent = `#${result.rank}`;
  card.querySelector(".score-badge").textContent = result.similarity.toFixed(4);
  card.querySelector(".file-name").textContent = result.file_name;
  card.querySelector(".primary-caption").textContent = result.primary_caption || "No source caption available.";
  card.querySelector(".caption-count").textContent = `(${result.captions.length})`;

  const captionList = card.querySelector("ol");
  for (const caption of result.captions) {
    const item = document.createElement("li");
    item.textContent = caption;
    captionList.append(item);
  }
  return card;
}

async function loadConfig() {
  const response = await fetch("/api/config");
  if (!response.ok) throw new Error("Could not load index configuration.");
  const config = await response.json();

  for (let value = 1; value <= config.maximum_top_k; value += 1) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    option.selected = value === config.default_top_k;
    topKSelect.append(option);
  }

  const modelName = config.model.split("/").at(-1);
  indexMeta.innerHTML = `
    <span>${config.indexed_images} images indexed</span>
    <span>${modelName}</span>
    <span>Cosine similarity</span>
    <span>Seed ${config.seed}</span>
  `;
}

async function search(event) {
  event.preventDefault();
  const caption = captionInput.value.trim();
  const topK = Number(topKSelect.value);
  if (!caption) return;

  setStatus();
  showSkeletons(topK);
  searchButton.disabled = true;
  searchButton.querySelector("span").textContent = "Searching…";
  resultSummary.textContent = `Searching for “${caption}”`;

  try {
    const parameters = new URLSearchParams({ caption, top_k: String(topK) });
    const response = await fetch(`/api/search?${parameters}`);
    if (!response.ok) throw new Error("Search failed. Check the server output and try again.");
    const payload = await response.json();

    resultsContainer.replaceChildren(
      ...payload.results.map((result, index) => createResultCard(result, index))
    );
    resultSummary.textContent = `${payload.results.length} matches for “${payload.query}”`;
  } catch (error) {
    resultsContainer.replaceChildren();
    setStatus(error.message);
    resultSummary.textContent = "Search unavailable";
  } finally {
    searchButton.disabled = false;
    searchButton.querySelector("span").textContent = "Search index";
  }
}

form.addEventListener("submit", search);

loadConfig().catch((error) => setStatus(error.message));