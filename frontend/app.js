const tabs = document.querySelectorAll(".tab");
const panels = document.querySelectorAll(".panel");
const modelStatus = document.querySelector("#modelStatus");
const xrayForm = document.querySelector("#xrayForm");
const xrayFile = document.querySelector("#xrayFile");
const xrayPreview = document.querySelector("#xrayPreview");
const dropzone = document.querySelector(".dropzone");
const xrayResult = document.querySelector("#xrayResult");
const heartFields = document.querySelector("#heartFields");
const heartForm = document.querySelector("#heartForm");
const heartResult = document.querySelector("#heartResult");
const loadExample = document.querySelector("#loadExample");
const API_BASE_URL = (window.APP_CONFIG?.API_BASE_URL || "").replace(/\/$/, "");

function apiUrl(path) {
  return `${API_BASE_URL}${path}`;
}

const exampleHeartRecord = {
  age: 52,
  sex: 1,
  cp: 0,
  trestbps: 125,
  chol: 212,
  fbs: 0,
  restecg: 1,
  thalach: 168,
  exang: 0,
  oldpeak: 1,
  slope: 2,
  ca: 2,
  thal: 3,
};

tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    tabs.forEach((item) => item.classList.remove("active"));
    panels.forEach((panel) => panel.classList.remove("active"));
    tab.classList.add("active");
    document.querySelector(`#${tab.dataset.panel}`).classList.add("active");
  });
});

async function refreshHealth() {
  try {
    const response = await fetch(apiUrl("/api/health"));
    const data = await response.json();
    const heart = data.models.heart ? "Heart ready" : "Heart untrained";
    const xray = data.models.pneumonia ? "X-ray ready" : "X-ray untrained";
    modelStatus.textContent = `${heart} | ${xray}`;
  } catch {
    modelStatus.textContent = "API unavailable";
  }
}

async function loadHeartFields() {
  const response = await fetch(apiUrl("/api/metadata/heart-fields"));
  const data = await response.json();
  heartFields.innerHTML = data.fields.map(renderField).join("");
}

function renderField(field) {
  if (field.type === "select") {
    const options = field.options
      .map((option) => `<option value="${option.value}">${option.label}</option>`)
      .join("");
    return `<div class="field"><label for="${field.name}">${field.label}</label><select id="${field.name}" name="${field.name}">${options}</select></div>`;
  }

  return `<div class="field"><label for="${field.name}">${field.label}</label><input id="${field.name}" name="${field.name}" type="number" min="${field.min}" max="${field.max}" step="${field.step}" required /></div>`;
}

xrayFile.addEventListener("change", () => {
  const file = xrayFile.files[0];
  if (!file) return;
  xrayPreview.src = URL.createObjectURL(file);
  dropzone.classList.add("has-image");
});

xrayForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = xrayFile.files[0];
  if (!file) {
    renderMessage(xrayResult, "Select an X-ray image first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  renderMessage(xrayResult, "Analyzing X-ray...");

  try {
    const response = await fetch(apiUrl("/api/predict/pneumonia"), { method: "POST", body: formData });
    const data = await parseResponse(response);
    renderPrediction(xrayResult, data, data.probabilities?.pneumonia ?? data.confidence);
  } catch (error) {
    renderMessage(xrayResult, error.message);
  }
});

loadExample.addEventListener("click", () => {
  Object.entries(exampleHeartRecord).forEach(([key, value]) => {
    const input = heartForm.elements[key];
    if (input) input.value = value;
  });
});

heartForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = {};
  new FormData(heartForm).forEach((value, key) => {
    payload[key] = key === "oldpeak" ? Number.parseFloat(value) : Number.parseInt(value, 10);
  });
  renderMessage(heartResult, "Calculating risk...");

  try {
    const response = await fetch(apiUrl("/api/predict/heart"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await parseResponse(response);
    renderPrediction(heartResult, data, data.probability);
  } catch (error) {
    renderMessage(heartResult, error.message);
  }
});

async function parseResponse(response) {
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "Prediction request failed.");
  }
  return data;
}

function renderMessage(target, message) {
  target.className = "result empty";
  target.textContent = message;
}

function renderPrediction(target, data, probability) {
  const percent = Math.round((data.confidence || probability || 0) * 100);
  const riskClass = probability >= 0.75 ? "risk" : probability >= 0.5 ? "watch" : "";
  const features = data.top_features?.length
    ? `<ul class="feature-list">${data.top_features
        .map((item) => `<li><span>${item.feature}</span><strong>${Number(item.importance).toFixed(3)}</strong></li>`)
        .join("")}</ul>`
    : "";

  target.className = `result ${riskClass}`;
  target.innerHTML = `
    <h3>${data.label}</h3>
    <div class="score">
      <div class="score-row"><span>Model confidence</span><strong>${percent}%</strong></div>
      <div class="meter"><span style="width: ${percent}%"></span></div>
    </div>
    <p>${data.interpretation}</p>
    ${features}
  `;
}

refreshHealth();
loadHeartFields().then(() => loadExample.click());
