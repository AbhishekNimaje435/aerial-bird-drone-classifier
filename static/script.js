const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");
const resultBox = document.getElementById("result");
const statusEl = document.getElementById("modelStatus");

async function checkServer() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error("not ok");
    statusEl.textContent = "Model ready ✓";
    statusEl.classList.add("ready");
  } catch {
    statusEl.textContent = "Could not connect to the server";
  }
}

function render(d) {
  const isDrone = d.label === "DRONE";
  resultBox.className = `card result-card ${isDrone ? "result-drone" : "result-bird"}`;
  resultBox.innerHTML = `
    <span class="badge ${isDrone ? "badge-drone" : "badge-bird"}">${d.label}</span>
    <div class="conf-label">Confidence</div>
    <div class="conf-value">${d.confidence.toFixed(2)}%</div>
    <div class="bar">
      <div class="bar-head"><span>🐦 Bird</span><span>${d.prob_bird.toFixed(2)}%</span></div>
      <div class="bar-track"><div class="bar-fill fill-bird" style="width:${d.prob_bird}%"></div></div>
    </div>
    <div class="bar">
      <div class="bar-head"><span>🛸 Drone</span><span>${d.prob_drone.toFixed(2)}%</span></div>
      <div class="bar-track"><div class="bar-fill fill-drone" style="width:${d.prob_drone}%"></div></div>
    </div>`;
}

async function classify(file) {
  resultBox.className = "card result-card";
  resultBox.innerHTML = '<p class="loading">Analyzing image...</p>';

  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction failed");
    render(data);
  } catch (err) {
    resultBox.innerHTML = `<p class="placeholder">Error: ${err.message}</p>`;
  }
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  classify(file);
}

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add("over");
  })
);
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove("over");
  })
);
dropzone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));

checkServer();
