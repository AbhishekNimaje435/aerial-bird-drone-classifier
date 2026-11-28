const MODEL_URL = "model/model.json";
const IMG_SIZE = 224;

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");
const resultBox = document.getElementById("result");
const statusEl = document.getElementById("modelStatus");

let model = null;

async function loadModel() {
  try {
    model = await tf.loadLayersModel(MODEL_URL);
    statusEl.textContent = "Model ready ✓";
    statusEl.classList.add("ready");
  } catch (err) {
    statusEl.textContent = "Model load nahi hua. Console check karo.";
    console.error(err);
  }
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  preview.onload = () => classify(preview);
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
}

function classify(imgEl) {
  if (!model) {
    resultBox.innerHTML = '<p class="placeholder">Model abhi load ho raha hai, thodi der baad try karo.</p>';
    return;
  }
  resultBox.innerHTML = '<p class="loading">Analyzing image...</p>';

  // Model includes its own rescaling layer, so pass raw 0-255 pixels
  const probDrone = tf.tidy(() => {
    const input = tf.browser
      .fromPixels(imgEl)
      .resizeBilinear([IMG_SIZE, IMG_SIZE])
      .toFloat()
      .expandDims(0);
    return model.predict(input).dataSync()[0];
  });

  const isDrone = probDrone > 0.5;
  const label = isDrone ? "DRONE" : "BIRD";
  const confidence = isDrone ? probDrone : 1 - probDrone;
  const pBird = (1 - probDrone) * 100;
  const pDrone = probDrone * 100;

  resultBox.className = `card result-card ${isDrone ? "result-drone" : "result-bird"}`;
  resultBox.innerHTML = `
    <span class="badge ${isDrone ? "badge-drone" : "badge-bird"}">${label}</span>
    <div class="conf-label">Confidence</div>
    <div class="conf-value">${confidence.toFixed(2)}%</div>
    <div class="bar">
      <div class="bar-head"><span>🐦 Bird</span><span>${pBird.toFixed(2)}%</span></div>
      <div class="bar-track"><div class="bar-fill fill-bird" style="width:${pBird}%"></div></div>
    </div>
    <div class="bar">
      <div class="bar-head"><span>🛸 Drone</span><span>${pDrone.toFixed(2)}%</span></div>
      <div class="bar-track"><div class="bar-fill fill-drone" style="width:${pDrone}%"></div></div>
    </div>
  `;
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

loadModel();