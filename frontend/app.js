document.addEventListener("DOMContentLoaded", () => {
  document.body.classList.add("ready");

  const form = document.getElementById("predict-form");
  const predictBtn = document.getElementById("predict-btn");

  const loaderWrap = document.getElementById("loader-wrap");
  const resultStack = document.getElementById("result-stack");
  const resultCaption = document.getElementById("result-caption");
  const resultFooter = document.getElementById("result-footer");

  const soilChipList = document.getElementById("soil-chip-list");
  const cropsChipList = document.getElementById("crops-chip-list");
  const fertilizersChipList = document.getElementById("fertilizers-chip-list");

  const toast = document.getElementById("toast");

  const numericIds = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "moisture",
    "pH",
    "rainfall"
  ];

  const imageInput = document.getElementById("image");
  const predictUrl = buildPredictUrl(window.AGROSENSE_API_BASE);

  createParticles(32);

  predictBtn.addEventListener("click", (event) => {
    createRipple(event, predictBtn);
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();

    if (!validateForm(numericIds, imageInput, form)) {
      showToast("Please upload image and fill all values correctly.", toast);
      return;
    }

    const payload = buildFormData(numericIds, imageInput);
    setLoading(true, predictBtn, loaderWrap, resultStack, resultCaption);

    try {
      const data = await fetchPrediction(payload, predictUrl);
      renderPrediction(
        data,
        soilChipList,
        cropsChipList,
        fertilizersChipList,
        resultCaption,
        resultFooter,
        resultStack
      );
      storePredictionHistory(data);
    } catch (error) {
      console.error(error);

      const message =
        error.name === "AbortError" || /timed out/i.test(error.message)
          ? "Prediction timed out. Please retry."
          : "Prediction failed. Check backend and input values.";

      showToast(message, toast);
      resultCaption.textContent = "Prediction failed. Please try again.";
      resultFooter.textContent = "";
    } finally {
      setLoading(false, predictBtn, loaderWrap, resultStack, resultCaption);
    }
  });
});

function buildFormData(numericIds, imageInput) {
  const formData = new FormData();
  const imageFile = imageInput.files && imageInput.files[0];

  if (imageFile) {
    formData.append("image", imageFile);
  }

  numericIds.forEach((id) => {
    formData.append(id, document.getElementById(id).value.trim());
  });

  return formData;
}

async function fetchPrediction(payload, predictUrl) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 20000);

  try {
    const response = await fetch(predictUrl, {
      method: "POST",
      body: payload,
      signal: controller.signal
    });

    if (!response.ok) {
      const errText = await response.text();
      throw new Error(`Server error ${response.status}: ${errText}`);
    }

    return response.json();
  } finally {
    clearTimeout(timeout);
  }
}

function renderPrediction(
  data,
  soilChipList,
  cropsChipList,
  fertilizersChipList,
  resultCaption,
  resultFooter,
  resultStack
) {
  const soilType = String(data.soil_type || "").trim();
  const crops = normalizeList(data.recommended_crops);
  const fertilizers = normalizeList(data.recommended_fertilizers || data.predictions);

  renderChipList(soilChipList, soilType ? [soilType] : [], "/soil-info");
  renderChipList(cropsChipList, crops, "/crop-info");
  renderChipList(fertilizersChipList, fertilizers, "/fertilizer-info");

  resultCaption.textContent = "Soil, crop, and fertilizer predictions are ready.";
  resultFooter.textContent = "Click any chip to view details.";
  resultStack.classList.remove("hidden");
}

function renderChipList(container, items, infoPath) {
  container.innerHTML = "";

  if (!items || !items.length) {
    const pill = document.createElement("span");
    pill.className = "status-pill";
    pill.textContent = "Not available";
    container.appendChild(pill);
    return;
  }

  items.forEach((item) => {
    const value = String(item).trim();
    if (!value) {
      return;
    }

    const link = document.createElement("a");
    link.className = "info-link";
    link.href = `${infoPath}?name=${encodeURIComponent(value)}`;
    link.textContent = value;
    container.appendChild(link);
  });
}

function validateForm(numericIds, imageInput, form) {
  let valid = true;

  const imageWrapper = imageInput.closest(".field");
  const imageError = imageWrapper.querySelector(".error");
  imageWrapper.classList.remove("invalid");
  imageError.textContent = "";

  if (!imageInput.files || !imageInput.files.length) {
    imageWrapper.classList.add("invalid");
    imageError.textContent = "Soil image is required";
    valid = false;
  }

  numericIds.forEach((id) => {
    const input = document.getElementById(id);
    const wrapper = input.closest(".field");
    const errorEl = wrapper.querySelector(".error");

    wrapper.classList.remove("invalid");
    errorEl.textContent = "";

    const raw = input.value.trim();
    const value = Number(raw);
    const min = input.min ? Number(input.min) : -Infinity;
    const max = input.max ? Number(input.max) : Infinity;

    if (raw === "") {
      wrapper.classList.add("invalid");
      errorEl.textContent = "Required";
      valid = false;
      return;
    }

    if (Number.isNaN(value)) {
      wrapper.classList.add("invalid");
      errorEl.textContent = "Invalid number";
      valid = false;
      return;
    }

    if (value < min || value > max) {
      wrapper.classList.add("invalid");
      errorEl.textContent = `Range ${min} - ${max}`;
      valid = false;
    }
  });

  if (!valid) {
    const firstInvalid = form.querySelector(".invalid input, .invalid select");
    if (firstInvalid) {
      firstInvalid.focus();
    }
  }

  return valid;
}

function setLoading(state, predictBtn, loaderWrap, resultStack, resultCaption) {
  predictBtn.disabled = state;
  predictBtn.classList.toggle("loading", state);

  if (state) {
    loaderWrap.classList.remove("hidden");
    resultStack.classList.add("hidden");
    resultCaption.textContent = "Running full prediction pipeline...";
    return;
  }

  loaderWrap.classList.add("hidden");
}

function storePredictionHistory(data) {
  const history = JSON.parse(localStorage.getItem("agro_history") || "[]");

  history.unshift({
    time: Date.now(),
    soil_type: String(data.soil_type || ""),
    recommended_crops: normalizeList(data.recommended_crops),
    recommended_fertilizers: normalizeList(data.recommended_fertilizers || data.predictions)
  });

  history.splice(5);
  localStorage.setItem("agro_history", JSON.stringify(history));
}

function normalizeList(value) {
  if (Array.isArray(value)) {
    return value.map((item) => String(item).trim()).filter(Boolean);
  }

  return String(value || "")
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

function showToast(message, toastEl) {
  toastEl.textContent = message;
  toastEl.classList.add("show");

  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => {
    toastEl.classList.remove("show");
  }, 3000);
}

function createRipple(event, button) {
  const circle = document.createElement("span");
  const diameter = Math.max(button.clientWidth, button.clientHeight);
  const radius = diameter / 2;

  circle.style.width = circle.style.height = `${diameter}px`;

  const rect = button.getBoundingClientRect();
  circle.style.left = `${event.clientX - rect.left - radius}px`;
  circle.style.top = `${event.clientY - rect.top - radius}px`;

  circle.classList.add("ripple");

  const existingRipple = button.getElementsByClassName("ripple")[0];
  if (existingRipple) {
    existingRipple.remove();
  }

  button.appendChild(circle);
}

function buildPredictUrl(apiBase) {
  if (!apiBase) {
    return "/predict";
  }

  const normalizedBase = String(apiBase).trim().replace(/\/+$/, "");
  return `${normalizedBase}/predict`;
}

function createParticles(count) {
  const layer = document.getElementById("particle-layer");
  if (!layer) {
    return;
  }

  for (let i = 0; i < count; i++) {
    const particle = document.createElement("span");
    particle.className = "particle";

    const left = Math.random() * 100;
    const size = 4 + Math.random() * 6;
    const duration = 8 + Math.random() * 8;
    const delay = Math.random() * 6;
    const travel = 140 + Math.random() * 200;
    const drift = -40 + Math.random() * 80;

    particle.style.left = `${left}%`;
    particle.style.bottom = `${-20 - Math.random() * 100}px`;
    particle.style.width = `${size}px`;
    particle.style.height = `${size}px`;
    particle.style.animationDuration = `${duration}s`;
    particle.style.animationDelay = `${delay}s`;
    particle.style.setProperty("--travel", `${travel}px`);
    particle.style.setProperty("--dx", `${drift}px`);

    layer.appendChild(particle);
  }
}
