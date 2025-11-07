// DOM Elements
const uploadArea = document.getElementById("uploadArea");
const imageInput = document.getElementById("imageInput");
const predictBtn = document.getElementById("predictBtn");
const generateGradcamCheckbox = document.getElementById("generateGradcam");
const previewSection = document.getElementById("previewSection");
const previewImage = document.getElementById("previewImage");
const resultsSection = document.getElementById("resultsSection");
const loadingOverlay = document.getElementById("loadingOverlay");
const errorMessage = document.getElementById("errorMessage");
const errorText = document.getElementById("errorText");

let selectedFile = null;

// Upload Area Click
uploadArea.addEventListener("click", () => {
  imageInput.click();
});

// Drag and Drop
uploadArea.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadArea.classList.add("dragover");
});

uploadArea.addEventListener("dragleave", () => {
  uploadArea.classList.remove("dragover");
});

uploadArea.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadArea.classList.remove("dragover");

  const files = e.dataTransfer.files;
  if (files.length > 0) {
    handleFile(files[0]);
  }
});

// File Input Change
imageInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    handleFile(e.target.files[0]);
  }
});

// Handle Selected File
function handleFile(file) {
  // Validate file type
  const allowedTypes = ["image/png", "image/jpeg", "image/jpg", "image/bmp"];
  if (!allowedTypes.includes(file.type)) {
    showError(
      "Invalid file type. Please upload a PNG, JPG, JPEG, or BMP image."
    );
    return;
  }

  // Validate file size (10MB max)
  const maxSize = 10 * 1024 * 1024;
  if (file.size > maxSize) {
    showError("File too large. Maximum size is 10MB.");
    return;
  }

  selectedFile = file;

  // Show preview
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImage.src = e.target.result;
    previewSection.style.display = "block";
    predictBtn.disabled = false;
    hideError();

    // Scroll to preview
    previewSection.scrollIntoView({ behavior: "smooth", block: "center" });
  };
  reader.readAsDataURL(file);

  // Hide previous results
  resultsSection.style.display = "none";
}

// Predict Button Click
predictBtn.addEventListener("click", async () => {
  if (!selectedFile) {
    showError("Please select an image first.");
    return;
  }

  // Prepare form data
  const formData = new FormData();
  formData.append("image", selectedFile);
  formData.append("generate_gradcam", generateGradcamCheckbox.checked);

  // Show loading
  loadingOverlay.style.display = "flex";
  hideError();

  try {
    // Send prediction request
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (data.success) {
      displayResults(data);
    } else {
      showError(data.error || "An error occurred during prediction.");
    }
  } catch (error) {
    console.error("Error:", error);
    showError("Failed to connect to the server. Please try again.");
  } finally {
    loadingOverlay.style.display = "none";
  }
});

// Display Results
function displayResults(data) {
  const { predictions, gradcam_image, primary_diagnosis, confidence } = data;

  // Primary diagnosis
  document.getElementById("diagnosisName").textContent = primary_diagnosis;
  document.getElementById("confidenceFill").style.width = `${confidence}%`;
  document.getElementById(
    "confidenceText"
  ).textContent = `Confidence: ${confidence.toFixed(2)}%`;

  // Set confidence bar color
  const confidenceFill = document.getElementById("confidenceFill");
  if (confidence >= 80) {
    confidenceFill.style.background = "#10b981";
  } else if (confidence >= 60) {
    confidenceFill.style.background = "#f59e0b";
  } else {
    confidenceFill.style.background = "#ef4444";
  }

  // Top predictions
  const predictionsList = document.getElementById("predictionsList");
  predictionsList.innerHTML = "";

  predictions.forEach((pred, index) => {
    const item = document.createElement("div");
    item.className = "prediction-item";

    // Determine risk level
    let riskClass = "risk-low";
    let riskText = "LOW RISK";

    if (["mel", "bcc"].includes(pred.class_code)) {
      riskClass = "risk-high";
      riskText = "HIGH RISK - Consult Doctor";
    } else if (pred.class_code === "akiec") {
      riskClass = "risk-medium";
      riskText = "MEDIUM RISK - Monitor";
    }

    item.innerHTML = `
            <div class="prediction-header">
                <div class="prediction-name">${index + 1}. ${
      pred.class_name
    }</div>
                <div class="prediction-confidence">${pred.confidence.toFixed(
                  2
                )}%</div>
            </div>
            <div class="prediction-description">${pred.description}</div>
            <div class="risk-badge ${riskClass}">${riskText}</div>
        `;

    predictionsList.appendChild(item);
  });

  // Grad-CAM visualization
  const gradcamSection = document.getElementById("gradcamSection");
  if (gradcam_image) {
    document.getElementById(
      "gradcamImage"
    ).src = `data:image/png;base64,${gradcam_image}`;
    gradcamSection.style.display = "block";
  } else {
    gradcamSection.style.display = "none";
  }

  // Show results
  resultsSection.style.display = "block";

  // Scroll to results
  setTimeout(() => {
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }, 100);
}

// Show Error
function showError(message) {
  errorText.textContent = message;
  errorMessage.style.display = "flex";

  // Auto-hide after 5 seconds
  setTimeout(() => {
    hideError();
  }, 5000);
}

// Hide Error
function hideError() {
  errorMessage.style.display = "none";
}

// Load Class Information (optional)
async function loadClassInfo() {
  try {
    const response = await fetch("/api/classes");
    const data = await response.json();

    if (data.classes) {
      console.log("Available disease classes:", data.classes);
      // You can use this data to populate additional info if needed
    }
  } catch (error) {
    console.error("Error loading class info:", error);
  }
}

// Initialize
document.addEventListener("DOMContentLoaded", () => {
  console.log("AI Dermatoscope initialized");
  loadClassInfo();
});
