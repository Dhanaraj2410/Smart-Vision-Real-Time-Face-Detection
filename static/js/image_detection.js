(() => {
  const dropzone = document.getElementById("imageDropzone");
  const fileInput = document.getElementById("imageFileInput");
  const toolbar = document.getElementById("imageToolbar");
  const viewport = document.getElementById("imageViewport");
  const compareWrapper = document.getElementById("compareWrapper");
  const originalImg = document.getElementById("originalPreviewImg");
  const annotatedOverlay = document.getElementById("annotatedOverlay");
  const annotatedImg = document.getElementById("annotatedPreviewImg");
  const compareDivider = document.getElementById("compareDivider");
  const sideBySideGrid = document.getElementById("sideBySideGrid");
  const sideOriginalImg = document.getElementById("sideOriginalImg");
  const sideAnnotatedImg = document.getElementById("sideAnnotatedImg");
  const sliderRow = document.getElementById("sliderControlRow");
  const compareSlider = document.getElementById("compareSlider");
  const comparePercent = document.getElementById("comparePercent");

  const detectBtn = document.getElementById("detectFacesBtn");
  const replaceBtn = document.getElementById("replaceImageBtn");
  const clearBtn = document.getElementById("clearImageBtn");
  const downloadBtn = document.getElementById("downloadImageBtn");
  const saveGalleryBtn = document.getElementById("saveImageGalleryBtn");
  const exportCsvBtn = document.getElementById("exportImageCsvBtn");
  const statusBadge = document.getElementById("imageStatus");

  const confidenceSlider = document.getElementById("imgConfidence");
  const confidenceValue = document.getElementById("imgConfidenceValue");
  const minFaceSlider = document.getElementById("imgMinFace");
  const minFaceValue = document.getElementById("imgMinFaceValue");

  const csrfToken = document.querySelector('meta[name="csrf-token"]').content;
  const maxBytes = Number(document.getElementById("imageConfig").dataset.maxBytes);

  let selectedFile = null;
  let originalObjectUrl = null;
  let currentRecord = null;
  let viewMode = "slider";
  let zoomScale = 1;

  function setStatus(label, style = "secondary") {
    statusBadge.textContent = label;
    statusBadge.className = `live-status live-status-${style}`;
  }

  function showToast(message, type = "info") {
    const container = document.getElementById("toastContainer");
    const toast = document.createElement("div");
    toast.className = `toast align-items-center text-bg-${type} border-0`;
    toast.setAttribute("role", "status");
    toast.innerHTML = `<div class="d-flex"><div class="toast-body"></div><button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button></div>`;
    toast.querySelector(".toast-body").textContent = message;
    container.appendChild(toast);
    bootstrap.Toast.getOrCreateInstance(toast, { delay: 4500 }).show();
    toast.addEventListener("hidden.bs.toast", () => toast.remove());
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function applyZoom() {
    compareWrapper.style.transform = `scale(${zoomScale})`;
  }

  function updateComparisonSplit() {
    const pct = Number(compareSlider.value);
    comparePercent.textContent = String(pct);
    if (viewMode === "slider" && currentRecord) {
      annotatedOverlay.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
      compareDivider.style.left = `${pct}%`;
    }
  }

  function setViewMode(mode) {
    viewMode = mode;
    document.querySelectorAll("[data-view-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.viewMode === mode);
    });
    if (!currentRecord) {
      compareWrapper.classList.remove("d-none");
      sideBySideGrid.classList.add("d-none");
      annotatedOverlay.classList.add("d-none");
      compareDivider.classList.add("d-none");
      sliderRow.classList.add("d-none");
      return;
    }
    if (mode === "sidebyside") {
      compareWrapper.classList.add("d-none");
      sideBySideGrid.classList.remove("d-none");
      sliderRow.classList.add("d-none");
    } else {
      sideBySideGrid.classList.add("d-none");
      compareWrapper.classList.remove("d-none");
      if (mode === "original") {
        annotatedOverlay.classList.add("d-none");
        compareDivider.classList.add("d-none");
        sliderRow.classList.add("d-none");
      } else if (mode === "annotated") {
        annotatedOverlay.classList.remove("d-none");
        annotatedOverlay.style.clipPath = "inset(0 0 0 0)";
        compareDivider.classList.add("d-none");
        sliderRow.classList.add("d-none");
      } else {
        annotatedOverlay.classList.remove("d-none");
        compareDivider.classList.remove("d-none");
        sliderRow.classList.remove("d-none");
        updateComparisonSplit();
      }
    }
  }

  async function clearCurrentResult() {
    if (!currentRecord?.clear_url) return true;
    try {
      const response = await fetch(currentRecord.clear_url, {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRFToken": csrfToken },
      });
      if (!response.ok) throw new Error("Could not clear the previous image result.");
      currentRecord = null;
      return true;
    } catch (error) {
      showToast(error.message, "warning");
      return false;
    }
  }

  async function handleFileSelected(file) {
    if (!file) return;
    const ext = file.name.split(".").pop().toLowerCase();
    if (!["jpg", "jpeg", "png", "webp"].includes(ext)) {
      showToast("Please choose a JPG, JPEG, PNG, or WEBP image.", "warning");
      return;
    }
    if (file.size > maxBytes) {
      showToast("Selected image exceeds the 15 MB upload limit.", "warning");
      return;
    }
    if (!(await clearCurrentResult())) return;
    selectedFile = file;
    zoomScale = 1;
    applyZoom();

    if (originalObjectUrl) URL.revokeObjectURL(originalObjectUrl);
    originalObjectUrl = URL.createObjectURL(file);
    originalImg.src = originalObjectUrl;
    sideOriginalImg.src = originalObjectUrl;
    originalImg.onload = () => {
      document.getElementById("imgResolution").textContent =
        `${originalImg.naturalWidth} × ${originalImg.naturalHeight}`;
    };

    document.getElementById("imgFileName").textContent = file.name;
    document.getElementById("imgFileSize").textContent = formatBytes(file.size);
    document.getElementById("imgQualityBadge").textContent = "Pending";
    document.getElementById("imgQualityWarnings").classList.add("d-none");
    document.getElementById("imgFaceCount").textContent = "0";
    document.getElementById("imgEyeCount").textContent = "0";
    document.getElementById("imgSmileCount").textContent = "0";
    document.getElementById("imgProcessMs").textContent = "0";
    document.getElementById("faceDetailsList").textContent = 'Click "Detect Faces" to analyze.';
    document.getElementById("faceCropsGrid").innerHTML = "";

    dropzone.classList.add("d-none");
    toolbar.classList.remove("d-none");
    viewport.classList.remove("d-none");
    detectBtn.disabled = false;
    replaceBtn.disabled = false;
    clearBtn.disabled = false;
    downloadBtn.classList.add("d-none");
    saveGalleryBtn.classList.add("d-none");
    exportCsvBtn.classList.add("d-none");
    setViewMode("original");
    setStatus("Image ready", "info");
  }

  async function detectFaces() {
    if (!selectedFile) return;
    detectBtn.disabled = true;
    setStatus("Detecting faces...", "info");

    const form = new FormData();
    form.append("image", selectedFile);
    form.append("model_name", document.getElementById("imgModel").value);
    form.append("processing_mode", document.getElementById("imgProcessingMode").value);
    form.append("small_face_mode", document.getElementById("imgSmallFaceMode").checked ? "true" : "false");
    form.append("confidence_threshold", confidenceSlider.value);
    form.append("min_face_size", minFaceSlider.value);
    form.append("box_color", document.getElementById("imgBoxColor").value);
    form.append("blur_mode", document.getElementById("imgBlurMode").value);
    if (document.getElementById("imgShowConfidence").checked) form.append("show_confidence", "on");
    if (document.getElementById("imgLandmarks").checked) form.append("landmarks_enabled", "on");
    if (document.getElementById("imgEyes").checked) form.append("eyes_enabled", "on");
    if (document.getElementById("imgSmiles").checked) form.append("smiles_enabled", "on");
    if (document.getElementById("imgPrivacy").checked) form.append("privacy_enabled", "on");
    if (document.getElementById("imgCrops").checked) form.append("include_crops", "on");
    if (document.getElementById("imgAlignCrops")?.checked) form.append("align_crops", "on");

    try {
      const response = await fetch("/detect/api/images/detect/", {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRFToken": csrfToken },
        body: form,
      });
      const data = await response.json();
      if (!response.ok) {
        const msg = data.error || (data.errors ? Object.values(data.errors).flat().map((e) => e.message).join(" ") : "Detection failed.");
        throw new Error(msg);
      }
      currentRecord = data;
      const cacheBust = `?t=${Date.now()}`;
      annotatedImg.src = data.image_url + cacheBust;
      sideAnnotatedImg.src = data.image_url + cacheBust;
      annotatedImg.onload = () => {
        setViewMode(viewMode === "original" ? "slider" : viewMode);
      };

      document.getElementById("imgFaceCount").textContent = data.stats.face_count;
      document.getElementById("imgEyeCount").textContent = data.stats.eye_count;
      document.getElementById("imgSmileCount").textContent = data.stats.smile_count;
      document.getElementById("imgProcessMs").textContent = Number(data.stats.processing_time_ms).toFixed(1);
      document.getElementById("imgResolution").textContent = `${data.metadata.width} × ${data.metadata.height}`;
      document.getElementById("imgDetectorInfo").textContent =
        `${data.stats.model_used} · ${data.stats.processing_mode} · ${data.stats.tile_count} tiles`;
      document.getElementById("imgQualityBadge").textContent = `${data.quality.quality_label} (sharpness ${data.quality.sharpness})`;

      const warnEl = document.getElementById("imgQualityWarnings");
      if (data.quality.warnings && data.quality.warnings.length) {
        warnEl.textContent = data.quality.warnings.join(" ");
        warnEl.classList.remove("d-none");
      } else {
        warnEl.classList.add("d-none");
      }

      const listEl = document.getElementById("faceDetailsList");
      if (!data.detections.length) {
        listEl.textContent = "No faces detected with the current threshold and minimum face size.";
      } else {
        listEl.innerHTML = data.detections
          .map((d) => {
            const conf = d.confidence !== null && d.confidence !== undefined
              ? `${(d.confidence * 100).toFixed(1)}%`
              : "N/A";
            return `<div class="d-flex justify-content-between border-bottom py-1">
              <span><strong>ID ${d.track_id}</strong> (${d.box[2]}×${d.box[3]})</span>
              <span class="font-mono">${conf}</span>
            </div>`;
          })
          .join("");
      }

      const cropsGrid = document.getElementById("faceCropsGrid");
      cropsGrid.innerHTML = "";
      (data.crops || []).forEach((crop) => {
        const link = document.createElement("a");
        link.href = crop.data_url;
        link.download = `face-id-${crop.track_id}.jpg`;
        link.title = `Download Face ID ${crop.track_id}${crop.aligned ? " (aligned)" : ""}`;
        const img = document.createElement("img");
        img.src = crop.data_url;
        img.className = "face-crop-thumb";
        img.alt = `Face crop ID ${crop.track_id}`;
        link.appendChild(img);
        cropsGrid.appendChild(link);
      });

      downloadBtn.href = data.download_url;
      downloadBtn.classList.remove("d-none");
      saveGalleryBtn.classList.remove("d-none");
      saveGalleryBtn.disabled = false;
      saveGalleryBtn.innerHTML = '<i class="bi bi-bookmark-plus me-1"></i>Save to Gallery';
      exportCsvBtn.href = data.csv_url;
      exportCsvBtn.classList.remove("d-none");
      setStatus(`Detected ${data.stats.face_count} face(s)`, "success");
    } catch (err) {
      showToast(err.message, "danger");
      setStatus("Detection failed", "danger");
    } finally {
      detectBtn.disabled = false;
    }
  }

  async function saveToGallery() {
    if (!currentRecord) return;
    saveGalleryBtn.disabled = true;
    try {
      const response = await fetch(currentRecord.save_url, {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRFToken": csrfToken },
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not save image.");
      saveGalleryBtn.innerHTML = '<i class="bi bi-check2 me-1"></i>Saved to Gallery';
      showToast("Annotated image saved to your private Gallery.", "success");
    } catch (err) {
      saveGalleryBtn.disabled = false;
      showToast(err.message, "danger");
    }
  }

  async function clearWorkspace() {
    if (!(await clearCurrentResult())) return;
    selectedFile = null;
    fileInput.value = "";
    if (originalObjectUrl) {
      URL.revokeObjectURL(originalObjectUrl);
      originalObjectUrl = null;
    }
    dropzone.classList.remove("d-none");
    toolbar.classList.add("d-none");
    viewport.classList.add("d-none");
    sliderRow.classList.add("d-none");
    downloadBtn.classList.add("d-none");
    saveGalleryBtn.classList.add("d-none");
    exportCsvBtn.classList.add("d-none");
    detectBtn.disabled = true;
    replaceBtn.disabled = true;
    clearBtn.disabled = true;
    document.getElementById("imgFaceCount").textContent = "0";
    document.getElementById("imgEyeCount").textContent = "0";
    document.getElementById("imgSmileCount").textContent = "0";
    document.getElementById("imgProcessMs").textContent = "0";
    document.getElementById("imgFileName").textContent = "-";
    document.getElementById("imgResolution").textContent = "-";
    document.getElementById("imgFileSize").textContent = "-";
    document.getElementById("imgQualityBadge").textContent = "-";
    document.getElementById("faceDetailsList").textContent = "Upload an image and click Detect Faces.";
    document.getElementById("faceCropsGrid").innerHTML = "";
    setStatus("Ready for image", "secondary");
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
  dropzone.addEventListener("drop", async (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    if (e.dataTransfer?.files?.length) await handleFileSelected(e.dataTransfer.files[0]);
  });

  fileInput.addEventListener("change", async () => {
    if (fileInput.files?.length) await handleFileSelected(fileInput.files[0]);
  });
  replaceBtn.addEventListener("click", () => fileInput.click());
  clearBtn.addEventListener("click", clearWorkspace);
  detectBtn.addEventListener("click", detectFaces);
  saveGalleryBtn.addEventListener("click", saveToGallery);

  document.querySelectorAll("[data-view-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.viewMode));
  });
  compareSlider.addEventListener("input", updateComparisonSplit);

  document.getElementById("zoomInBtn").addEventListener("click", () => {
    zoomScale = Math.min(3, +(zoomScale + 0.25).toFixed(2));
    applyZoom();
  });
  document.getElementById("zoomOutBtn").addEventListener("click", () => {
    zoomScale = Math.max(0.5, +(zoomScale - 0.25).toFixed(2));
    applyZoom();
  });
  document.getElementById("zoomFitBtn").addEventListener("click", () => {
    zoomScale = 1;
    applyZoom();
  });
  document.getElementById("zoomResetBtn").addEventListener("click", () => {
    zoomScale = 1.25;
    applyZoom();
  });

  confidenceSlider.addEventListener("input", () => {
    confidenceValue.textContent = Number(confidenceSlider.value).toFixed(2);
  });
  minFaceSlider.addEventListener("input", () => {
    minFaceValue.textContent = minFaceSlider.value;
  });
})();
