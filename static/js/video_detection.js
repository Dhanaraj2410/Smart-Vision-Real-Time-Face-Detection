(() => {
  const dropzone = document.getElementById("videoDropzone");
  const fileInput = document.getElementById("videoFileInput");
  const playerStage = document.getElementById("videoPlayerStage");
  const player = document.getElementById("videoPreviewPlayer");
  const originalPreviewBtn = document.getElementById("originalVideoPreviewBtn");
  const processedPreviewBtn = document.getElementById("processedVideoPreviewBtn");
  const previewLabel = document.getElementById("videoPreviewLabel");
  const progressPanel = document.getElementById("videoProgressPanel");
  const progressLabel = document.getElementById("jobProgressLabel");
  const progressPercent = document.getElementById("jobProgressPercent");
  const progressBar = document.getElementById("jobProgressBar");
  const statusBadge = document.getElementById("videoStatus");

  const startBtn = document.getElementById("startVideoBtn");
  const pauseBtn = document.getElementById("pauseJobBtn");
  const resumeBtn = document.getElementById("resumeJobBtn");
  const cancelBtn = document.getElementById("cancelJobBtn");
  const resetBtn = document.getElementById("resetVideoBtn");
  const downloadBtn = document.getElementById("downloadVideoBtn");
  const saveGalleryBtn = document.getElementById("saveVideoGalleryBtn");
  const exportCsvBtn = document.getElementById("exportVideoCsvBtn");

  const confidenceSlider = document.getElementById("vidConfidence");
  const confidenceValue = document.getElementById("vidConfidenceValue");
  const minFaceSlider = document.getElementById("vidMinFace");
  const minFaceValue = document.getElementById("vidMinFaceValue");

  const csrfToken = document.querySelector('meta[name="csrf-token"]').content;
  const maxBytes = Number(document.getElementById("videoConfig").dataset.maxBytes);

  let selectedFile = null;
  let localPreviewUrl = null;
  let processedPreviewUrl = null;
  let activePreviewMode = null;
  let activeJobId = null;
  let pollTimer = null;
  let pollingEnabled = false;
  let pollRequestInFlight = false;
  let pollFailures = 0;

  function setStatus(label, style = "secondary") {
    statusBadge.textContent = label;
    statusBadge.className = `live-status live-status-${style}`;
  }

  function showVideoPreview(mode) {
    const url = mode === "processed" ? processedPreviewUrl : localPreviewUrl;
    if (!url) return;
    if (activePreviewMode !== mode) {
      player.pause();
      player.src = url;
      player.load();
      activePreviewMode = mode;
    }
    const processed = mode === "processed";
    if (originalPreviewBtn) {
      originalPreviewBtn.classList.toggle("active", !processed);
      originalPreviewBtn.setAttribute("aria-pressed", String(!processed));
    }
    if (processedPreviewBtn) {
      processedPreviewBtn.classList.toggle("active", processed);
      processedPreviewBtn.setAttribute("aria-pressed", String(processed));
    }
    if (previewLabel) {
      previewLabel.textContent = processed
        ? "Processed Video (Face Detection)"
        : "Original Video";
    }
    player.setAttribute(
      "aria-label",
      processed ? "Processed video with face detections" : "Original video preview"
    );
  }

  function showToast(message, type = "info") {
    const container = document.getElementById("toastContainer");
    const toast = document.createElement("div");
    toast.className = `toast align-items-center text-bg-${type} border-0`;
    toast.setAttribute("role", "status");
    toast.innerHTML = `<div class="d-flex"><div class="toast-body"></div><button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button></div>`;
    toast.querySelector(".toast-body").textContent = message;
    container.appendChild(toast);
    bootstrap.Toast.getOrCreateInstance(toast, { delay: 5000 }).show();
    toast.addEventListener("hidden.bs.toast", () => toast.remove());
  }

  function stopPolling() {
    if (pollTimer) {
      window.clearTimeout(pollTimer);
      pollTimer = null;
    }
    pollingEnabled = false;
  }

  async function clearActiveJob() {
    if (!activeJobId) return true;
    const jobId = activeJobId;
    try {
      const cancelResponse = await fetch(
        `/detect/api/videos/jobs/${jobId}/cancel/`,
        {
          method: "POST",
          credentials: "same-origin",
          headers: { "X-CSRFToken": csrfToken },
        }
      );
      const cancelData = await cancelResponse.json();
      if (!cancelResponse.ok) {
        throw new Error(cancelData.error || "Could not cancel the previous job.");
      }

      const clearResponse = await fetch(
        `/detect/api/videos/jobs/${jobId}/clear/`,
        {
          method: "POST",
          credentials: "same-origin",
          headers: { "X-CSRFToken": csrfToken },
        }
      );
      if (!clearResponse.ok) {
        throw new Error("Could not clear the previous job's temporary files.");
      }
      activeJobId = null;
      return true;
    } catch (error) {
      showToast(error.message, "warning");
      return false;
    }
  }

  async function handleFileSelected(file) {
    if (!file) return;
    const ext = file.name.split(".").pop().toLowerCase();
    if (!["mp4", "avi", "mov", "webm"].includes(ext)) {
      showToast("Allowed formats: MP4, AVI, MOV, WEBM.", "warning");
      return;
    }
    if (file.size > maxBytes) {
      showToast("Selected video exceeds the configured upload size limit.", "warning");
      return;
    }
    if (!(await clearActiveJob())) return;
    selectedFile = file;
    stopPolling();

    if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    localPreviewUrl = URL.createObjectURL(file);
    processedPreviewUrl = null;
    activePreviewMode = null;
    if (processedPreviewBtn) processedPreviewBtn.disabled = true;
    player.onloadedmetadata = () => {
      document.getElementById("vidResolution").textContent =
        `${player.videoWidth || "-"} × ${player.videoHeight || "-"}`;
      document.getElementById("vidDuration").textContent =
        Number.isFinite(player.duration) ? `${player.duration.toFixed(1)}s` : "-";
    };
    showVideoPreview("original");

    document.getElementById("vidFileName").textContent = file.name;
    document.getElementById("vidSourceFps").textContent = "-";
    document.getElementById("vidTotalFrames").textContent = "-";
    document.getElementById("vidMaxFaces").textContent = "0";
    const currentFaces = document.getElementById("vidCurrentFaces");
    if (currentFaces) currentFaces.textContent = "0";
    document.getElementById("vidTotalFaces").textContent = "0";
    document.getElementById("vidProcFps").textContent = "0.0";
    document.getElementById("vidElapsed").textContent = "0.0";

    dropzone.classList.add("d-none");
    playerStage.classList.remove("d-none");
    progressPanel.classList.add("d-none");
    startBtn.disabled = false;
    resetBtn.disabled = false;
    pauseBtn.classList.add("d-none");
    resumeBtn.classList.add("d-none");
    cancelBtn.classList.add("d-none");
    downloadBtn.classList.add("d-none");
    saveGalleryBtn.classList.add("d-none");
    exportCsvBtn.classList.add("d-none");
    setStatus("Video ready", "info");
  }

  async function startProcessing() {
    if (!selectedFile) return;
    startBtn.disabled = true;
    setStatus("Uploading & queuing...", "info");

    const form = new FormData();
    form.append("video", selectedFile);
    form.append("model_name", document.getElementById("vidModel").value);
    form.append("processing_mode", document.getElementById("vidProcessingMode").value);
    form.append("small_face_mode", document.getElementById("vidSmallFaceMode").checked ? "true" : "false");
    form.append("confidence_threshold", confidenceSlider.value);
    form.append("min_face_size", minFaceSlider.value);
    form.append("frame_skip", document.getElementById("vidFrameSkip").value);
    form.append("box_color", document.getElementById("vidBoxColor").value);
    form.append("blur_mode", document.getElementById("vidBlurMode").value);
    if (document.getElementById("vidShowConfidence").checked) form.append("show_confidence", "on");
    if (document.getElementById("vidLandmarks").checked) form.append("landmarks_enabled", "on");
    if (document.getElementById("vidEyes").checked) form.append("eyes_enabled", "on");
    if (document.getElementById("vidSmiles").checked) form.append("smiles_enabled", "on");
    if (document.getElementById("vidPrivacy").checked) form.append("privacy_enabled", "on");

    try {
      const response = await fetch("/detect/api/videos/jobs/", {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRFToken": csrfToken },
        body: form,
      });
      const data = await response.json();
      if (!response.ok) {
        const msg = data.error || (data.errors ? Object.values(data.errors).flat().map((e) => e.message).join(" ") : "Could not queue video job.");
        throw new Error(msg);
      }

      activeJobId = data.job_id;
      document.getElementById("vidResolution").textContent = `${data.metadata.width} × ${data.metadata.height}`;
      document.getElementById("vidDuration").textContent = `${data.metadata.duration_seconds}s`;
      document.getElementById("vidSourceFps").textContent = `${data.metadata.fps}`;
      document.getElementById("vidTotalFrames").textContent = `${data.metadata.total_frames}`;
      document.getElementById("jobTotalFrames").textContent = `${data.metadata.total_frames}`;

      progressPanel.classList.remove("d-none");
      pauseBtn.classList.remove("d-none");
      cancelBtn.classList.remove("d-none");
      setStatus("Processing video", "info");
      pollingEnabled = true;
      pollFailures = 0;
      pollJobStatus();
    } catch (err) {
      showToast(err.message, "danger");
      setStatus("Upload failed", "danger");
      startBtn.disabled = false;
    }
  }

  async function pollJobStatus() {
    if (!activeJobId || !pollingEnabled || pollRequestInFlight) return;
    pollRequestInFlight = true;
    try {
      const response = await fetch(`/detect/api/videos/jobs/${activeJobId}/status/`, {
        credentials: "same-origin",
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Status check failed.");
      pollFailures = 0;

      const pct = Number(data.progress_percent || 0);
      progressPercent.textContent = pct.toFixed(1);
      progressBar.style.width = `${pct}%`;
      progressBar.setAttribute("aria-valuenow", String(pct));
      document.getElementById("jobCurrentFrame").textContent = data.current_frame;
      document.getElementById("jobTotalFrames").textContent = data.total_frames;
      document.getElementById("jobProcFps").textContent = Number(data.processed_fps).toFixed(1);
      document.getElementById("vidMaxFaces").textContent = data.max_faces;
      const currentFaces = document.getElementById("vidCurrentFaces");
      if (currentFaces) currentFaces.textContent = data.current_face_count;
      document.getElementById("vidTotalFaces").textContent = data.total_face_detections;
      document.getElementById("vidDetectorInfo").textContent =
        `${data.model_used} · ${data.processing_mode} · ${data.small_face_mode ? "small-face tiles on" : "tiles off"}`;
      document.getElementById("vidProcFps").textContent = Number(data.processed_fps).toFixed(1);
      document.getElementById("vidElapsed").textContent = Number(data.processing_time_seconds).toFixed(1);

      if (data.status === "paused") {
        progressLabel.textContent = "Processing paused";
        setStatus("Paused", "warning");
        pauseBtn.classList.add("d-none");
        resumeBtn.classList.remove("d-none");
      } else if (data.status === "processing" || data.status === "queued") {
        progressLabel.textContent = data.status === "queued"
          ? "Queued for worker..."
          : "Detecting faces...";
        setStatus(data.status_label, "info");
        pauseBtn.classList.remove("d-none");
        resumeBtn.classList.add("d-none");
      } else if (data.status === "completed") {
        stopPolling();
        progressLabel.textContent = "Processing completed";
        progressBar.classList.remove("progress-bar-animated");
        pauseBtn.classList.add("d-none");
        resumeBtn.classList.add("d-none");
        cancelBtn.classList.add("d-none");
        setStatus("Completed", "success");

        if (data.preview_url) {
          processedPreviewUrl = `${data.preview_url}?t=${Date.now()}`;
          if (processedPreviewBtn) processedPreviewBtn.disabled = false;
          showVideoPreview("processed");
        }
        if (data.download_url) {
          downloadBtn.href = data.download_url;
          downloadBtn.classList.remove("d-none");
        }
        if (data.save_url) {
          saveGalleryBtn.classList.remove("d-none");
          saveGalleryBtn.disabled = Boolean(data.is_saved);
          saveGalleryBtn.innerHTML = data.is_saved
            ? '<i class="bi bi-check2 me-1"></i>Saved to Gallery'
            : '<i class="bi bi-bookmark-plus me-1"></i>Save to Gallery';
        }
        if (data.csv_url) {
          exportCsvBtn.href = data.csv_url;
          exportCsvBtn.classList.remove("d-none");
        }
        showToast("Video face detection completed!", "success");
      } else if (data.status === "cancelled") {
        stopPolling();
        progressLabel.textContent = "Processing cancelled";
        progressBar.classList.remove("progress-bar-animated");
        pauseBtn.classList.add("d-none");
        resumeBtn.classList.add("d-none");
        cancelBtn.classList.add("d-none");
        startBtn.disabled = false;
        setStatus("Cancelled", "warning");
      } else if (data.status === "failed") {
        stopPolling();
        progressLabel.textContent = data.error_message || "Video processing failed.";
        progressBar.classList.remove("progress-bar-animated");
        pauseBtn.classList.add("d-none");
        resumeBtn.classList.add("d-none");
        cancelBtn.classList.add("d-none");
        startBtn.disabled = false;
        setStatus("Failed", "danger");
        showToast(data.error_message || "Video processing failed.", "danger");
      }
    } catch (err) {
      pollFailures += 1;
      if (pollFailures === 1) {
        showToast("Video status is temporarily unavailable; retrying.", "warning");
      }
    } finally {
      pollRequestInFlight = false;
      if (pollingEnabled && activeJobId) {
        const delay = Math.min(15000, 750 * (2 ** Math.min(pollFailures, 4)));
        pollTimer = window.setTimeout(pollJobStatus, delay);
      }
    }
  }

  async function jobAction(action) {
    if (!activeJobId) return;
    try {
      const response = await fetch(`/detect/api/videos/jobs/${activeJobId}/${action}/`, {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRFToken": csrfToken },
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Action failed.");
      await pollJobStatus();
    } catch (err) {
      showToast(err.message, "danger");
    }
  }

  async function saveToGallery() {
    if (!activeJobId) return;
    saveGalleryBtn.disabled = true;
    try {
      const response = await fetch(`/detect/api/videos/jobs/${activeJobId}/save/`, {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRFToken": csrfToken },
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not save video.");
      saveGalleryBtn.innerHTML = '<i class="bi bi-check2 me-1"></i>Saved to Gallery';
      showToast("Annotated video saved to your private Gallery.", "success");
    } catch (err) {
      saveGalleryBtn.disabled = false;
      showToast(err.message, "danger");
    }
  }

  async function resetWorkspace() {
    stopPolling();
    if (!(await clearActiveJob())) return;
    activeJobId = null;
    selectedFile = null;
    processedPreviewUrl = null;
    activePreviewMode = null;
    fileInput.value = "";
    player.removeAttribute("src");
    player.load();
    if (localPreviewUrl) {
      URL.revokeObjectURL(localPreviewUrl);
      localPreviewUrl = null;
    }
    dropzone.classList.remove("d-none");
    playerStage.classList.add("d-none");
    progressPanel.classList.add("d-none");
    startBtn.disabled = true;
    resetBtn.disabled = true;
    pauseBtn.classList.add("d-none");
    resumeBtn.classList.add("d-none");
    cancelBtn.classList.add("d-none");
    downloadBtn.classList.add("d-none");
    saveGalleryBtn.classList.add("d-none");
    exportCsvBtn.classList.add("d-none");
    if (processedPreviewBtn) processedPreviewBtn.disabled = true;
    progressBar.style.width = "0%";
    progressBar.classList.add("progress-bar-animated");
    setStatus("Ready for video", "secondary");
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
  startBtn.addEventListener("click", startProcessing);
  if (originalPreviewBtn) {
    originalPreviewBtn.addEventListener("click", () => showVideoPreview("original"));
  }
  if (processedPreviewBtn) {
    processedPreviewBtn.addEventListener("click", () => showVideoPreview("processed"));
  }
  pauseBtn.addEventListener("click", () => jobAction("pause"));
  resumeBtn.addEventListener("click", () => jobAction("resume"));
  cancelBtn.addEventListener("click", () => jobAction("cancel"));
  saveGalleryBtn.addEventListener("click", saveToGallery);
  resetBtn.addEventListener("click", resetWorkspace);

  confidenceSlider.addEventListener("input", () => {
    confidenceValue.textContent = Number(confidenceSlider.value).toFixed(2);
  });
  minFaceSlider.addEventListener("input", () => {
    minFaceValue.textContent = minFaceSlider.value;
  });
})();
