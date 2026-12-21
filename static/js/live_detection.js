(() => {
  const video = document.getElementById("processedVideo");
  const placeholder = document.getElementById("videoPlaceholder");
  const startButton = document.getElementById("startCamera");
  const stopButton = document.getElementById("stopCamera");
  const pauseButton = document.getElementById("pauseDetection");
  const screenshotButton = document.getElementById("takeScreenshot");
  const recordingButton = document.getElementById("toggleRecording");
  const downloadScreenshotLink = document.getElementById("downloadScreenshotLink");
  const downloadRecordingLink = document.getElementById("downloadRecordingLink");
  const statusBadge = document.getElementById("connectionStatus");
  const canvas = document.getElementById("captureCanvas");
  const cameraDeviceSelect = document.getElementById("cameraDevice");
  const resolutionSelect = document.getElementById("cameraResolution");
  const modelSelect = document.getElementById("modelSelect");
  const confidenceSlider = document.getElementById("confidenceThreshold");
  const confidenceValue = document.getElementById("confidenceValue");
  const minFaceSlider = document.getElementById("minFaceSize");
  const minFaceSizeValue = document.getElementById("minFaceSizeValue");
  const boxColorSelect = document.getElementById("boxColor");
  const blurModeSelect = document.getElementById("blurMode");
  const activeModelBadge = document.getElementById("activeModelBadge");
  const latencyValue = document.getElementById("latencyValue");

  const iceServers = JSON.parse(
    document.getElementById("browser-ice-servers").textContent
  );
  const csrfToken = document.querySelector('meta[name="csrf-token"]').content;
  const maxRecordingBytes = Number(
    document.getElementById("liveConfig").dataset.maxRecordingBytes
  );
  const settingsControls = {
    faces_enabled: document.getElementById("facesEnabled"),
    eyes_enabled: document.getElementById("eyesEnabled"),
    smiles_enabled: document.getElementById("smilesEnabled"),
    privacy_enabled: document.getElementById("privacyEnabled"),
    landmarks_enabled: document.getElementById("landmarksEnabled"),
    show_confidence: document.getElementById("showConfidence"),
  };

  let peer = null;
  let localStream = null;
  let dataChannel = null;
  let sessionId = null;
  let paused = false;
  let recorder = null;
  let recordingChunks = [];
  let recordingBytes = 0;
  let recordingStartedAt = 0;
  let lastScreenshotUrl = null;
  let lastRecordingUrl = null;
  let lastFaceCount = 0;
  let stopping = false;

  function setStatus(label, style = "secondary") {
    statusBadge.textContent = label;
    statusBadge.className = `live-status live-status-${style}`;
  }

  function showMessage(message, type = "info") {
    const container = document.getElementById("toastContainer");
    const toast = document.createElement("div");
    toast.className = `toast align-items-center text-bg-${type} border-0`;
    toast.setAttribute("role", "status");
    toast.innerHTML = `
      <div class="d-flex"><div class="toast-body"></div>
      <button type="button" class="btn-close btn-close-white me-2 m-auto"
        data-bs-dismiss="toast" aria-label="Close"></button></div>`;
    toast.querySelector(".toast-body").textContent = message;
    container.appendChild(toast);
    bootstrap.Toast.getOrCreateInstance(toast, { delay: 5000 }).show();
    toast.addEventListener("hidden.bs.toast", () => toast.remove());
  }

  async function responseJson(response) {
    let data;
    try {
      data = await response.json();
    } catch {
      throw new Error("The server returned an invalid response.");
    }
    if (!response.ok) {
      const validationMessage = data.errors
        ? Object.values(data.errors)
          .flat()
          .map((error) => error.message)
          .filter(Boolean)
          .join(" ")
        : "";
      throw new Error(
        data.error || validationMessage || "The request could not be completed."
      );
    }
    return data;
  }

  function waitForIceGathering(targetPeer, timeoutMs = 5000) {
    if (targetPeer.iceGatheringState === "complete") {
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      let settled = false;
      let candidateTimer = null;
      const finish = () => {
        if (settled) return;
        settled = true;
        window.clearTimeout(overallTimer);
        if (candidateTimer) window.clearTimeout(candidateTimer);
        targetPeer.removeEventListener("icegatheringstatechange", onStateChange);
        targetPeer.removeEventListener("icecandidate", onIceCandidate);
        resolve();
      };
      const overallTimer = window.setTimeout(finish, timeoutMs);
      const onStateChange = () => {
        if (targetPeer.iceGatheringState === "complete") {
          finish();
        }
      };
      const onIceCandidate = (event) => {
        if (!event.candidate) {
          finish();
          return;
        }
        if (candidateTimer) window.clearTimeout(candidateTimer);
        candidateTimer = window.setTimeout(finish, 2000);
      };
      targetPeer.addEventListener("icegatheringstatechange", onStateChange);
      targetPeer.addEventListener("icecandidate", onIceCandidate);
    });
  }

  function sendSettings() {
    if (!dataChannel || dataChannel.readyState !== "open") {
      return;
    }
    try {
      dataChannel.send(
        JSON.stringify({
          type: "settings",
          faces_enabled: settingsControls.faces_enabled.checked,
          eyes_enabled: settingsControls.eyes_enabled.checked,
          smiles_enabled: settingsControls.smiles_enabled.checked,
          privacy_enabled: settingsControls.privacy_enabled.checked,
          landmarks_enabled: settingsControls.landmarks_enabled.checked,
          show_confidence: settingsControls.show_confidence.checked,
          model_name: modelSelect ? modelSelect.value : "yunet",
          confidence_threshold: confidenceSlider ? Number(confidenceSlider.value) : 0.45,
          min_face_size: minFaceSlider ? Number(minFaceSlider.value) : 8,
          box_color: boxColorSelect ? boxColorSelect.value : "sky",
          blur_mode: blurModeSelect ? blurModeSelect.value : "pixelate",
          paused,
        })
      );
    } catch {
      // Data channel may close concurrently while updating controls.
    }
  }

  function showStats(message) {
    if (message.type !== "stats") {
      return;
    }
    lastFaceCount = message.face_count ?? 0;
    document.getElementById("faceCount").textContent = message.face_count ?? 0;
    document.getElementById("eyeCount").textContent = message.eye_count ?? 0;
    document.getElementById("smileCount").textContent = message.smile_count ?? 0;
    document.getElementById("peakFaceCount").textContent = message.peak_faces ?? 0;
    document.getElementById("framesProcessed").textContent = message.frames_processed ?? 0;
    document.getElementById("fpsValue").textContent = Number(message.fps ?? 0).toFixed(1);
    if (latencyValue && message.processing_time_ms !== undefined) {
      latencyValue.textContent = Number(message.processing_time_ms).toFixed(1);
    }
    if (activeModelBadge && message.model_used) {
      activeModelBadge.textContent = message.model_used;
    }
  }

  function selectedResolution() {
    const raw = resolutionSelect ? resolutionSelect.value : "640x480";
    const [w, h] = raw.split("x").map(Number);
    const constraints = {
      width: { ideal: w || 640 },
      height: { ideal: h || 480 },
      frameRate: { ideal: 15, max: 30 },
    };
    if (cameraDeviceSelect?.value) {
      constraints.deviceId = { exact: cameraDeviceSelect.value };
    }
    return constraints;
  }

  async function requestCameraStream() {
    try {
      return await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: selectedResolution(),
      });
    } catch (error) {
      if (error.name === "OverconstrainedError" || error.name === "ConstraintNotSatisfiedError") {
        const fallback = cameraDeviceSelect?.value
          ? { deviceId: { ideal: cameraDeviceSelect.value } }
          : true;
        return navigator.mediaDevices.getUserMedia({
          audio: false,
          video: fallback,
        });
      }
      throw error;
    }
  }

  async function refreshCameraDevices(selectedDeviceId) {
    if (!cameraDeviceSelect || !navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cameras = devices.filter((device) => device.kind === "videoinput");
      const selected = selectedDeviceId || cameraDeviceSelect.value;
      cameraDeviceSelect.replaceChildren(
        new Option("Default camera", "")
      );
      cameras.forEach((camera, index) => {
        cameraDeviceSelect.add(
          new Option(camera.label || `Camera ${index + 1}`, camera.deviceId)
        );
      });
      if (cameras.some((camera) => camera.deviceId === selected)) {
        cameraDeviceSelect.value = selected;
      }
    } catch {
      showMessage("Could not list available cameras.", "warning");
    }
  }

  async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia || !window.RTCPeerConnection) {
      showMessage(
        "This browser does not support camera streaming. Try Chrome, Edge, Firefox, or Safari.",
        "warning"
      );
      return;
    }
    if (
      !window.isSecureContext &&
      !["localhost", "127.0.0.1", "::1"].includes(location.hostname)
    ) {
      showMessage("Camera access requires HTTPS or localhost.", "warning");
      return;
    }
    startButton.disabled = true;
    setStatus("Requesting camera", "info");
    try {
      localStream = await requestCameraStream();
      await refreshCameraDevices(
        localStream.getVideoTracks()[0]?.getSettings().deviceId
      );

      const currentPeer = new RTCPeerConnection({ iceServers });
      peer = currentPeer;
      localStream.getTracks().forEach((track) =>
        currentPeer.addTrack(track, localStream)
      );
      dataChannel = currentPeer.createDataChannel("controls");
      dataChannel.onopen = sendSettings;
      dataChannel.onmessage = (event) => {
        try {
          showStats(JSON.parse(event.data));
        } catch {
          showMessage("Received invalid live statistics.", "warning");
        }
      };
      currentPeer.ontrack = (event) => {
        if (peer !== currentPeer) {
          return;
        }
        const remoteStream = event.streams[0] || new MediaStream([event.track]);
        video.srcObject = remoteStream;
        video.play().catch((error) => {
          if (error?.name !== "AbortError" && peer === currentPeer) {
            showMessage("Select play on the processed video to start playback.");
          }
        });
        placeholder.hidden = true;
        stopButton.disabled = false;
        pauseButton.disabled = false;
        screenshotButton.disabled = false;
        recordingButton.disabled = false;
      };
      currentPeer.onconnectionstatechange = () => {
        if (currentPeer.connectionState === "connected") {
          setStatus("Connected", "success");
        } else if (currentPeer.connectionState === "connecting") {
          setStatus("Connecting", "info");
        } else if (currentPeer.connectionState === "failed") {
          setStatus("Connection failed", "danger");
          showMessage("WebRTC connection failed. Check network and TURN settings.", "danger");
          stopCamera();
        }
      };
      currentPeer.oniceconnectionstatechange = () => {
        if (currentPeer.iceConnectionState === "disconnected") {
          setStatus("Reconnecting", "warning");
        }
      };

      const offer = await currentPeer.createOffer();
      await currentPeer.setLocalDescription(offer);
      await waitForIceGathering(currentPeer);
      const response = await fetch("/detect/api/webrtc/offer/", {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          "X-CSRFToken": csrfToken,
        },
        body: JSON.stringify({
          sdp: currentPeer.localDescription.sdp,
          type: currentPeer.localDescription.type,
          model_name: modelSelect ? modelSelect.value : "yunet",
        }),
      });
      const answer = await responseJson(response);
      sessionId = answer.session_id;
      if (activeModelBadge && answer.model_used) {
        activeModelBadge.textContent = answer.model_used;
      }
      await currentPeer.setRemoteDescription({
        sdp: answer.sdp,
        type: answer.type,
      });
      setStatus("Waiting for video", "info");
    } catch (error) {
      const message = error.name === "NotAllowedError"
        ? "Camera permission was denied. Allow camera access and try again."
        : error.name === "NotFoundError"
          ? "No camera was found on this device."
          : error.name === "NotReadableError"
            ? "The camera is busy in another application."
            : error.name === "OverconstrainedError"
              ? "The selected camera does not support the requested resolution."
              : error instanceof TypeError
                ? "Could not reach Smart Vision. Check your connection and try again."
                : error.message;
      showMessage(message, "danger");
      await stopCamera();
    }
  }

  async function stopCamera() {
    if (stopping) {
      return;
    }
    stopping = true;
    try {
      if (recorder && recorder.state !== "inactive") {
        await stopRecording();
      }
      const oldSessionId = sessionId;
      sessionId = null;
      const oldPeer = peer;
      peer = null;
      if (oldPeer) {
        oldPeer.ontrack = null;
        oldPeer.onconnectionstatechange = null;
        oldPeer.oniceconnectionstatechange = null;
        oldPeer.close();
      }
      if (oldSessionId) {
        try {
          const response = await fetch(`/detect/api/sessions/${oldSessionId}/close/`, {
            method: "POST",
            credentials: "same-origin",
            headers: { "X-CSRFToken": csrfToken },
          });
          if (!response.ok) {
            showMessage("The session could not be closed cleanly; the server will clean it up.", "warning");
          }
        } catch {
          showMessage("The session close request failed; the server will clean it up.", "warning");
        }
      }
      if (localStream) {
        localStream.getTracks().forEach((track) => track.stop());
        localStream = null;
      }
      dataChannel = null;
      video.srcObject = null;
      placeholder.hidden = false;
      startButton.disabled = false;
      stopButton.disabled = true;
      pauseButton.disabled = true;
      screenshotButton.disabled = true;
      recordingButton.disabled = true;
      pauseButton.innerHTML = '<i class="bi bi-pause-fill me-1"></i>Pause';
      paused = false;
      setStatus("Camera stopped");
      document.getElementById("faceCount").textContent = "0";
      document.getElementById("eyeCount").textContent = "0";
      document.getElementById("smileCount").textContent = "0";
      document.getElementById("peakFaceCount").textContent = "0";
      document.getElementById("framesProcessed").textContent = "0";
      document.getElementById("fpsValue").textContent = "0.0";
      if (latencyValue) {
        latencyValue.textContent = "0.0";
      }
    } finally {
      stopping = false;
    }
  }

  async function takeScreenshot() {
    if (!sessionId || !video.videoWidth || !video.videoHeight) {
      showMessage("Wait for the processed video before taking a screenshot.", "warning");
      return;
    }
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) {
      showMessage("This browser could not prepare the screenshot.", "danger");
      return;
    }
    context.drawImage(video, 0, 0);
    const blob = await new Promise((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.92)
    );
    if (!blob) {
      showMessage("Could not encode the screenshot.", "danger");
      return;
    }
    if (lastScreenshotUrl) {
      URL.revokeObjectURL(lastScreenshotUrl);
    }
    lastScreenshotUrl = URL.createObjectURL(blob);
    if (downloadScreenshotLink) {
      downloadScreenshotLink.href = lastScreenshotUrl;
      downloadScreenshotLink.classList.remove("d-none");
    }

    const form = new FormData();
    form.append("session_id", sessionId);
    form.append("faces_detected", String(lastFaceCount));
    form.append("image", blob, "smart-vision.jpg");
    try {
      await responseJson(await fetch("/detect/api/screenshots/", {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRFToken": csrfToken },
        body: form,
      }));
      showMessage("Screenshot captured and saved to your session gallery.", "success");
    } catch (error) {
      showMessage(error.message, "danger");
    }
  }

  function supportedRecordingType() {
    if (!window.MediaRecorder || typeof MediaRecorder.isTypeSupported !== "function") {
      return null;
    }
    const candidates = [
      ["video/webm;codecs=vp9,opus", "webm"],
      ["video/webm;codecs=vp8,opus", "webm"],
      ["video/webm", "webm"],
      ["video/mp4", "mp4"],
    ];
    return candidates.find(([type]) => MediaRecorder.isTypeSupported(type));
  }

  function startRecording() {
    const stream = video.srcObject;
    const videoTracks = stream ? stream.getVideoTracks() : [];
    if (!videoTracks.length) {
      showMessage("The processed video is not ready to record.", "warning");
      return;
    }
    const selectedType = supportedRecordingType();
    if (!selectedType) {
      showMessage("This browser does not support a compatible recording format.", "danger");
      return;
    }
    recordingChunks = [];
    recordingBytes = 0;
    recordingStartedAt = Date.now();
    try {
      recorder = new MediaRecorder(
        new MediaStream(videoTracks),
        { mimeType: selectedType[0] }
      );
    } catch {
      showMessage("This browser could not start video recording.", "danger");
      recorder = null;
      return;
    }
    recorder.ondataavailable = (event) => {
      if (!event.data.size) {
        return;
      }
      recordingBytes += event.data.size;
      if (recordingBytes > maxRecordingBytes) {
        showMessage("Recording reached the upload-size limit and will stop.", "warning");
        stopRecording();
        return;
      }
      recordingChunks.push(event.data);
    };
    recorder.onerror = () => {
      showMessage("The browser reported a video recording error.", "danger");
    };
    try {
      recorder.start(1000);
    } catch {
      showMessage("This browser could not start video recording.", "danger");
      recorder = null;
      return;
    }
    recordingButton.innerHTML = '<i class="bi bi-stop-circle me-1"></i>Stop recording';
    recordingButton.classList.replace("btn-outline-danger", "btn-danger");
    setStatus("Recording", "danger");
  }

  function stopRecording() {
    if (!recorder || recorder.state === "inactive") {
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      recorder.addEventListener("stop", async () => {
        await uploadRecording();
        resolve();
      }, { once: true });
      recorder.stop();
    });
  }

  async function uploadRecording() {
    recordingButton.innerHTML = '<i class="bi bi-record-circle me-1"></i>Start recording';
    recordingButton.classList.replace("btn-danger", "btn-outline-danger");
    const duration = Math.max(1, Math.round((Date.now() - recordingStartedAt) / 1000));
    const type = recorder.mimeType || "video/webm";
    const extension = type.includes("mp4") ? "mp4" : "webm";
    const blob = new Blob(recordingChunks, { type });
    recordingChunks = [];
    if (!blob.size) {
      return;
    }
    if (lastRecordingUrl) {
      URL.revokeObjectURL(lastRecordingUrl);
    }
    lastRecordingUrl = URL.createObjectURL(blob);
    if (downloadRecordingLink) {
      downloadRecordingLink.href = lastRecordingUrl;
      downloadRecordingLink.download = `smart-vision-recording.${extension}`;
      downloadRecordingLink.classList.remove("d-none");
    }

    if (!sessionId) {
      showMessage("Recording ready for download.", "info");
      return;
    }
    const form = new FormData();
    form.append("session_id", sessionId);
    form.append("duration_seconds", String(duration));
    form.append("faces_detected", String(lastFaceCount));
    form.append("video", blob, `smart-vision.${extension}`);
    try {
      await responseJson(await fetch("/detect/api/recordings/", {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRFToken": csrfToken },
        body: form,
      }));
      showMessage("Recording saved to your session and ready for download.", "success");
    } catch (error) {
      showMessage(error.message, "danger");
    } finally {
      setStatus(peer ? "Connected" : "Camera stopped", peer ? "success" : "secondary");
    }
  }

  startButton.addEventListener("click", startCamera);
  stopButton.addEventListener("click", stopCamera);
  screenshotButton.addEventListener("click", takeScreenshot);
  recordingButton.addEventListener("click", () => {
    if (recorder && recorder.state !== "inactive") {
      stopRecording();
    } else {
      startRecording();
    }
  });
  pauseButton.addEventListener("click", () => {
    paused = !paused;
    pauseButton.innerHTML = paused
      ? '<i class="bi bi-play-fill me-1"></i>Resume'
      : '<i class="bi bi-pause-fill me-1"></i>Pause';
    sendSettings();
  });

  if (confidenceSlider && confidenceValue) {
    confidenceSlider.addEventListener("input", () => {
      confidenceValue.textContent = Number(confidenceSlider.value).toFixed(2);
    });
    confidenceSlider.addEventListener("change", sendSettings);
  }
  if (minFaceSlider && minFaceSizeValue) {
    minFaceSlider.addEventListener("input", () => {
      minFaceSizeValue.textContent = minFaceSlider.value;
    });
    minFaceSlider.addEventListener("change", sendSettings);
  }
  [modelSelect, boxColorSelect, blurModeSelect].forEach((el) => {
    if (el) el.addEventListener("change", sendSettings);
  });
  Object.values(settingsControls).forEach((control) => {
    if (control) control.addEventListener("change", sendSettings);
  });

  if (resolutionSelect) {
    resolutionSelect.addEventListener("change", () => {
      if (peer) {
        showMessage("Stop and restart camera to apply the new capture resolution.", "info");
      }
    });
  }
  if (cameraDeviceSelect) {
    cameraDeviceSelect.addEventListener("change", () => {
      if (peer) {
        showMessage("Stop and restart camera to apply the selected device.", "info");
      }
    });
  }
  navigator.mediaDevices?.addEventListener?.("devicechange", () => {
    refreshCameraDevices();
  });
  refreshCameraDevices();

  window.addEventListener("beforeunload", () => {
    if (sessionId) {
      try {
        fetch(`/detect/api/sessions/${sessionId}/close/`, {
          method: "POST",
          credentials: "same-origin",
          keepalive: true,
          headers: { "X-CSRFToken": csrfToken },
        });
      } catch {
        // Best-effort cleanup on page unload.
      }
    }
    if (peer) peer.close();
    if (localStream) localStream.getTracks().forEach((track) => track.stop());
  });
})();
