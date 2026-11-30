(() => {
  const video = document.getElementById("processedVideo");
  const placeholder = document.getElementById("videoPlaceholder");
  const startButton = document.getElementById("startCamera");
  const stopButton = document.getElementById("stopCamera");
  const pauseButton = document.getElementById("pauseDetection");
  const screenshotButton = document.getElementById("takeScreenshot");
  const recordingButton = document.getElementById("toggleRecording");
  const statusBadge = document.getElementById("connectionStatus");
  const canvas = document.getElementById("captureCanvas");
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

  function waitForIceGathering(targetPeer) {
    if (targetPeer.iceGatheringState === "complete") {
      return Promise.resolve();
    }
    return new Promise((resolve, reject) => {
      const timeout = window.setTimeout(() => {
        targetPeer.removeEventListener(
          "icegatheringstatechange",
          onStateChange
        );
        reject(new Error("Timed out gathering WebRTC network candidates."));
      }, 20000);
      const onStateChange = () => {
        if (targetPeer.iceGatheringState === "complete") {
          window.clearTimeout(timeout);
          targetPeer.removeEventListener(
            "icegatheringstatechange",
            onStateChange
          );
          resolve();
        }
      };
      targetPeer.addEventListener("icegatheringstatechange", onStateChange);
    });
  }

  function sendSettings() {
    if (!dataChannel || dataChannel.readyState !== "open") {
      return;
    }
    dataChannel.send(
      JSON.stringify({
        type: "settings",
        faces_enabled: settingsControls.faces_enabled.checked,
        eyes_enabled: settingsControls.eyes_enabled.checked,
        smiles_enabled: settingsControls.smiles_enabled.checked,
        privacy_enabled: settingsControls.privacy_enabled.checked,
        paused,
      })
    );
  }

  function showStats(message) {
    if (message.type !== "stats") {
      return;
    }
    document.getElementById("faceCount").textContent = message.face_count;
    document.getElementById("eyeCount").textContent = message.eye_count;
    document.getElementById("smileCount").textContent = message.smile_count;
    document.getElementById("peakFaceCount").textContent = message.peak_faces;
    document.getElementById("framesProcessed").textContent = message.frames_processed;
    document.getElementById("fpsValue").textContent = Number(
      message.fps
    ).toFixed(1);
  }

  async function startCamera() {
    if (
      !navigator.mediaDevices?.getUserMedia ||
      !window.RTCPeerConnection
    ) {
      showMessage(
        "This browser does not support camera streaming. Try a current version of Chrome, Edge, Firefox, or Safari.",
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
      localStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          width: { ideal: 1280, max: 1280 },
          height: { ideal: 720, max: 720 },
          frameRate: { ideal: 24, max: 30 },
        },
      });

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
        const remoteStream = event.streams[0] || new MediaStream([event.track]);
        video.srcObject = remoteStream;
        video.play().catch(() => {
          showMessage("Select play on the processed video to start playback.");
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
        body: JSON.stringify(currentPeer.localDescription),
      });
      const answer = await responseJson(response);
      sessionId = answer.session_id;
      await currentPeer.setRemoteDescription(answer);
      setStatus("Waiting for video", "info");
    } catch (error) {
      const message = error.name === "NotAllowedError"
        ? "Camera permission was denied. Allow camera access and try again."
        : error.name === "NotFoundError"
          ? "No camera was found on this device."
          : error.name === "NotReadableError"
            ? "The camera is busy in another application."
            : error instanceof TypeError
              ? "Could not reach Smart Vision. Check your connection and try again."
              : error.message;
      showMessage(message, "danger");
      await stopCamera();
    }
  }

  async function stopCamera() {
    if (recorder && recorder.state !== "inactive") {
      await stopRecording();
    }
    const oldSessionId = sessionId;
    sessionId = null;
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
    if (peer) {
      peer.close();
      peer = null;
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
    pauseButton.textContent = "Pause";
    paused = false;
    setStatus("Camera stopped");
    document.getElementById("faceCount").textContent = "0";
    document.getElementById("eyeCount").textContent = "0";
    document.getElementById("smileCount").textContent = "0";
    document.getElementById("peakFaceCount").textContent = "0";
    document.getElementById("framesProcessed").textContent = "0";
    document.getElementById("fpsValue").textContent = "0.0";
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
      canvas.toBlob(resolve, "image/jpeg", 0.9)
    );
    if (!blob) {
      showMessage("Could not encode the screenshot.", "danger");
      return;
    }
    const form = new FormData();
    form.append("session_id", sessionId);
    form.append("image", blob, "smart-vision.jpg");
    try {
      await responseJson(await fetch("/detect/api/screenshots/", {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRFToken": csrfToken },
        body: form,
      }));
      showMessage("Screenshot saved to your session.", "success");
    } catch (error) {
      showMessage(error.message, "danger");
    }
  }

  function supportedRecordingType() {
    if (
      !window.MediaRecorder ||
      typeof MediaRecorder.isTypeSupported !== "function"
    ) {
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
    if (!window.MediaRecorder) {
      showMessage("This browser does not support video recording.", "danger");
      return;
    }
    try {
      recorder = new MediaRecorder(
        new MediaStream(videoTracks),
        { mimeType: selectedType[0] }
      );
    } catch {
      showMessage(
        "This browser could not start video recording.",
        "danger"
      );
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
    recordingButton.textContent = "Stop recording";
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
    recordingButton.textContent = "Start recording";
    recordingButton.classList.replace("btn-danger", "btn-outline-danger");
    const duration = Math.max(
      1,
      Math.round((Date.now() - recordingStartedAt) / 1000)
    );
    const type = recorder.mimeType || "video/webm";
    const extension = type.includes("mp4") ? "mp4" : "webm";
    const blob = new Blob(recordingChunks, { type });
    recordingChunks = [];
    if (!blob.size || !sessionId) {
      showMessage("Recording was not saved because the session is no longer active.", "warning");
      return;
    }
    const form = new FormData();
    form.append("session_id", sessionId);
    form.append("duration_seconds", String(duration));
    form.append("video", blob, `smart-vision.${extension}`);
    try {
      await responseJson(await fetch("/detect/api/recordings/", {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRFToken": csrfToken },
        body: form,
      }));
      showMessage("Recording saved to your session.", "success");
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
    pauseButton.textContent = paused ? "Resume" : "Pause";
    sendSettings();
  });
  Object.values(settingsControls).forEach((control) =>
    control.addEventListener("change", sendSettings)
  );
  window.addEventListener("beforeunload", () => {
    if (peer) {
      peer.close();
    }
    if (localStream) {
      localStream.getTracks().forEach((track) => track.stop());
    }
  });
})();
