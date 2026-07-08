(function () {
    "use strict";

    function writeString(view, offset, str) {
        for (var i = 0; i < str.length; i++) {
            view.setUint8(offset + i, str.charCodeAt(i));
        }
    }

    function encodeWavPcm16(samples, sampleRate) {
        var n = samples.length;
        var dataSize = n * 2;
        var buffer = new ArrayBuffer(44 + dataSize);
        var view = new DataView(buffer);
        writeString(view, 0, "RIFF");
        view.setUint32(4, 36 + dataSize, true);
        writeString(view, 8, "WAVE");
        writeString(view, 12, "fmt ");
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true);
        view.setUint16(22, 1, true);
        view.setUint32(24, sampleRate, true);
        view.setUint32(28, sampleRate * 2, true);
        view.setUint16(32, 2, true);
        view.setUint16(34, 16, true);
        writeString(view, 36, "data");
        view.setUint32(40, dataSize, true);
        var offset = 44;
        for (var i = 0; i < n; i++, offset += 2) {
            var s = Math.max(-1, Math.min(1, samples[i]));
            view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        }
        return new Blob([buffer], { type: "audio/wav" });
    }

    function mergeFloat32(chunks) {
        var len = chunks.reduce(function (a, b) {
            return a + b.length;
        }, 0);
        var out = new Float32Array(len);
        var pos = 0;
        chunks.forEach(function (c) {
            out.set(c, pos);
            pos += c.length;
        });
        return out;
    }

    var dropzone = document.getElementById("dropzone");
    var input = document.getElementById("audio-input");
    var label = document.getElementById("file-label");
    var submit = document.getElementById("submit-upload");
    var form = document.getElementById("upload-form");
    var btnStart = document.getElementById("btn-record-start");
    var btnStop = document.getElementById("btn-record-stop");
    var timerEl = document.getElementById("record-timer");
    var statusEl = document.getElementById("record-status");

    if (!dropzone || !input || !label || !submit) {
        return;
    }

    var recording = false;
    var audioCtx = null;
    var mediaStream = null;
    var sourceNode = null;
    var processor = null;
    var gainNode = null;
    var pcmChunks = [];
    var timerId = null;
    var startedAt = 0;

    function setFile(file) {
        if (!file) {
            label.textContent = "No file selected";
            label.classList.remove("has-file");
            submit.disabled = true;
            return;
        }
        label.textContent = file.name + " (" + Math.round(file.size / 1024) + " KB)";
        label.classList.add("has-file");
        submit.disabled = false;
        if (statusEl) {
            statusEl.textContent = "";
        }
    }

    function formatMs(ms) {
        var s = Math.floor(ms / 1000);
        var m = Math.floor(s / 60);
        s = s % 60;
        return (m < 10 ? "0" : "") + m + ":" + (s < 10 ? "0" : "") + s;
    }

    function stopTimer() {
        if (timerId) {
            clearInterval(timerId);
            timerId = null;
        }
    }

    function cleanupRecording() {
        recording = false;
        stopTimer();
        if (processor) {
            try {
                processor.disconnect();
            } catch (e) {}
            processor = null;
        }
        if (gainNode) {
            try {
                gainNode.disconnect();
            } catch (e) {}
            gainNode = null;
        }
        if (sourceNode) {
            try {
                sourceNode.disconnect();
            } catch (e) {}
            sourceNode = null;
        }
        if (mediaStream) {
            mediaStream.getTracks().forEach(function (t) {
                t.stop();
            });
            mediaStream = null;
        }
        if (audioCtx && audioCtx.state !== "closed") {
            audioCtx.close();
        }
        audioCtx = null;
        pcmChunks = [];
        if (btnStart) {
            btnStart.disabled = false;
        }
        if (btnStop) {
            btnStop.disabled = true;
        }
        if (timerEl) {
            timerEl.textContent = "00:00";
        }
    }

    function attachWavBlob(blob) {
        var name = "recording_" + Date.now() + ".wav";
        var file = new File([blob], name, { type: "audio/wav" });
        var dt = new DataTransfer();
        dt.items.add(file);
        input.files = dt.files;
        setFile(file);
        if (statusEl) {
            statusEl.textContent = "Recording ready — click “Save to server”.";
        }
    }

    if (btnStart && btnStop) {
        btnStart.addEventListener("click", function () {
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                if (statusEl) {
                    statusEl.textContent = "Microphone access is not supported in this browser.";
                }
                return;
            }
            statusEl.textContent = "Requesting microphone…";
            navigator.mediaDevices
                .getUserMedia({ audio: true })
                .then(function (stream) {
                    pcmChunks = [];
                    mediaStream = stream;
                    var AC = window.AudioContext || window.webkitAudioContext;
                    audioCtx = new AC();
                    sourceNode = audioCtx.createMediaStreamSource(stream);
                    processor = audioCtx.createScriptProcessor(4096, 1, 1);
                    gainNode = audioCtx.createGain();
                    gainNode.gain.value = 0;
                    processor.onaudioprocess = function (e) {
                        if (!recording) {
                            return;
                        }
                        var ch = e.inputBuffer.getChannelData(0);
                        pcmChunks.push(new Float32Array(ch));
                    };
                    recording = true;
                    sourceNode.connect(processor);
                    processor.connect(gainNode);
                    gainNode.connect(audioCtx.destination);
                    startedAt = Date.now();
                    btnStart.disabled = true;
                    btnStop.disabled = false;
                    if (statusEl) {
                        statusEl.textContent = "Recording…";
                    }
                    timerId = setInterval(function () {
                        if (timerEl) {
                            timerEl.textContent = formatMs(Date.now() - startedAt);
                        }
                    }, 250);
                })
                .catch(function (err) {
                    if (statusEl) {
                        statusEl.textContent =
                            "Could not access microphone: " + (err && err.message ? err.message : String(err));
                    }
                });
        });

        btnStop.addEventListener("click", function () {
            if (!recording || !audioCtx) {
                cleanupRecording();
                return;
            }
            recording = false;
            stopTimer();
            var sampleRate = audioCtx.sampleRate;
            var merged = mergeFloat32(pcmChunks);
            cleanupRecording();
            if (merged.length === 0) {
                if (statusEl) {
                    statusEl.textContent = "No audio captured.";
                }
                return;
            }
            var blob = encodeWavPcm16(merged, sampleRate);
            attachWavBlob(blob);
        });
    }

    dropzone.addEventListener("click", function () {
        input.click();
    });

    dropzone.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            input.click();
        }
    });

    input.addEventListener("change", function () {
        var file = input.files && input.files[0];
        setFile(file);
    });

    ["dragenter", "dragover"].forEach(function (ev) {
        dropzone.addEventListener(ev, function (e) {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add("is-dragover");
        });
    });

    ["dragleave", "drop"].forEach(function (ev) {
        dropzone.addEventListener(ev, function (e) {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove("is-dragover");
        });
    });

    dropzone.addEventListener("drop", function (e) {
        var files = e.dataTransfer && e.dataTransfer.files;
        if (!files || !files.length) {
            return;
        }
        var f = files[0];
        if (!f.name.toLowerCase().endsWith(".wav")) {
            if (statusEl) {
                statusEl.textContent = "Please drop a .wav file.";
            }
            return;
        }
        var dt = new DataTransfer();
        dt.items.add(f);
        input.files = dt.files;
        setFile(f);
    });

    if (form) {
        form.addEventListener("submit", function () {
            submit.disabled = true;
        });
    }
})();
