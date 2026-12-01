"""
End-to-End Tests for Week 5 Sub-task 5.1 — Browser Speech Synthesis Alignment.

Executes the real UnmuteApp methods from static/app.js in Node.js against an
ephemeral HTTP bridge backed by FastAPI TestClient(/api/process-sequence) to
verify window.speechSynthesis speaks the final processed English sentence rather
than raw sign tokens across both ASL and ISL.
"""

import http.server
import json
import os
import shutil
import subprocess
import sys
import threading

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from backend.main import (
    _create_live_sequence_buffer,
    app,
    session_sequence_buffers,
    session_state_lock,
)
from nlp import Token


@pytest.fixture(scope="module")
def process_sequence_bridge():
    """Spin up an ephemeral local HTTP bridge forwarding NLP & sequence endpoints to FastAPI TestClient."""
    client = TestClient(app)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            res = client.get(self.path)
            body = res.content
            self.send_response(res.status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload = json.loads(raw)
            res = client.post(self.path, json=payload)
            body = res.content
            self.send_response(res.status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_app_js_syntax_and_speech_alignment_e2e(process_sequence_bridge):
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js is required to execute frontend speech alignment checks."

    import time as _time
    with session_state_lock:
        seq_buf = _create_live_sequence_buffer(language="ASL")
        now_ts = _time.time()
        seq_buf.add_token(Token(text="I", confidence=0.95, language="ASL", sign_type="letter", timestamp=now_ts))
        seq_buf.add_token(Token(text="GO", confidence=0.92, language="ASL", sign_type="phrase", timestamp=now_ts + 1.5))
        session_sequence_buffers["live_camera_session"] = (seq_buf, now_ts + 1.5)

    app_js_path = os.path.join(REPO_ROOT, "static", "app.js")
    syntax_check = subprocess.run([node_bin, "--check", app_js_path], capture_output=True, text=True)
    assert syntax_check.returncode == 0, f"app.js syntax check failed: {syntax_check.stderr}"

    js_harness = f"""
const assert = require("assert");
const path = require("path");

const spokenUtterances = [];
let canceledCount = 0;

const inspectedSigns = [];
const wsSentMessages = [];

global.document = {{
  addEventListener: () => {{}},
  getElementById: () => null,
  querySelector: () => null,
  querySelectorAll: () => [],
  createElement: () => {{
    const handlers = {{}};
    const el = {{
      style: {{}},
      className: "",
      innerHTML: "",
      textContent: "",
      children: [],
      addEventListener: (evt, fn) => {{ handlers[evt] = fn; }},
      click: () => {{ if (handlers.click) handlers.click(); }},
      appendChild: (c) => {{ el.children.push(c); }},
    }};
    return el;
  }},
}};

global.SpeechSynthesisUtterance = function(text) {{
  this.text = text;
  this.lang = "";
  this.voice = null;
  this.rate = 1.0;
  this.pitch = 1.0;
}};

let mockVoices = [
  {{ name: "Microsoft David", voiceURI: "ms-david", lang: "en-US", default: true, localService: true }},
  {{ name: "Google US English", voiceURI: "google-us", lang: "en-US", default: false, localService: false }},
  {{ name: "Google UK English", voiceURI: "google-uk", lang: "en-GB", default: false, localService: false }},
  {{ name: "Microsoft Heera - English (India)", voiceURI: "ms-heera", lang: "en-IN", default: false, localService: true }},
];
const speechListeners = {{}};

global.window = {{
  speechSynthesis: {{
    getVoices: () => mockVoices,
    addEventListener: (evt, fn) => {{ speechListeners[evt] = fn; }},
    cancel: () => {{ canceledCount += 1; }},
    speak: (utt) => {{
      spokenUtterances.push({{
        text: utt.text,
        lang: utt.lang,
        voiceName: utt.voice ? utt.voice.name : null,
        voiceLang: utt.voice ? utt.voice.lang : null,
      }});
    }},
  }},
}};

const realFetch = global.fetch;
let failFetch = false;
global.fetch = async (url, opts) => {{
  if (failFetch) throw new Error("Simulated offline mode");
  return realFetch("{process_sequence_bridge}" + url, opts);
}};

const {{ UnmuteApp }} = require(path.resolve({json.dumps(app_js_path)}));

function makeButtonStub(active = false) {{
  return {{
    _active: active,
    attrs: {{}},
    classList: {{
      toggle(cls, force) {{
        if (cls === "active") this._owner._active = Boolean(force);
      }},
    }},
    setAttribute(k, v) {{ this.attrs[k] = v; }},
  }};
}}

function makeHeadlessApp() {{
  const app = Object.create(UnmuteApp.prototype);
  app.languageMode = "ASL";
  app.liveSessionId = "live_camera_session";
  app.composedSentence = "";
  app.committedTokens = [];
  app.processedSentence = "";
  app.rawVideoTranscript = "";
  app.processedVideoTranscript = "";
  app.lastSpokenSentence = "";
  app.lastSpokenLanguage = "ASL";
  app.lastSpokenTokensSignature = "";
  app.speechHistory = [];
  app.selectedVoiceURIs = {{}};
  app._sequenceReqCounter = 0;
  app.lastCommittedSignName = null;
  app.lastCommittedConf = 0;
  app.hasCommittedInCurrentHandPresence = false;
  app.videoSegments = [];
  app.ws = {{
    readyState: 1,
    send: (msg) => {{ wsSentMessages.push(JSON.parse(msg)); }},
  }};
  app.btnLangAsl = makeButtonStub(true);
  app.btnLangAsl.classList._owner = app.btnLangAsl;
  app.btnLangIsl = makeButtonStub(false);
  app.btnLangIsl.classList._owner = app.btnLangIsl;
  app.voiceLocaleBadge = {{ textContent: "" }};
  app.voiceSelect = {{
    value: "",
    _children: [],
    set innerHTML(v) {{ if (v === "") this._children = []; }},
    appendChild(c) {{ this._children.push(c); }},
  }};
  app.composedTextEl = {{ textContent: "" }};
  app.processedSentenceRow = {{ style: {{ display: "none" }} }};
  app.processedSentenceText = {{ textContent: "" }};
  app.liveSubtitleOverlay = {{ style: {{ display: "none" }} }};
  app.liveSubtitleText = {{ textContent: "", style: {{ borderColor: "" }} }};
  app.tokenStreamChips = {{
    _children: [],
    set innerHTML(v) {{ if (v === "") this._children = []; }},
    appendChild(c) {{ this._children.push(c); }},
  }};
  app.uploadDropzone = {{ style: {{ display: "block" }} }};
  app.processingPanel = {{ style: {{ display: "none" }} }};
  app.videoPreviewWrapper = {{ style: {{ display: "none" }} }};
  app.videoPlayerActions = {{ style: {{ display: "none" }} }};
  app.videoFullTranscript = {{ textContent: "" }};
  app.videoRawGlosses = {{ textContent: "", style: {{ display: "none" }} }};
  app.overlaySubText = {{ textContent: "", style: {{ display: "none", borderColor: "" }} }};
  app.segmentsList = {{ innerHTML: "" }};
  app.videoFileInput = {{ value: "" }};
  app.uploadedVideoPlayer = {{
    currentTime: 1.0,
    paused: false,
    src: "",
    playCount: 0,
    pause() {{ this.paused = true; }},
    play() {{ this.paused = false; this.playCount += 1; return Promise.resolve(); }},
  }};
  app.openInspectorModal = (s) => {{ inspectedSigns.push(s); }};
  return app;
}}

(async () => {{
  const freshApp = makeHeadlessApp();
  const emptyReplayed = await freshApp.replaySpeech();
  assert.strictEqual(emptyReplayed, false);
  assert.strictEqual(spokenUtterances.length, 0);

  const app = makeHeadlessApp();

  // Verify backend session initially holds seeded tokens before Clear
  const preClearSeq = await (await realFetch("{process_sequence_bridge}/api/sequence/live_camera_session")).json();
  assert.deepStrictEqual(preClearSeq.sequence_texts, ["I", "GO"]);

  // 1. ASL sequence speaks grammatical English sentence & updates live UI + HUD subtitles
  app.accumulateSign("I", "alphabet", 0.94);
  app.accumulateSign("GO", "phrase", 0.91);
  app.accumulateSign("HOME", "phrase", 0.90);
  app.accumulateSign("YESTERDAY", "dynamic", 0.93);
  await app.speakComposedText();

  assert.strictEqual(spokenUtterances.length, 1);
  assert.strictEqual(spokenUtterances[0].text, "I went home yesterday.");
  assert.strictEqual(spokenUtterances[0].lang, "en-US");
  assert.strictEqual(spokenUtterances[0].voiceLang, "en-US");
  assert.strictEqual(spokenUtterances[0].voiceName, "Microsoft David");
  assert.strictEqual(app.lastSpokenSentence, "I went home yesterday.");

  // Sub-task 5.2 UI assertions: live subtitle pill + processed sentence row + 5-finger clickable chips
  assert.strictEqual(app.processedSentenceRow.style.display, "flex");
  assert.strictEqual(app.processedSentenceText.textContent, "I went home yesterday.");
  assert.strictEqual(app.liveSubtitleOverlay.style.display, "block");
  assert.strictEqual(app.liveSubtitleText.textContent, "I went home yesterday.");
  assert.strictEqual(app.liveSubtitleText.style.borderColor, "#ff9f1c"); // dynamic Thumb Amber
  assert.strictEqual(app.tokenStreamChips._children.length, 4);
  assert.strictEqual(app.tokenStreamChips._children[0].style.color, "#00f0ff"); // letter Index Cyan
  assert.strictEqual(app.tokenStreamChips._children[1].style.color, "#20bf6b"); // phrase Middle Emerald
  app.tokenStreamChips._children[2].click();
  assert.deepStrictEqual(inspectedSigns, ["HOME"]);

  // Sub-task 5.3: ASL Replay -> Clear resets frontend + backend buffers -> History Replay re-speaks ASL sentence
  const replayedActiveAsl = await app.replaySpeech();
  assert.strictEqual(replayedActiveAsl, true);
  assert.strictEqual(spokenUtterances[1].text, "I went home yesterday.");
  assert.strictEqual(spokenUtterances[1].lang, "en-US");

  const cancelsBeforeClear = canceledCount;
  await app.clearComposedText();
  assert.ok(canceledCount > cancelsBeforeClear);
  assert.strictEqual(app.composedSentence, "");
  assert.strictEqual(app.committedTokens.length, 0);
  assert.strictEqual(app.processedSentence, "");
  assert.strictEqual(app.liveSubtitleOverlay.style.display, "none");
  assert.strictEqual(app.processedSentenceRow.style.display, "none");
  assert.strictEqual(app.tokenStreamChips._children.length, 0);
  assert.ok(wsSentMessages.some(m => m.type === "clear_sequence" && m.language === "ASL"));

  const postClearSeq = await (await realFetch("{process_sequence_bridge}/api/sequence/live_camera_session")).json();
  assert.deepStrictEqual(postClearSeq.sequence_texts, []);
  assert.strictEqual(postClearSeq.processed_sentence, "");

  const replayedHistoryAsl = await app.replaySpeech();
  assert.strictEqual(replayedHistoryAsl, true);
  assert.strictEqual(spokenUtterances[2].text, "I went home yesterday.");
  assert.strictEqual(spokenUtterances[2].lang, "en-US");

  // 2. Transient draft replacement keeps committedTokens aligned before TTS
  app.accumulateSign("H", "alphabet", 0.85);
  app.lastCommittedSignName = "H";
  app.replaceLastCommittedWord("I LOVE YOU", 0.97, "phrase");
  await app.speakComposedText();
  assert.strictEqual(spokenUtterances[3].text, "I love you.");
  assert.strictEqual(app.processedSentenceText.textContent, "I love you.");

  // 3. ISL mode switches utterance lang metadata to en-IN & supports direct Replay + Clear + History Replay
  await app.clearComposedText();
  app.languageMode = "ISL";
  app.accumulateSign("NAMASKAR", "phrase", 0.93);
  app.accumulateSign("I", "alphabet", 0.91);
  app.accumulateSign("YOU", "phrase", 0.90);
  app.accumulateSign("HELP", "dynamic", 0.95);
  await app.replaySpeech();
  assert.strictEqual(spokenUtterances[4].text, "Namaste, I will help you.");
  assert.strictEqual(spokenUtterances[4].lang, "en-IN");

  await app.clearComposedText();
  const postIslClearSeq = await (await realFetch("{process_sequence_bridge}/api/sequence/live_camera_session")).json();
  assert.strictEqual(postIslClearSeq.language, "ISL");
  assert.deepStrictEqual(postIslClearSeq.sequence_texts, []);

  await app.replaySpeech();
  assert.strictEqual(spokenUtterances[5].text, "Namaste, I will help you.");
  assert.strictEqual(spokenUtterances[5].lang, "en-IN");

  // 4. Video transcript, overlay subtitle (5-finger colors), Video Replay & resetVideoMode
  app.languageMode = "ASL";
  app.videoSegments = [
    {{ start_time: 0.5, end_time: 2.0, text: "I", confidence: 0.9, sign_type: "alphabet" }},
    {{ start_time: 2.5, end_time: 4.0, text: "HELP", confidence: 0.9, sign_type: "phrase" }},
    {{ start_time: 4.5, end_time: 6.0, text: "YOU", confidence: 0.9, sign_type: "phrase" }},
    {{ start_time: 6.5, end_time: 8.0, text: "TOMORROW", confidence: 0.9, sign_type: "phrase" }},
  ];
  app.videoFullTranscript.textContent = "I HELP YOU TOMORROW";
  await app.speakVideoTranscript();
  assert.strictEqual(spokenUtterances[6].text, "I will help you tomorrow.");
  app.processedVideoTranscript = "I will help you tomorrow.";
  app.updateVideoSubtitleOverlay();
  assert.strictEqual(app.overlaySubText.textContent, "I");
  assert.strictEqual(app.overlaySubText.style.borderColor, "#00f0ff");
  app.uploadedVideoPlayer.currentTime = 2.1; // gap between segments shows consolidated sentence
  app.updateVideoSubtitleOverlay();
  assert.strictEqual(app.overlaySubText.textContent, "I will help you tomorrow.");
  assert.strictEqual(app.overlaySubText.style.borderColor, "#20bf6b");

  await app.replayVideoTranscript();
  assert.strictEqual(app.uploadedVideoPlayer.currentTime, 0);
  assert.strictEqual(app.uploadedVideoPlayer.playCount, 1);
  assert.strictEqual(spokenUtterances[7].text, "I will help you tomorrow.");

  app.resetVideoMode();
  assert.deepStrictEqual(app.videoSegments, []);
  assert.strictEqual(app.processedVideoTranscript, "");
  assert.strictEqual(app.overlaySubText.style.display, "none");

  // 5. Offline graceful fallback when NLP backend cannot be reached
  await app.clearComposedText({{ clearHistory: true }});
  failFetch = true;
  app.accumulateSign("HELLO", "phrase", 0.95);
  await app.speakComposedText();
  assert.strictEqual(spokenUtterances[8].text, "HELLO");
  assert.ok(canceledCount >= 9);

  // 6. Sub-task 5.4: Localized voice selection (en-US vs en-IN) & live setLanguageMode switcher
  failFetch = false;
  await app.clearComposedText({{ clearHistory: true }});
  assert.strictEqual(app.getSpeechLocale("ASL"), "en-US");
  assert.strictEqual(app.getSpeechLocale("ISL"), "en-IN");

  // Populate voice dropdown and test active switch from ASL -> ISL while tokens & video are present
  app.languageMode = "ASL";
  app.populateVoiceOptions();
  assert.strictEqual(app.voiceLocaleBadge.textContent, "Speech: en-US (ASL) • Microsoft David");
  assert.strictEqual(app.voiceSelect._children.length, 5); // Auto + 4 en-* voices

  app.accumulateSign("NAMASKAR", "phrase", 0.92);
  app.accumulateSign("I", "alphabet", 0.91);
  app.accumulateSign("YOU", "phrase", 0.90);
  app.accumulateSign("HELP", "dynamic", 0.95);
  await app.setLanguageMode("ISL");
  assert.strictEqual(app.languageMode, "ISL");
  assert.strictEqual(app.btnLangAsl._active, false);
  assert.strictEqual(app.btnLangIsl._active, true);
  assert.ok(app.voiceLocaleBadge.textContent.includes("en-IN (ISL)"));
  assert.ok(wsSentMessages.some(m => m.type === "config" && m.language === "ISL"));
  assert.strictEqual(app.processedSentenceText.textContent, "Namaste, I will help you.");

  // Speaking under ISL selects exact en-IN voice rather than default en-US voice
  await app.speakComposedText();
  assert.strictEqual(spokenUtterances[9].text, "Namaste, I will help you.");
  assert.strictEqual(spokenUtterances[9].lang, "en-IN");
  assert.strictEqual(spokenUtterances[9].voiceLang, "en-IN");
  assert.strictEqual(spokenUtterances[9].voiceName, "Microsoft Heera - English (India)");

  // User explicit voice preference override for en-US
  app.selectedVoiceURIs["en-US"] = "google-us";
  await app.setLanguageMode("ASL");
  assert.strictEqual(app.voiceSelect.value, "google-us");
  await app.speakComposedText();
  assert.strictEqual(spokenUtterances[10].lang, "en-US");
  assert.strictEqual(spokenUtterances[10].voiceName, "Google US English");

  // Graceful fallback when browser returns no voices yet (voices loading asynchronously)
  mockVoices = [];
  app.populateVoiceOptions();
  await app.setLanguageMode("ISL");
  await app.speakComposedText();
  assert.strictEqual(spokenUtterances[11].lang, "en-IN");
  assert.strictEqual(spokenUtterances[11].voiceName, null);

  console.log("JS_SPEECH_ALIGNMENT_OK");
}})().catch((err) => {{
  console.error(err);
  process.exitCode = 1;
}});
"""

    res = subprocess.run([node_bin, "-e", js_harness], capture_output=True, text=True)
    with session_state_lock:
        session_sequence_buffers.pop("live_camera_session", None)
    assert res.returncode == 0, f"Node speech harness failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"
    assert "JS_SPEECH_ALIGNMENT_OK" in res.stdout
