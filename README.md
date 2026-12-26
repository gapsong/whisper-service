# whisper-service

Local speech-to-text for push-to-talk dictation on Apple Silicon.
It runs OpenAI's whisper `large-v3-turbo` on the Mac's own GPU via [MLX](https://github.com/ml-explore/mlx) and answers in about 0.2 seconds.
No cloud, no account, no other machine - dictation keeps working offline (see [Privacy](#privacy)).

It is the backend for [mac-voice-dictation](https://github.com/gapsong/mac-voice-dictation): hold a key, speak, release, and the text appears at your cursor in any app.

## Quick start

You need a Mac with Apple Silicon (M1 or newer) and about 3.5 GB of free disk.
Git, Homebrew and the Xcode Command Line Tools are not needed.
Paste this line into Terminal:

```sh
cd ~ && curl -fsSL https://github.com/gapsong/whisper-service/archive/refs/heads/main.tar.gz | tar xz && mv whisper-service-main whisper-service && whisper-service/scripts/install.sh
```

The script installs [uv](https://docs.astral.sh/uv/) if it is missing (with Homebrew if you have it, else with uv's official installer).
uv then installs Python 3.12 and the dependencies (~1.3 GB).
The script sets the server up to start at login and downloads the model once (~1.6 GB).
This takes several minutes and ends with `==> ready: whisper-service answers on http://127.0.0.1:9876`.
Then install the [Mac app](https://github.com/gapsong/mac-voice-dictation). It finds the server on its own.

- Keep the folder at `~/whisper-service`. The login item starts the server from there, so moving or deleting the folder stops it.
- A `Failed to patch the install name` warning from uv is harmless.
- macOS shows "App Background Activity: “python” can run in the background".
  **System Settings → General → Login Items & Extensions** lists `python` as an item from an unidentified developer.
  That is this server. Leave it on.
- To update, run `rm -rf ~/whisper-service`, then the same line again.
  The model in `~/.cache/huggingface` and your dictionary in `~/.config/whisper-service` stay.

With Git you can use `git clone https://github.com/gapsong/whisper-service.git` and `whisper-service/scripts/install.sh` instead, and update with `git pull && scripts/install.sh`.
On a Mac without the Command Line Tools, `git` only opens their installer (sometimes behind Terminal), so use the line above there.

The server listens on `http://127.0.0.1:9876` only, so nothing outside your Mac can reach it.

## Privacy

- The server listens on `127.0.0.1` only; nothing outside your Mac can reach it.
- Your audio and the text never leave your Mac.
- The server stores no audio. If the app sends what the Mac played (for music cancellation), that reference is processed in memory for this one request only and never written anywhere; the log gets numbers only (no text, no audio).
- No account, no telemetry (`HF_HUB_DISABLE_TELEMETRY=1`).
- The only network access is during install: uv, Python and the Python packages, and the model (from Hugging Face).
- After that it works fully offline. The server runs with `HF_HUB_OFFLINE=1` and loads the model from `~/.cache/huggingface` without asking Hugging Face for updates, also when it wakes up after an idle unload.

## Numbers

Measured on a MacBook Pro M5 Pro (48 GB):

| What | Time |
| --- | --- |
| Transcribe 4.4 s of German speech | 0.18 - 0.20 s |
| Wake up after a break (load model + warm-up) | 0.5 - 0.7 s |
| A tap without speech | 0.02 - 0.06 s, returns nothing |
| Subtract music from a 25 s hold | 0.10 s |
| Memory while loaded / asleep | 2.7 GB / 0.17 GB |

The app wakes the server the moment the dictation key goes down, so the wake-up happens while you are still speaking.

## How it works

**Only speech reaches whisper.**
Whisper invents text for audio without speech.
A silent tap, room noise or a long pause comes back as "Vielen Dank." or "Thanks for watching!" - and whisper reports that with full confidence (`no_speech_prob` 0.0 on large-v3-turbo), so it cannot catch it itself.
Loudness cannot catch it either: a key click is almost as loud as speech.
[Silero VAD](https://github.com/snakers4/silero-vad) (voice activity detection) can.
On silence, room noise and key clicks it stayed at or below 0.38; on normal, quiet and noisy speech and a single short "Ja." it reached 0.96 - 1.00.
So `app/vad.py` first cuts every recording down to the speech:

- nobody spoke: the server answers with empty text at once, and whisper never runs
- silence before and after the speech is removed
- pauses longer than 0.7 s are shortened to 0.3 s

Whisper only ever sees speech, so it has no silence to fill.
Saying "Vielen Dank" still works - only silence is blocked.

**Music from the Mac's own speakers is subtracted.**
With music playing on the built-in speakers, the mic hears the song and whisper writes down its lyrics instead of your sentence.
The app can send what the Mac played during the hold as a second channel (see [API](#api)).
`app/echo.py` then finds the speaker-to-mic delay (cross-correlation, 0 - 500 ms), fits the echo path by least squares in 4-second windows (the speaker DSP keeps changing its gain) and subtracts it before the VAD runs.
On two real recordings (MacBook speakers and mic, music about as loud as the voice) the music dropped by 10.5 - 15.6 dB; whisper returned nothing usable without it (2/2) and the German sentence with it (2/2).
It is skipped when nothing played (below -60 dBFS) or the mic does not hear the music (headphones: correlation below 0.15), and if subtracting would not lower the level, the original mic goes to whisper - it never makes a dictation worse.

**Asleep until needed.**
The model takes no memory until the app asks for it.
After 30 minutes without dictation it is unloaded again.

**Fast from the first word.**
MLX compiles its GPU kernels on first use, which made the first request after a load take 2.7 s instead of 0.2 s.
Loading therefore ends with a short dummy run, so that cost is paid while you are still speaking.

**One worker thread for the model.**
MLX ties its GPU stream to the thread that created it, so loading, transcribing and unloading all run on one dedicated thread (`app/engine.py`).
Requests from several apps queue up one after another, which is what a single GPU wants.

## API

Any client can use it; the protocol is three plain HTTP calls.

| Endpoint | Method | Notes |
| --- | --- | --- |
| `/health` | GET | `{"model", "state", "ready"}`; `state` is `sleeping` or `ready`. |
| `/start` | POST | Starts loading the model and returns the same body at once. |
| `/transcribe` | POST | Body: 16 kHz mono 16-bit WAV; header `X-Language: de`, `en` or `auto` -> `{"text", "language", "ms", "echo"}`. |
| `/dictionary` | GET / PUT | Read or update custom words (`initial_prompt`) and exact replacements: `{"words": [...], "replacements": {...}}`. Stored in `~/.config/whisper-service/dictionary.json` (auto-reloaded on file changes). |

A client calls `/start` when recording begins, polls `/health` until `ready`, then sends the audio.
While the model is still loading, `/transcribe` answers HTTP 503, so a client can simply retry.
Audio in any other format is refused with HTTP 400 rather than guessed at.

To have the music the Mac plays subtracted, send header `X-Echo-Reference: system-output` and a **2-channel** 16 kHz 16-bit WAV: channel 0 the mic, channel 1 the system output (mono mix), both starting at the same moment (an offset of up to 500 ms is found by the server).
Stereo without that header, or the header with a mono body, is refused with HTTP 400.
Every answer reports what happened in `echo`:

```json
"echo": {"applied": true, "reason": "cancelled", "reduction_db": 9.6, "lag_ms": 110.6}
```

`reason` is `cancelled`, `silent_reference` (nothing played), `no_echo_found` (the mic does not hear it, e.g. headphones), `no_gain` (subtracting did not lower the level, so the original mic was used) or `not_sent` (mono request).
`reduction_db` is how much quieter the mic got where the reference plays (speech included), `lag_ms` the delay found; both are `null` when not measured.

Try it by hand:

```sh
curl -X POST http://127.0.0.1:9876/start
curl -X POST -H 'Content-Type: audio/wav' -H 'X-Language: de' \
     --data-binary @tests/fixtures/speech_message.wav http://127.0.0.1:9876/transcribe
```

Clients that speak this protocol:

- [mac-voice-dictation](https://github.com/gapsong/mac-voice-dictation) - macOS menu-bar app
- [linux-voice-dictation](https://github.com/gapsong/linux-voice-dictation) - Linux / Wayland daemon (needs the server reachable over the network)

## Troubleshooting

| Problem | Fix |
| --- | --- |
| Is it running? | `curl http://127.0.0.1:9876/health`; `"state":"sleeping"` is normal after 30 idle minutes |
| Something fails | read `~/Library/Logs/whisper-service.log` |
| Log says `is not downloaded and HF_HUB_OFFLINE is set` | the model was deleted from `~/.cache/huggingface`; run `~/whisper-service/scripts/install.sh` to download it again |
| Output in English although the language is German | fixed in this version: whisper now decodes greedily only (no sampling fallback, which drifted into an English translation on noisy audio) and the dictionary prompt starts with `Diktat auf Deutsch:`; each request logs its decode numbers (no text) |
| Restart it | `~/whisper-service/scripts/install.sh` (safe to run any time) |
| Update | see [Quick start](#quick-start) |
| Remove it | `~/whisper-service/scripts/uninstall.sh`, then delete the folder; the model lives in `~/.cache/huggingface` |

## Development

```sh
uv run pytest
```

The tests replace whisper with a fake, so they run in about two seconds without a GPU; the VAD runs for real on recorded speech (`tests/fixtures/`).
They cover the whole protocol, and that silence, noise and key clicks never reach whisper while normal, quiet and short speech always does.

Run the server in the foreground:

```sh
uv run uvicorn --factory app.server:create_default_app --host 127.0.0.1 --port 9876
```

`WHISPER_MODEL` (any [mlx-community whisper model](https://huggingface.co/mlx-community), downloaded on first use, or a local model directory), `WHISPER_IDLE_UNLOAD_SECONDS`, and `WHISPER_DICTIONARY_PATH` change the model, idle timeout, and dictionary file path.

```
app/audio.py         WAV bytes -> float samples, strict 16 kHz / 16-bit
app/dictionary.py    custom words (initial_prompt) and word-boundary replacements
app/echo.py          subtract the music the Mac played (X-Echo-Reference)
app/vad.py           keep only the speech (Silero VAD); empty if nobody spoke
app/model_source.py  model repo -> local directory; downloads only if not cached
app/engine.py        sleeping / loading / ready, idle unload, the worker thread
app/decoding.py      greedy decoding, prompt per language, repetition-loop guard
app/mlx_backend.py   whisper on MLX (load, unload, transcribe)
app/server.py        the HTTP API (FastAPI)
scripts/install.sh   install, update and restart the LaunchAgent
tests/               API, audio, echo, VAD, decoding and offline model loading tests
```

## License

[MIT](LICENSE).
