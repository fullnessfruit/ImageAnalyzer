# ImageAnalyzer

Local image analysis API server called from a Chrome extension. Answers four questions about an image:
OCR list matching, real-person face identification, anime character identification, anime costume
identification. Full-text extraction, scene understanding, and silhouette identification are outside
the current functionality. Real-person identity from body-only images is not implemented; see
BodyIdentityResearch.md for the tested approaches and the reason it cannot be estimated from the
current reference set.

## Tech Stack
- The C++20 engine runs ONNX sessions, tensor conversion, CTC scoring and gallery matching. Node.js 24+ and TypeScript manage the worker, image regions, Sharp, the HTTP API and `node:sqlite`.
- **OCR**: PaddleOCR DBNet detection + multilingual PP-OCRv5 mobile (`v5`), Japanese (`ja`), and Korean (`ko`) CTC recognition, ONNX
- **Vision**: InsightFace SCRFD + ArcFace R50 / GlintR100 (real faces), deepghs YOLOv8 detectors + CCIP (anime),
  SmilingWolf WD-Tagger v3 (character names + clothing tags)

## Key Commands
```bash
setup.bat                            # First run: deps, dirs, ONNX download (~1.04 GiB). ./setup.sh on POSIX
npm run server                       # Start analysis server (port 3000)
server.bat                           # Windows full-analysis broker worker
server_local.bat                     # Full worker against the local broker
server_shutdown.bat                  # Full worker with timed Windows shutdown
npm run server:ocr                   # HTTP server, OCR only (no vision models). Manual curl API; no .bat launcher
npm run worker                       # Outbound OCR worker. Use server-ocr.bat on Windows
npm run dev                          # Dev mode with auto-reload
npm run register:all                 # Register face + character + costume galleries
npm run candidates -- --list         # Review collected crops that are waiting for approval
npm run analyze -- sample/           # Analyze file/folder without the server (same code path)
npm run ocr:samples                  # Check labeled OCR presence/absence images
npm run tags -- sample/image.jpg     # Dump WD-Tagger raw probabilities
npm run detect -- sample/image.jpg   # Dump detection boxes and face landmarks
npm run search-strings -- --list     # Manage searchStrings.tsv
```
`register:faces` / `register:characters` / `register:costumes` register a single kind. `candidates` also
takes `--promote <kind> <name>` and `--clear [kind] [name]`, where kind is `face`, `character`, or
`costume`.

## Architecture
- **The caller owns the search list.** `POST /analyze` takes it as the multipart field
  `searchStrings` (TSV text); `searchStrings.tsv` on disk is only the fallback for manual runs.
  A caller whose keywords change (the Chrome extension) must send them, otherwise "not in the
  list" and "in the list but unreadable" are indistinguishable in the answer.
- **OCR-only mode** (`--ocr-only` / `IMAGEANALYZER_OCR_ONLY=1`) skips downloading and loading
  the seven vision models. Detectors are null-safe, so `analyzeImage` still runs and simply
  returns empty faces/facesWeak/characters/charactersWeak/costumes.
- `npm run worker` opens an authenticated outbound session. It prefers direct QUIC (ALPN `aa-stream-v1`) and retains TCP or WebSocket when QUIC is unavailable. The worker waits for events, reports results immediately and applies queue deltas. `server.bat` enables full analysis. OCR-only mode leaves the gallery closed.
- **OCR is keyword spotting, not reading.** Search strings are scored directly against the CTC
  probability lattice; there is no full-text assembly and no substring comparison. Per-position
  alternative character sets absorb kana/width/case variation and OCR confusions.
- **Every model that can represent the search string is scored; the highest raw score is considered.** Script does not pick
  the model, because han characters are shared and dictionary coverage is not the same thing as
  training language. Models whose dictionary cannot represent the string are skipped, since their
  score is provably zero, avoiding unnecessary inference. Short kana hits can be rejected when a
  stronger one-character rival is observed in the same strip. No language detection on the image.
- **CLIP is not used.** Its space clusters by art style, not identity.
- Real faces require 5-point landmark alignment before ArcFace; unaligned crops are out of distribution.
- Borderline ArcFace face matches require the independent GlintR100 model to rank the same registered
  person first. Both models use approved face photos; no per-error gallery of wrong faces is maintained.
- **Faces are reported in two bands.** `faces` clears the `face` threshold and confirms identity,
  including some printed faces; `facesWeak` falls between `faceWeak` and `face`, including photos-of-photos and
  unusual poses. Never auto-decide on `facesWeak`.
- **Characters are reported only when already registered.** CCIP is the identity axis and matches from
  a single reference image. WD-Tagger is an auxiliary signal whose fixed vocabulary does not cover
  recent characters, so tagger names pass only if the gallery already holds them. Tagger-only names
  are review-only `charactersWeak`; only CCIP-confirmed characters are collected as candidates.
- Costumes are IDF-weighted clothing-tag vectors with the head masked, so matching is invariant to art
  style and to who is wearing the outfit.
- Thresholds are per-model and not mutually comparable; matches must also clear a top-1 vs top-2 margin.
- **Nothing is auto-registered.** Confirmed crops are written to `data/_candidates/<kind>/<name>/` for
  human review; a gallery changes only after `candidates --promote` followed by a `register` run.
  Auto-registration would let a wrong entry silently alter later matches with no way to see which entry
  caused it.
- All ONNX models load once at startup and are auto-downloaded on first run. No model training required.

## Important Files
- `config.json`: thresholds, margins, OCR settings, character name aliases, candidate collection limits
- `searchStrings.tsv`: one list per line; tab-separated parts are AND, lines are OR
- `server/src/ocr.ts`: detection, strip building, batched recognition, CTC keyword scoring
- `server/native/` holds the C++ Node-API module. Rebuild it with `npm run build:native` after changing native sources.
- `server/src/native-runtime.ts` loads sessions and cancels active inference. `server/src/inference.ts` prepares regions and decodes model outputs.
- `server/src/analyze.ts`: orchestration shared by the server and the CLI
- `server/src/matching.ts`: identity centroid/max scoring or per-outfit max scoring with margin rejection
- `server/src/candidates.ts`: candidate crop collection, dedup, and per-name caps
- `server/src/db.ts`: SQLite; `embeddings` is the approved gallery and `candidates` is the pending
  review queue; `kind` × `space` keeps embedding spaces from being compared
- `server/src/model-downloader.ts`: HuggingFace redirect handling and GlintR100 checksum verification
- `server/src/index.ts`: HTTP layer only
- `server/src/worker.ts` handles assigned jobs. `worker-connection.js` and `broker-socket.js` handle persistent transport and reconnection.
- `server/src/config.ts`: config.json loader shared by the server, the CLI and the worker
- `server/src/analysis-log.ts`: persistent per-image UTC request and result logs in `log/`
- `BodyIdentityResearch.md`: body-only identity methods, local test results, and conditions for revisiting the task

## Detailed Documentation

`Document.md` - the document that records the **intent**, **logic**, **system description**, and
**important architectural decisions** of every file, class, and function.
Before beginning any work for the first time, read all of `Document.md` first.
Before beginning work, always read `## Document Editing Principles` and `## Programming Work Principles`
in `Document.md` and strictly comply with them.
The Document Editing Principles and Programming Work Principles in that document are principles that
must be followed, but every other part is never a description of constraint specifications that the
current code must satisfy. It is documentation reflecting the content of the code so that AI can
understand the code quickly, and whenever the content of the code changes it must always be revised to
reflect the latest state of the code.
