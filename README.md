# ImageAnalyzer

Local API server for image analysis. Accepts an image and answers four questions, designed to be
called from a Chrome extension:

1. **OCR list matching** - does the image contain a string from the request's search list (`searchStrings.tsv` for manual runs)?
2. **Real-person face** - is a registered person's face present?
3. **Anime character** - which character is this?
4. **Anime costume** - is a registered costume being worn?

It does not extract full text, describe scenes, or identify silhouettes. The current build identifies
real people from faces only; it cannot assign an identity to a body-only or rear-view image.
See [BodyIdentityResearch.md](BodyIdentityResearch.md) for tested body ReID methods, results, and the data needed to revisit that limitation.

## How it works

**OCR is treated as keyword spotting, not reading.** The search list is known in advance, so instead
of decoding text and comparing substrings, each candidate string is scored directly against the CTC
probability lattice. A greedy decode picks the top class at every timestep and its exact-match
probability decays as the L-th power of per-character accuracy; lattice scoring survives a character
being pushed to second place. Observed: a region whose greedy decode substituted a visually
near-identical character still scored 0.83 for the intended string, and a second target went from
0.22 to 0.93 once that confusion pair was added to the per-position alternatives.

**Identity matching uses task-appropriate embedding spaces.** CLIP is not used anywhere - its space
clusters by art style and composition rather than identity, so the same character in a different style
lands far away while different characters with similar attributes land close.

| Task | Model | Registration needed |
|---|---|---|
| Real-person face | SCRFD landmarks → 5-point similarity warp → ArcFace w600k_r50 (flip TTA); GlintR100 confirms borderline hits | 1–3 photos per person |
| Anime character | CCIP (gallery), WD-Tagger v3 review fallback | 1–2 images per character |
| Anime costume | WD-Tagger clothing tags, IDF-weighted, head masked | 1 image per costume |

**Only registered characters are reported.** CCIP carries identity: it is trained with the same
character across different artists and styles as positives, so a single registered image matches the
character in a different outfit and a different rendering (measured: 0.85 and 0.87 from one reference).
WD-Tagger is a review fallback only - its vocabulary is a fixed ~2,751 characters and it does not
know newer ones at all (a recent franchise's entire twelve-character cast can be absent from it), so
any name it emits is filtered against the gallery.
CCIP matches are definitive `characters` results. A gallery name suggested only by WD-Tagger goes to
`charactersWeak` for review, because tagger probabilities can be high even on another character in an
overlapping crop.

ArcFace is trained only on faces warped to a canonical 5-point template, so landmark alignment is
mandatory - feeding a raw bounding-box crop puts every input out of distribution.

Costumes are represented as a clothing-tag probability vector rather than an embedding. Tags are
semantic, so the representation is invariant to art style; they describe garments, so it is invariant
to who is wearing them. The head is masked before tagging to remove identity cues.

## Folder structure

```
ImageAnalyzer/
├── data/
│   ├── faces/<person-name>/         # photos for face registration
│   ├── characters/<character-name>/ # images for CCIP registration
│   └── costumes/<costume-name>/     # images for costume registration
├── models/                          # ONNX models (auto-downloaded)
├── db/embeddings.db                 # SQLite gallery
├── log/                             # local analysis request/result logs
├── server/native/                   # C++20 ONNX, OCR and matching engine
├── server/src/                      # worker, HTTP API, image regions and registration support
├── scripts/                         # registration + diagnostic CLIs
├── config.json                      # thresholds, margins, aliases
└── searchStrings.tsv                # OCR search lists
```

Folder name = the name reported by the analyzer. Face references do not need cropping. `register:faces` automatically encodes each approved photo with both face models; it does not need examples of people who were previously matched incorrectly.

## Quick start

```bash
npm ci
npm run build
npm run register:all
npm run server           # manual HTTP API; the extension uses the broker worker
```

Use Node.js 24 or later. Run `npm ci` after changing Node.js versions. The worker uses `node:sqlite` for the gallery and loads the pinned ONNX Runtime from `onnxruntime-node`.

Windows x64 ships with the C++20 module. `npm run build` prepares it when missing and compiles the TypeScript layer. To rebuild it from source use `npm run build:native` with the compiler configured in `server/native/build.cjs`. The build checks the header digests in `server/native/headers.json`.

Models (~1.04 GiB) download automatically on first run.
`server.bat` starts the full broker worker (OCR, faces, characters and costumes); `server_local.bat` selects the local broker at 127.0.0.1:3100. Use `server-ocr.bat` / `server-ocr_local.bat` for OCR only. All workers use the same broker and `OCR_BROKER_SECRET` as VoiceAnalyzer, and open no incoming port. The extension sends its shared target-name list; names exactly match registered data folders. Run the existing registration commands after adding reference images. The manual HTTP API remains available via `npm run server`.
Run `server_status.bat` to open a separate live status window for the already running worker. It reads the latest local audit log every 10 seconds and shows the worker PID, process state, last action and its age without restarting or claiming jobs. `npm run worker:status` does the same from a terminal.

On a fresh Windows installation, `setup.bat` prepares the shared key, dependencies, models and database. The worker reads the existing key. After a code update, a worker with the base dependencies installed checks for `quico` before connecting. If it is missing, the worker installs its pinned dependencies in an isolated cache. If that fails, it can still use TCP or WebSocket. Check the startup log for the actual transport.

### Power-saving workers

Use `--power-save` to stop ONNX Runtime threads from spinning as soon as the last inference on a session returns. The next inference still uses four threads. Omit the flag for the default ONNX waiting behavior. The worker prints `powerSave: true` or `powerSave: false` when it is ready.

| Worker | Standard | Power saving |
|---|---|---|
| Full | `server.bat` | `server_powersave.bat` |
| Full, local broker | `server_local.bat` | `server_local_powersave.bat` |
| Full, timed shutdown | `server_shutdown.bat` | `server_shutdown_powersave.bat` |
| OCR | `server-ocr.bat` | `server-ocr_powersave.bat` |
| OCR, local broker | `server-ocr_local.bat` | `server-ocr_local_powersave.bat` |
| OCR, timed shutdown | `server-ocr_shutdown.bat` | `server-ocr_shutdown_powersave.bat` |

Each power-saving launcher passes `--power-save` to its standard counterpart. You can also run `server.bat --power-save`, `npm run worker -- --all --power-save` or `npm run worker -- --ocr-only --power-save`. The supervisor forwards the same flags on each retry. The timed launchers schedule Windows shutdown once at startup, with a default delay of two hours. To cancel the OS timer run `shutdown /a`. The battery threshold and broker settings are independent of this option.

If a target name exists in both a character and costume gallery, plain `Character A` requires an identity hit for `found`; costume hits still appear in typed `matches`. Add `costume:Character A` to the extension's media-analysis names to request the outfit independently. The worker returns that exact target string in `found` for a costume hit. `character:<name>` and `face:<name>` select one gallery kind explicitly. Costume matches require both a gallery similarity score and evidence of a distinctive clothing tag from a reference image; this rejects the similar but different outfits in the labeled samples while retaining the tested school-uniform matches.

### Labeled OCR samples

`sample/keyword-present/<keyword>/` contains images where the keyword is visibly present;
`sample/keyword-absent/<keyword>/` contains images where it is absent. These names describe
ground truth, not what the OCR happened to report. Run `npm run ocr:samples` to check the
local images with the real OCR models. The sample images are ignored by Git, so this check
requires local image files. File-by-file labels for people, characters, OCR and known-absent
subjects are in `sample/labels.json`; run `npm run samples:labels` to validate their inventory.

### OCR only

```bash
npm run server:ocr
```

Runs the server with the seven vision models (face detector, two face recognizers, anime detectors, CCIP, WD-Tagger,
~1 GiB) neither downloaded nor loaded - only the OCR models (~43 MiB) are used. `faces`,
`facesWeak`, `characters`, `charactersWeak` and `costumes` always come back empty; `ocr` is unaffected. Use it
when the caller only asks "does this image contain one of these strings?" or when the host is
too small for the full model set. `IMAGEANALYZER_OCR_ONLY=1` does the same, and `GET /health`
reports `ocrOnly`.

### OCR worker (broker queue)

```bash
npm run worker          # or server-ocr.bat on Windows
```

The worker opens an outbound connection and waits for work events. It authenticates the broker over TCP or WebSocket and uses the signed certificate fingerprint to open a direct QUIC stream on the same UDP port number (ALPN `aa-stream-v1`). If UDP is unavailable the authenticated connection stays open. The OCR-only worker leaves the gallery closed.
The broker host needs inbound UDP port 3100 in both its EC2 security group and Windows Firewall, limited to the same source IPs allowed for TCP port 3100.

It calls out to `OCR_BROKER_URL` and signs every request with `OCR_BROKER_SECRET`, so unlike
the server mode there is nothing to bind and no port to open here. `server-ocr.bat` also arms
the low-battery shutdown (25% while discharging) - see the comments in that file.

### Analysis logs

Worker, HTTP, and local CLI analyses are saved in `log/analysis-log_YYYY-MM-DDTHH-MM-SSZ_<pid>.log`.
Both the filename time and each line's leading `[YYYY-MM-DDTHH:mm:ss.sssZ]` time are UTC, matching
the timestamp convention in AnnouncementAggregator's logs. Each line then contains one JSON object.
A worker writes each image URL, post URL, job ID, and the complete TSV search list **before**
downloading it. The matching result, per-part OCR scores, download or OCR failure, and broker
delivery status are recorded separately with the same `attemptId`. HTTP uploads record the effective
search list, optional caller-provided `imageUrl`, uploaded filename, image SHA-256, configuration,
and the full OCR/face/character/costume result. CLI runs record the local `file:` URL and full result
with `mode: "cli"`, keeping manual tests distinguishable from worker operations. Without an HTTP
`imageUrl`, the server cannot recover the original URL from uploaded bytes. This field is metadata
only and is not fetched or verified. Image bytes are not kept.
Workers reuse successful OCR and named-image results for up to seven days per URL and set of analysis inputs. A new post with the same input extends the deadline from its discovery time. Changes to search terms, names, settings or the gallery invalidate the corresponding entry. Cache hits log `status: "cached"`. Restarting the worker clears its in-memory cache.

The `broker_poll` log records first contact, connection failures, recovery and an idle status every ten minutes. Idle checks read local connection state. After a disconnect the worker retries every minute for ten minutes, every ten minutes up to an hour and hourly thereafter.
The log files are ignored by Git and are not deleted automatically. For example, search them with
`rg '"imageUrl":"https://pbs.twimg.com/' log/`.

### API

```bash
# The caller owns the search list: send it with the image (TSV text, one list per line,
# tab-separated parts that must ALL appear). searchStrings.tsv is only the fallback for
# manual runs.
curl -X POST http://localhost:3000/analyze \
  -F "image=@test.jpg" \
  -F $'searchStrings=search-string-a\nfirst-part\tsecond-part'

# Without the field, the server falls back to searchStrings.tsv
curl -X POST http://localhost:3000/analyze -F "image=@test.jpg"
```

The response below illustrates the fields; the scores and names are placeholders, not one measured image.

```json
{
  "ocr": {
    "found": ["search-string-a"],
    "detail": [{ "list": "search-string-a", "matched": true, "parts": [{ "text": "search-string-a", "score": 0.834 }] }],
    "regions": 19
  },
  "faces":      [{ "name": "person-a", "score": 0.7854, "margin": 0.7854, "box": [x, y, w, h] }],
  "facesWeak":  [{ "name": "person-a", "score": 0.3221, "margin": 0.3221, "box": [x, y, w, h] }],
  "characters": [{ "name": "character-a", "score": 0.8731, "margin": 0.8731, "source": "ccip" }],
  "charactersWeak": [{ "name": "character-b", "score": 0.8612, "margin": 0, "source": "tagger" }],
  "costumes":   [{ "name": "costume-a", "score": 1.0, "margin": 1.0, "source": "blazer,skirt,..." }],
  "_detections": { "realFaces": 2, "animeFaces": 2, "animePersons": 2, "textRegions": 19 },
  "_elapsedMs": 30607
}
```

`GET /health` reports which models loaded and how many gallery entries exist per task.

## Configuration

`config.json` and `searchStrings.tsv` are re-read on every request - no restart needed.

```json
{
  "similarityThreshold": { "face": 0.5, "faceWeak": 0.28, "faceWeakByName": { "Performer A": 0.49, "Performer B": 0.32 }, "facePose": 0.5, "faceVerify": 0.575, "faceVerifyPose": 0.52, "faceVerifyBelow": 0.6, "character": 0.85, "costume": 0.52 },
  "margin":              { "face": 0.06, "facePose": 0.3, "character": 0.04, "costume": 0.05 },
  "ocr":                 { "scoreThreshold": 0.5, "detScales": [960, 1600] },
  "wdTagger":            { "characterTagThreshold": 0.6 },
  "characterAliases":    { "tagger_tag_name": "character-a" },
  "candidates":          { "enabled": true, "dedupThreshold": 0.95, "maxPerName": 50 }
}
```

Thresholds are **not comparable across tasks** - each model has its own cosine distribution. A value
like 0.8, reasonable for CCIP, rejects every genuine ArcFace match.

Faces are reported in two bands so that lower-scoring captures can be reviewed without being accepted
as confirmed identities. `faceWeakByName` maps actual gallery names to their weak reporting floors. The example uses `Performer A` and `Performer B` as placeholders.
Names without an override use `faceWeak`. An ArcFace hit from `face` (0.5) up to `faceVerifyBelow` (0.6) must also
score at least `faceVerify` (0.575) against the approved photos encoded by GlintR100, and that
model must also rank the same person first among registered names.
For extreme poses, the second threshold is `faceVerifyPose` (0.52), alongside the stricter primary
margin. Only borderline accepted hits run the second model. This separates the observed wrong face
(ArcFace 0.5226, GlintR100 0.5583) from a verified small face on merchandise (0.5244, 0.5919)
without maintaining a gallery of wrong faces. `npm run register:faces` stores both references. A full worker can derive a missing GlintR100 reference in a temporary SQLite table when the approved local image reproduces its stored ArcFace vector. A missing or changed image stops initialization. The approved rows remain unchanged.
The `facesWeak` band remains for human review and has no verified genuine sample in the current labels.

| Band | Range | Meaning |
|---|---|---|
| `faces` | ≥ `face` (0.5), with independent confirmation when below 0.6 | registered face identity; live and printed faces are not distinguished |
| `facesWeak` | per-name weak floor … `face` | uncertain capture or pose - do not act on automatically |
| - | < per-name weak floor (or default 0.28), or failed independent confirmation | not reported |

A match must clear both the absolute threshold and the **top-1 minus top-2 margin**. If top-1 and
top-2 are close, the match is meaningless regardless of its absolute score, and reporting "unknown"
beats reporting a wrong name.

`characterAliases` maps WD-Tagger's tag names to whatever naming your gallery uses.

### Search lists

One line per list. Tab-separated parts within a line must **all** be present (AND); lines are OR'd,
so **any one list matching** counts as a hit.

```
search-string-a
first-part	second-part
```

```bash
npm run search-strings -- --add "search-string-a"
npm run search-strings -- --list
```

## Growing the gallery

Nothing is ever added to the gallery automatically. When a crop matches a registered identity with
confidence, the crop is written to `data/_candidates/<kind>/<name>/` and recorded separately - the
gallery itself is untouched. You review the folder and promote what is worth keeping.

```bash
npm run candidates -- --list                      # what has been collected
npm run candidates -- --promote face person-a     # move into data/faces/person-a/
npm run register:faces                            # actually register
npm run candidates -- --clear                     # discard everything collected
```

Auto-registration was rejected deliberately: a wrong entry silently changes later matching and feeds
the next wrong entry, and since the crop exists only in memory there would be nothing to inspect -
the only possible undo is deleting every auto entry blindly. Reviewing costs almost nothing here
because there is no training; registering is embedding extraction into SQLite.

Unmatched crops are not collected. The purpose is to broaden coverage of identities you already
registered. For faces only the `faces` band is collected - a photographed photo must not end up
in the gallery. For characters only CCIP-confirmed crops are collected; tagger-only guesses can be
wrong even at very high probability and remain in `charactersWeak`.

Runaway collection is bounded by `dedupThreshold` (skip anything within 0.95 cosine of an existing
candidate - the embedding is already computed, so this is free) and `maxPerName`.

## Diagnostics

```bash
npm run analyze -- sample/           # analyze a file or folder without the server
npm run tags -- sample/image.jpg     # dump WD-Tagger raw probabilities
npm run detect -- sample/image.jpg   # dump detection boxes and face landmarks
```

`npm run analyze` uses the same code path as the server, so it is the tool for threshold tuning and
regression checks.

## Resetting

Delete `db/embeddings.db` and re-run `npm run register:all`.

## Moving the local gallery to another computer

Git tracks the code, `config.json`, `searchStrings.tsv`, and the sample label documents, but ignores the actual gallery and sample images. Copy `data/` for approved face/character/costume references and pending candidate crops; copy `db/` for the current registered embeddings and candidate records; and copy `sample/` if the labeled regression images should be available on the new computer. Stop the server and workers before copying the SQLite database. Copy `models/` if the new computer must run offline or preserve local experiments; otherwise the runtime models are downloaded again. Copy `log/` only if the previous machine's analysis history is needed. When bringing only `data/`, run `npm run register:all` to rebuild approved embeddings for both face models and the other tasks, but the separate candidate database records will not be reconstructed from crop files. The broker shared secret is stored outside this repository and must be configured separately on the new machine.

## Named image jobs

`npm run worker -- --all` receives a queue snapshot, then updates it from deltas. Only jobs leased by the broker run. When the broker links an OCR job to an image job, the worker runs OCR first and discards the sibling on a match. A separate worker receives cancellations through its broker connection. A result upload can also return the next assignment. Plain `npm run worker`, `--ocr-only` and `IMAGEANALYZER_OCR_ONLY=1` enable OCR only. Unregistered targets appear in `skippedNames`. Weak matches do not trigger alerts.

OCR, image and voice jobs use the same broker port and default to a seven-day lifetime. The broker removes expired records on queue activity. The extension delivers notifications and suppresses duplicate posts.

The extension sends exclusions for each keyword in OCR `blocks`. An exclusion suppresses that keyword for the current image. Other keywords and matches on other images remain eligible. Per-image results in `log/` record the reason and score. The extension, shared broker, and ImageAnalyzer must all support the `blocks` format.
