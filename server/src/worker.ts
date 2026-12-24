/**
 * The worker opens one outbound, authenticated broker session. OCR and image
 * claims share a delta cursor. The image bytes are downloaded directly.
 *
 * Env:
 *   OCR_BROKER_URL       브로커 주소. 보통 http://<브로커 머신>:3100
 *   OCR_BROKER_SECRET    요청 서명용 공유 비밀 (필수). 브로커의 OCR_BROKER_SECRET, 확장 팝업의
 *                        "공유 비밀"과 같은 값이어야 한다
 *   OCR_WORKER_ID        로그·lease 표시용
 */

import path from "path";
import { powerSaveEnabled } from "./native-runtime";
import { inferenceResources, inferenceConcurrency, observeInferenceResources, parallelTasks, runImageTask, setParallelDemand } from "./inference-scheduling";
import { loadAnalysisModels } from "./analysis-init";
import { WorkerQueue } from "./worker-queue";
import { SerialWork } from "./serial-work";
import { dispatchWork } from "./worker-dispatch";
import { ImagePrefetch } from "./image-prefetch";
import { jobSignal, checkCancellation, runCancellable, JobCancelled } from "./job-cancellation";
import nodeCrypto from "crypto";
import { execFile } from "child_process";
import { promisify } from "util";

import { ensureModelsDownloaded } from "./model-downloader";
import { parseSearchLists, parseKeywordBlocks, performOCR, KeywordBlock } from "./ocr";
import { loadConfig, PROJECT_ROOT } from "./config";
import { appendAnalysisLog, summarizeAnalysisError } from "./analysis-log";
import { CacheWindow, JobImageCache, TimedImageResultCache } from "./job-image-cache";

const execFileAsync = promisify(execFile);

const MODELS_DIR = path.join(PROJECT_ROOT, "models");

const BROKER_URL = (process.env.OCR_BROKER_URL || "http://localhost:3100").replace(/\/+$/, "");
const BROKER_SECRET: string = require(path.join(PROJECT_ROOT, "scripts/shared-secret.cjs")).readSecret();
const WORKER_ID = process.env.OCR_WORKER_ID || `imageanalyzer-${process.pid}`;
const BROKER_IDLE_LOG_INTERVAL_MS = 10 * 60 * 1000;
const BROKER_IDLE_CONSOLE_INTERVAL_MS = 60 * 1000;
// Vision work is opt-in; an OCR-only setting always wins over --all.
const FULL_MODE = process.argv.includes("--all") && !process.argv.includes("--ocr-only") && process.env.IMAGEANALYZER_OCR_ONLY !== "1";
const ocrResultCache = new TimedImageResultCache<Awaited<ReturnType<typeof performOCR>>>();
type NamedMatches = Awaited<ReturnType<typeof import("./named-analysis").analyzeNamedImage>>;
const visionResultCache = new TimedImageResultCache<NamedMatches>();
setInterval(() => { ocrResultCache.prune(); visionResultCache.prune(); }, 60 * 60 * 1000).unref();

/**
 * 저배터리 자동 종료. **기본은 꺼져 있고**(0), 값을 주면 그 퍼센트에서 PC를 끈다.
 *
 * 이 워커는 노트북에서 무인으로 돌면서 OCR로 CPU를 태운다. 방전으로 그냥 꺼지는 것보다
 * 통제된 종료가 낫기 때문에 임계치를 두는 것이지, 절전 기능이 아니다.
 *
 * 안전장치 세 가지:
 *  - **방전 중일 때만** 센다. 충전기를 꽂고 있으면 몇 퍼센트든 끄지 않는다
 *  - 폴링 틱과 무관한 자체 타이머로 돈다. 틱 경계에서만 보면 job이 밀렸을 때 배수 시간
 *    동안 못 보게 되는데, 배터리는 그 사이에도 계속 준다
 *  - 즉시 끄지 않고 `shutdown /t`로 유예를 준다. 진행 중인 job이 결과를 올릴 시간이 되고,
 *    그 사이 `shutdown /a`로 취소할 수도 있다
 */
const BATTERY_SHUTDOWN_PERCENT = Number(process.env.OCR_WORKER_BATTERY_SHUTDOWN_PERCENT || 0);
const BATTERY_CHECK_MS = Number(process.env.OCR_WORKER_BATTERY_CHECK_MS || 60000);
const BATTERY_SHUTDOWN_GRACE_SEC = Number(process.env.OCR_WORKER_BATTERY_GRACE_SEC || 120);

/** 한 장 받는 데 걸리는 상한. 죽은 연결에 대한 방어이지 성능 상한이 아니다. */
const IMAGE_FETCH_TIMEOUT_MS = 60000;

/**
 * 받아올 수 있는 이미지 출처.
 *
 * 이 워커는 NAT 안쪽에 있고 job이 시키는 대로 URL을 받아온다. 즉 job을 넣을 수 있는 쪽은
 * **집 네트워크 안의 기계로 임의 주소를 fetch시킬 수 있다**(SSRF). 브로커가 뚫리거나, 잘못
 * 노출되거나, 버그로 이상한 job이 들어와도 그 지렛대를 주지 않도록 워커 자신이 막는다.
 *
 * 확장이 보내는 이미지는 x-scraper의 HTML 정규식이든 API의 media_url_https든 **항상**
 * pbs.twimg.com이므로(normalizeTwitterImageUrl 참조) 이 목록으로 잃는 것이 없다.
 * 다른 출처가 필요해지면 여기에 추가한다.
 */
const ALLOWED_IMAGE_HOSTS = new Set(["pbs.twimg.com"]);

function isAllowedImageUrl(raw: string): boolean {
  try {
    const url = new URL(raw);
    return url.protocol === "https:" && ALLOWED_IMAGE_HOSTS.has(url.hostname) && !url.username && !url.password && (!url.port || url.port === "443");
  } catch {
    return false;
  }
}

interface Job {
  cancelToken?: string;
  relatedJobId?: string;
  analysisOnly?: boolean;
  forceAnalysis?: boolean;
  mediaCacheKeys?: string[];
  cacheWindows?: Record<string, CacheWindow>;
  jobId: string;
  kind?: "ocr" | "image";
  names?: string[];
  postUrl: string;
  restId: string;
  imageUrls: string[];
  searchStrings: string;
  blocks?: KeywordBlock[];
  createdAt: string;
  postedAt?: number;
}

const queue = new WorkerQueue<Job>();
const queueUpdates = new SerialWork();
const activeBundles = new Set<Job[]>();
let dispatching = false;
const MAX_IMAGE_BYTES = 32 * 1024 * 1024;
const prefetch = new ImagePrefetch((url, signal) => fetchImageOnce(url, signal), MAX_IMAGE_BYTES);
function refreshPrefetch() {
  if (!dispatching) { setParallelDemand(false); prefetch.clear(); return; }
  const status = inferenceResources();
  const slots = status.concurrency > 0 ? status.concurrency + 1 : 0;
  const upcoming = queue.upcoming(Math.max(1, slots));
  setParallelDemand(upcoming.length > 0);
  const urls = [...activeBundles].flatMap(bundle => bundle.flatMap(job => job.imageUrls))
    .concat(upcoming.flatMap(job => job.imageUrls)).filter(url => isAllowedImageUrl(url) &&
      !ocrResultCache.hasFreshUrl(url) && !visionResultCache.hasFreshUrl(url));
  // Reserve the maximum response size for in-flight speculative downloads.
  prefetch.prime(urls, slots, Math.floor(status.resources.availableMemoryBytes / 16));
}
const kinds = FULL_MODE ? ["ocr", "image"] : ["ocr"];
const { WorkerConnection } = require("./worker-connection");
const connection = new WorkerConnection(BROKER_URL, BROKER_SECRET, kinds,
  () => recordBrokerClaimFailure(new Error("Broker connection offline")));
function brokerFetch(path: string, init: RequestInit = {}): Promise<any> {
  return connection.request(path, init);
}

function claimRequest() {
  const cacheKeys = [...ocrResultCache.probeKeys(64), ...visionResultCache.probeKeys(64)];
  return { max: 1, workerId: WORKER_ID, watchCancellation: true, includeRelated: FULL_MODE,
    kinds, cacheKeys, queueCursor: queue.cursor, relatedPending: queue.pending > 0 };
}

async function receiveQueue(data: any, active?: () => boolean, requestedCursor?: string) {
  for (;;) {
    if (active && !active()) return;
    if (data.cacheWindows) {
      ocrResultCache.sync(data.cacheWindows);
      visionResultCache.sync(data.cacheWindows);
      for (const job of data.jobs || []) job.cacheWindows = data.cacheWindows;
    }
    const applied = queue.receive(data, requestedCursor);
    refreshPrefetch();
    if (!applied || !data.queueSync?.more) return;
    requestedCursor = queue.cursor;
    data = await brokerFetch("/queue/sync", {
      method: "POST", body: JSON.stringify({ kinds, queueCursor: requestedCursor }),
    });
  }
}

function watchClaim(job: Job) {
  if (!job.cancelToken) return undefined;
  let deadline = queue.nextCheck(performance.now());
  return async (active: () => boolean) => {
    const requestedCursor = queue.cursor;
    const data = await brokerFetch("/queue/sync", { method: "POST", body: JSON.stringify({
      jobId: job.jobId, cancelToken: job.cancelToken, wait: true,
      waitMs: Math.max(1, Math.ceil(deadline - performance.now())), kinds, queueCursor: requestedCursor,
    }) });
    if (!data.cancelled && active()) {
      await queueUpdates.run("queue", () => receiveQueue(data, active, requestedCursor));
      do { deadline += 60000; } while (deadline <= performance.now());
    }
    return data;
  };
}

async function claimBundle(): Promise<Job[] | null> {
  return queueUpdates.run("queue", async () => {
    if (!queue.pending) {
      const request = claimRequest();
      await receiveQueue(await brokerFetch("/claim", { method: "POST", body: JSON.stringify(request) }), undefined, request.queueCursor);
    }
    return queue.takeBundle();
  });
}

// Empty claims have no job rows, so keep a sparse file heartbeat to distinguish an idle
// worker from a worker whose broker request is stuck. Failures and recovery are logged at
// the transition; repeated failures get one reminder per heartbeat interval.
let brokerPollState: "unknown" | "connected" | "failed" = "unknown";
let brokerFailureStartedAt = 0;
let brokerConsecutiveFailures = 0;
let lastBrokerPollLogAt = 0;
let lastBrokerIdleConsoleAt = 0;

function writeBrokerPollLog(status: string, details: Record<string, unknown>): void {
  try {
    appendAnalysisLog({ event: "broker_poll", mode: "worker", workerId: WORKER_ID,
      broker: BROKER_URL, status, ...details });
  } catch (e) {
    // Telemetry failure must not stop claims or extend an outage.
    console.error(`Broker poll audit failed - error: ${summarizeAnalysisError(e)}`);
  }
}

function recordBrokerClaimSuccess(job: Job | null): void {
  const now = Date.now();
  const recovered = brokerPollState === "failed";
  if (recovered || brokerPollState === "unknown" || (!job && now - lastBrokerPollLogAt >= BROKER_IDLE_LOG_INTERVAL_MS)) {
    writeBrokerPollLog(recovered ? "recovered" : job ? "connected" : "idle", {
      claimedJob: Boolean(job),
      ...(recovered ? { outageMs: now - brokerFailureStartedAt, consecutiveFailures: brokerConsecutiveFailures } : {}),
    });
    lastBrokerPollLogAt = now;
    if (recovered) console.log(`Broker reconnected - time: ${new Date(now).toISOString()}, broker: ${BROKER_URL}, outageMs: ${now - brokerFailureStartedAt}, failures: ${brokerConsecutiveFailures}, claimedJob: ${Boolean(job)}`);
  }
  if (!job && !recovered && (brokerPollState === "unknown" || now - lastBrokerIdleConsoleAt >= BROKER_IDLE_CONSOLE_INTERVAL_MS)) {
    console.log(`Broker idle - time: ${new Date(now).toISOString()}, workerId: ${WORKER_ID}, broker: ${BROKER_URL}`);
    lastBrokerIdleConsoleAt = now;
  } else if (recovered && !job) {
    lastBrokerIdleConsoleAt = now;
  }
  brokerPollState = "connected";
  brokerFailureStartedAt = 0;
  brokerConsecutiveFailures = 0;
}

function recordBrokerClaimFailure(error: unknown): void {
  const now = Date.now();
  if (brokerPollState !== "failed") brokerFailureStartedAt = now;
  brokerConsecutiveFailures++;
  if (brokerPollState !== "failed" || now - lastBrokerPollLogAt >= BROKER_IDLE_LOG_INTERVAL_MS) {
    writeBrokerPollLog("failed", { outageMs: now - brokerFailureStartedAt,
      consecutiveFailures: brokerConsecutiveFailures, error: summarizeAnalysisError(error) });
    lastBrokerPollLogAt = now;
  }
  brokerPollState = "failed";
}

async function fetchImageOnce(url: string, signal = jobSignal()): Promise<Buffer> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), IMAGE_FETCH_TIMEOUT_MS);
  try {
    for (let redirects = 0; redirects <= 5; redirects++) {
      if (!isAllowedImageUrl(url)) throw new Error("image URL rejected");
      const response = await fetch(url, { signal: signal ? AbortSignal.any([signal, controller.signal]) : controller.signal, redirect: "manual" });
      if (response.status >= 300 && response.status < 400 && response.headers.get("location")) {
        await response.body?.cancel();
        url = new URL(response.headers.get("location")!, url).href;
        continue;
      }
      if (!response.ok || !response.body) {
        await response.body?.cancel();
        throw new Error(`HTTP ${response.status}`);
      }
      if (Number(response.headers.get("content-length")) > MAX_IMAGE_BYTES) {
        await response.body.cancel();
        throw new Error("image exceeds 32 MiB");
      }
      const reader = response.body.getReader();
      const parts: Buffer[] = [];
      let size = 0;
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          size += value.byteLength;
          if (size > MAX_IMAGE_BYTES) throw new Error("image exceeds 32 MiB");
          parts.push(Buffer.from(value.buffer, value.byteOffset, value.byteLength));
        }
      } finally {
        await reader.cancel().catch(() => {});
        reader.releaseLock();
      }
      return parts.length === 1 ? parts[0] : Buffer.concat(parts, size);
    }
    throw new Error("too many image redirects");
  } finally {
    clearTimeout(timer);
  }
}

/**
 * 1회 재시도한다. 장당 OCR이 수십 초라 이미지 사이 간격이 그만큼 벌어지고, 그 사이 서버가
 * 유휴 keep-alive 연결을 닫으면 다음 요청이 죽은 소켓에 실려 즉사한다(실측: 12초 간격의
 * 두 번째 이미지가 그렇게 실패했다). 재연결 한 번이면 끝나는 문제다.
 *
 * 두 번 다 실패하면 그 이미지만 버린다 - 한 장 때문에 포스트 전체의 OCR을 잃지 않는다.
 * 확장의 OpenAIClient.fetchImageAsDataUrl도 같은 이유로 같은 규칙을 쓴다.
 */
async function fetchImage(url: string, onFailure?: (error: string) => void): Promise<Buffer | null> {
  try {
    return await fetchImageOnce(url);
  } catch (first: any) {
    checkCancellation();
    const reason = first.name === "AbortError" ? "timeout" : first.message;
    console.warn(`Image fetch failed, retrying once - url: ${url}, error: ${reason}`);
  }

  try {
    return await fetchImageOnce(url);
  } catch (second: any) {
    checkCancellation();
    const reason = summarizeAnalysisError(second);
    onFailure?.(reason);
    console.warn(`Image fetch failed twice, skipping this image - url: ${url}, error: ${reason}`);
    return null;
  }
}

type ImageTimings = { downloadMs?: number; analysisMs?: number; prefetched?: boolean };

async function fetchPreparedImage(url: string, timings: ImageTimings, onFailure?: (error: string) => void) {
  const prepared = await prefetch.take(url, jobSignal());
  refreshPrefetch();
  timings.prefetched = !!prepared;
  return prepared || fetchImage(url, onFailure);
}

/** Separate network retries from preprocessing/inference; cached stages stay absent. */
async function timeImageStage<T>(timings: ImageTimings, stage: "downloadMs" | "analysisMs", run: () => Promise<T>): Promise<T> {
  const started = performance.now();
  try { return await run(); }
  finally { timings[stage] = Math.round(performance.now() - started); }
}

/**
 * 한 job의 모든 이미지를 OCR해 매칭된 줄을 합친다.
 *
 * 검색 리스트는 job이 들고 온 것이 정본이다. 서버 모드의 multipart `searchStrings`와 같은
 * 이유로, 워커가 자기 searchStrings.tsv를 보면 "목록에 없어서 못 찾음"과 "있는데 못 읽음"이
 * 구분되지 않아 확장의 미스 보고가 무의미해진다.
 */
async function runJob(job: Job, attemptId: string) {
  const searchLists = Array.isArray(job.blocks) ? parseKeywordBlocks(job.blocks) : parseSearchLists(job.searchStrings);
  const cfg = loadConfig();
  const found = new Set<string>();
  const matchedKeywords = new Set<string>();
  const excluded: { imageUrl: string; keyword: string; terms: string[] }[] = [];
  let regions = 0;
  let fetched = 0;
  const analyzed = new JobImageCache<Awaited<ReturnType<typeof performOCR>>>();
  const analysisKey = JSON.stringify([searchLists, cfg.ocr]);

  const images = await parallelTasks(job.imageUrls.map((url, imageIndex) => () => runImageTask(async () => {
    const imageRef = {
      mode: "worker" as const,
      workerId: WORKER_ID,
      attemptId,
      jobId: job.jobId,
      postUrl: job.postUrl,
      imageIndex,
      imageCount: job.imageUrls.length,
      imageUrl: url,
    };
    // 요청 자체를 먼저 남긴다. 다운로드나 OCR이 실패해도 당시 URL과 전체 TSV를 잃지 않는다.
    appendAnalysisLog({ event: "image_request", ...imageRef, searchStrings: job.searchStrings, blocks: job.blocks, ocrConfig: cfg.ocr });
    if (searchLists.length === 0) {
      appendAnalysisLog({ event: "image_result", ...imageRef, status: "no_search_strings" });
      return undefined;
    }
    if (!isAllowedImageUrl(url)) {
      // 정상 job에는 절대 나오지 않는다. 나왔다면 브로커에 이상한 것이 들어온 것이므로
      // 눈에 띄게 남긴다.
      console.warn(`Image URL rejected - jobId: ${job.jobId}, url: ${url} (허용 호스트: ${[...ALLOWED_IMAGE_HOSTS].join(", ")})`);
      appendAnalysisLog({ event: "image_result", ...imageRef, status: "rejected_url" });
      return undefined;
    }

    const started = Date.now();
    const timings: ImageTimings = {};
    const brokerKey = job.mediaCacheKeys?.[imageIndex];
    const cached = !job.analysisOnly && !job.forceAnalysis ? ocrResultCache.get(url, analysisKey) : undefined;
    let result = cached?.result;
    let imageSha256 = cached?.imageSha256;
    let bytes = cached?.bytes;
    let reusedFromImageUrl: string | undefined;
    if (!cached) {
      const buffer = await timeImageStage(timings, "downloadMs", () => fetchPreparedImage(url, timings));
      checkCancellation();
      if (!buffer) {
        appendAnalysisLog({ event: "image_result", ...imageRef, status: "fetch_failed", ...timings });
        return undefined;
      }
      imageSha256 = nodeCrypto.createHash("sha256").update(buffer).digest("hex");
      bytes = buffer.length;
      try {
        ({ result, reusedFromImageUrl } = await analyzed.getOrAnalyze(
          imageSha256, url, () => timeImageStage(timings, "analysisMs", () => performOCR(buffer, searchLists, cfg.ocr)),
        ));
      } catch (e: any) {
        checkCancellation();
        appendAnalysisLog({ event: "image_result", ...imageRef, status: "ocr_failed", imageSha256, error: e.message, ...timings });
        throw e;
      }
      checkCancellation();
      if (!job.analysisOnly) ocrResultCache.set(url, analysisKey, result, imageSha256, bytes, brokerKey,
        brokerKey ? job.cacheWindows?.[brokerKey] : undefined);
    }
    if (!result) throw new Error("OCR result missing after cache lookup");
    appendAnalysisLog({
      event: "image_result", ...imageRef, status: cached ? "cached" : reusedFromImageUrl ? "reused" : "analyzed", imageSha256,
      reusedFromImageUrl,
      bytes, found: result.found, detail: result.detail, regions: result.regions,
      elapsedMs: Date.now() - started,
      ...timings,
    });
    console.log(
      `Image analyzed - jobId: ${job.jobId}, image: ${imageIndex + 1}/${job.imageUrls.length}, url: ${url}, ms: ${Date.now() - started}, regions: ${result.regions}, found: ${result.found.length}, source: ${cached ? "7d-url-cache" : reusedFromImageUrl ? "job-image-cache" : "inference"}, reusedFrom: ${reusedFromImageUrl || "none"}`,
    );
    return { result, url };
  })));
  for (const image of images) {
    if (!image) continue;
    const {result, url} = image;
    fetched++;
    regions += result.regions;
    for (const line of result.found) found.add(line);
    for (const keyword of result.matchedKeywords) matchedKeywords.add(keyword);
    for (const detail of result.detail) {
      if (detail.keyword && detail.excludedBy.length) excluded.push({ imageUrl: url, keyword: detail.keyword, terms: detail.excludedBy });
    }
  }

  if (searchLists.length === 0) {
    return { found: [], matchedKeywords: [], excluded, regions: 0, error: "job carried no search strings" };
  }
  // 한 장도 못 받았으면 재시도해도 같으므로 error로 마감한다. 일부만 받았으면 받은 만큼의
  // 판정이 유효하므로 정상 결과로 올린다.
  const error = fetched === 0 ? `none of ${job.imageUrls.length} images could be fetched` : null;
  return { found: [...found], matchedKeywords: [...matchedKeywords], excluded, regions, error };
}

async function runVisionJob(job: Job, attemptId: string) {
  if (!FULL_MODE) throw new Error("image job received in OCR-only mode");
  const { availableNames, analyzeNamedImage, foundNames, registeredKinds } = await import("./named-analysis");
  const names = availableNames(job.names || []);
  const skippedNames = (job.names || []).filter(name => !names.includes(name));
  const cfg = loadConfig();
  const analyzed = new JobImageCache<Awaited<ReturnType<typeof analyzeNamedImage>>>();
  const { getDB } = await import("./db");
  const galleryRevision = (getDB().prepare("PRAGMA data_version").get() as { data_version: number }).data_version;
  const analysisKey = JSON.stringify([names.slice().sort(), cfg, galleryRevision]);
  const images = await parallelTasks(job.imageUrls.map((url, imageIndex) => () => runImageTask(async () => {
    const warnings: string[] = [];
    const matches: (NamedMatches[number] & {imageUrl: string})[] = [];
    let fetched = 0;
    const imageRef = { mode: "worker" as const, kind: "image" as const, workerId: WORKER_ID,
      attemptId, jobId: job.jobId, postUrl: job.postUrl, imageIndex, imageCount: job.imageUrls.length, imageUrl: url };
    appendAnalysisLog({ event: "image_request", ...imageRef, requestedNames: job.names, names, skippedNames });
    if (!names.length) {
      appendAnalysisLog({ event: "image_result", ...imageRef, status: "no_registered_names" });
      return {matches, warnings, fetched};
    }
    if (!isAllowedImageUrl(url)) {
      console.warn(`Image URL rejected - jobId: ${job.jobId}, url: ${url} (허용 호스트: ${[...ALLOWED_IMAGE_HOSTS].join(", ")})`);
      warnings.push(`image URL rejected: ${url}`);
      appendAnalysisLog({ event: "image_result", ...imageRef, status: "rejected_url" });
      return {matches, warnings, fetched};
    }
    const started = Date.now();
    const timings: ImageTimings = {};
    const brokerKey = job.mediaCacheKeys?.[imageIndex];
    const cached = !job.analysisOnly && !job.forceAnalysis ? visionResultCache.get(url, analysisKey) : undefined;
    let result = cached?.result;
    let imageSha256 = cached?.imageSha256;
    let bytes = cached?.bytes;
    let reusedFromImageUrl: string | undefined;
    if (!cached) {
      let fetchError = "image fetch failed";
      const buffer = await timeImageStage(timings, "downloadMs", () => fetchPreparedImage(url, timings, error => { fetchError = error; }));
      checkCancellation();
      if (!buffer) {
        warnings.push(`${url}: ${fetchError}`);
        appendAnalysisLog({ event: "image_result", ...imageRef, status: "fetch_failed", error: fetchError, ...timings });
        return {matches, warnings, fetched};
      }
      imageSha256 = nodeCrypto.createHash("sha256").update(buffer).digest("hex");
      bytes = buffer.length;
      try {
        ({ result, reusedFromImageUrl } = await analyzed.getOrAnalyze(
          imageSha256, url, () => timeImageStage(timings, "analysisMs", () => analyzeNamedImage(buffer, names, cfg)),
        ));
      } catch (e: any) {
        checkCancellation();
        appendAnalysisLog({ event: "image_result", ...imageRef, status: "analysis_failed", imageSha256, error: summarizeAnalysisError(e), ...timings });
        throw e;
      }
      checkCancellation();
      if (!job.analysisOnly) visionResultCache.set(url, analysisKey, result, imageSha256, bytes, brokerKey,
        brokerKey ? job.cacheWindows?.[brokerKey] : undefined);
    }
    if (!result) throw new Error("Image result missing after cache lookup");
    fetched++;
    matches.push(...result.map(match => ({ ...match, imageUrl: url })));
    appendAnalysisLog({ event: "image_result", ...imageRef, status: cached ? "cached" : reusedFromImageUrl ? "reused" : "analyzed", imageSha256,
      reusedFromImageUrl, bytes, names, matches: result, elapsedMs: Date.now() - started, ...timings });
    console.log(`Image analyzed - jobId: ${job.jobId}, image: ${imageIndex + 1}/${job.imageUrls.length}, url: ${url}, ms: ${Date.now() - started}, matches: ${result.length}, source: ${cached ? "7d-url-cache" : reusedFromImageUrl ? "job-image-cache" : "inference"}`);
    return { matches, warnings, fetched };
  })));
  const matches = images.flatMap(image => image.matches);
  const warnings = images.flatMap(image => image.warnings);
  const fetched = images.reduce((sum, image) => sum + image.fetched, 0);
  const error = names.length > 0 && fetched === 0 ? `none of ${job.imageUrls.length} images could be fetched` : null;
  return { found: foundNames(matches, names, registeredKinds()), regions: 0, error, matches, skippedNames, warnings };
}

async function runClaimedJob(job: Job): Promise<"continue" | "discard" | "stop"> {
  console.log(`Job started - time: ${new Date().toISOString()}, workerId: ${WORKER_ID}, jobId: ${job.jobId}, kind: ${job.kind || "ocr"}, images: ${job.imageUrls.length}, postUrl: ${job.postUrl}`);
  const startedAt = Date.now();
  const attemptId = nodeCrypto.randomUUID();
  let payload: { found: string[]; regions: number; error: string | null };
  try {
    const claimed = job;
    payload = await runCancellable<typeof payload>(watchClaim(job),
      () => claimed.kind === "image" ? runVisionJob(claimed, attemptId) : runJob(claimed, attemptId));
    appendAnalysisLog({
      event: "job_result", mode: "worker", workerId: WORKER_ID, attemptId,
      jobId: job.jobId, postUrl: job.postUrl, kind: job.kind || "ocr", names: job.names, ...payload,
    });
  } catch (e: any) {
    if (e instanceof JobCancelled) {
      queue.discardRelated(job);
      console.log(`Job cancelled - jobId: ${job.jobId}, ms: ${Date.now() - startedAt}`);
      return "discard";
    }
    const error = summarizeAnalysisError(e);
    console.error(`Job failed - jobId: ${job.jobId}, error: ${error}`);
    try {
      appendAnalysisLog({ event: "job_error", mode: "worker", workerId: WORKER_ID, attemptId,
        jobId: job.jobId, postUrl: job.postUrl, kind: job.kind || "ocr", error });
    } catch (logError) {
      // An audit write failure must not prevent the broker from receiving the cause.
      console.error(`Error audit failed - jobId: ${job.jobId}, error: ${summarizeAnalysisError(logError)}`);
    }
    try {
      await brokerFetch(`/jobs/${encodeURIComponent(job.jobId)}/release`, {
        method: "POST", body: JSON.stringify({ error, cancelToken: job.cancelToken }),
      });
    } catch (releaseErr: any) {
      console.warn(`Release failed - jobId: ${job.jobId}, error: ${summarizeAnalysisError(releaseErr)}`);
    }
    return "stop";
  }

  const elapsedMs = Date.now() - startedAt;
  let matched = false;
  let deliveryStatus: "uploaded" | "already_completed" = "uploaded";
  try {
    const reportAt = performance.now();
    const reply = await brokerFetch(`/jobs/${encodeURIComponent(job.jobId)}/result`, {
      method: "POST",
      body: JSON.stringify({ ...payload, elapsedMs, cancelToken: job.cancelToken }),
    });
    queue.reported(reportAt);
    if (reply.matched && job.relatedJobId) {
      queue.discardRelated(job);
      console.log(`Related job cancelled - winner: ${job.jobId}, related: ${job.relatedJobId}`);
    }
    matched = !!reply.matched;
    console.log(
      `Job done - jobId: ${job.jobId}, images: ${job.imageUrls.length}, found: ${payload.found.length}, regions: ${payload.regions}, ms: ${elapsedMs}, error: ${payload.error ?? "none"}, postUrl: ${job.postUrl}`,
    );
  } catch (e: any) {
    // 409 already-completed: 리스(기본 30분)가 만료된 사이에 다른 워커가 같은 job을 잡아
    // 먼저 결과를 올렸다는 뜻이다. 브로커는 job 하나당 결과 하나만 받으므로 우리 답은
    // 같은 입력에 대한 중복이고, 재시도해도 영원히 409다. 에러가 아니라 정상 종료로 보고
    // 남은 큐를 계속 비운다.
    if (e.status === 409) {
      deliveryStatus = "already_completed";
      console.log(`Job already retired - jobId: ${job.jobId}, ms: ${elapsedMs}`);
    } else {
      // 그 외에는 job이 브로커에 그대로 남는다. 재시도가 곧 그 job의 재실행이다.
      const error = summarizeAnalysisError(e);
      appendAnalysisLog({ event: "job_delivery", mode: "worker", workerId: WORKER_ID, attemptId, jobId: job.jobId, status: "upload_failed", error });
      console.error(`Result upload failed - jobId: ${job.jobId}, error: ${error}`);
      return "stop";
    }
  }
  appendAnalysisLog({ event: "job_delivery", mode: "worker", workerId: WORKER_ID, attemptId, jobId: job.jobId, status: deliveryStatus });

  // A duplicate OCR may have completed with no match. Its companion can still
  // be a valid lease; only an explicit matched/cancelled response discards it.
  return matched ? "discard" : "continue";
}

async function tick(): Promise<void> {
  dispatching = true;
  try {
    await dispatchWork({
      capacity: inferenceConcurrency,
      takeWorkHint: () => connection.takeWorkHint(),
      claim: async () => {
        const bundle = await claimBundle();
        recordBrokerClaimSuccess(bundle?.[0] || null);
        return bundle;
      },
      run: async bundle => {
        activeBundles.add(bundle);
        refreshPrefetch();
        try {
          while (bundle.length) {
            const job = bundle.shift()!;
            // Include the current image URLs until this lease has finished.
            const current = [job]; activeBundles.add(current); refreshPrefetch();
            let status;
            try { status = await runClaimedJob(job); }
            finally { activeBundles.delete(current); }
            if (status === "discard") return true;
            if (status === "stop") { queue.returnGrants(bundle); return false; }
          }
          return true;
        } finally { activeBundles.delete(bundle); refreshPrefetch(); }
      },
    });
  } catch (error) {
    recordBrokerClaimFailure(error);
    console.warn(`Claim failed - broker: ${BROKER_URL}, error: ${summarizeAnalysisError(error)}`);
  } finally { dispatching = false; setParallelDemand(false); prefetch.clear(); }
}

// ---------------------------------------------------------------------------
// 저배터리 자동 종료
// ---------------------------------------------------------------------------

type BatteryState = { percent: number; onBattery: boolean };

/**
 * 배터리 상태를 읽는다. Windows 전용 - 다른 OS이거나 배터리가 없으면 null.
 *
 * WMI의 `BatteryStatus`는 1 = Discharging, 2 = AC 연결. 2가 아닌 값 중에도 충전 계열이
 * 있지만(3 Fully Charged, 4 Low, 5 Critical...), **1만 방전으로 취급**한다 - 애매한 상태에서
 * PC를 끄는 것보다 안 끄는 쪽이 안전하기 때문이다.
 *
 * WMIC가 아니라 PowerShell CIM을 쓴다: WMIC는 Windows에서 폐기 예정이고 최신 빌드에는
 * 아예 없다.
 */
async function readBattery(): Promise<BatteryState | null> {
  if (process.platform !== "win32") return null;
  try {
    const { stdout } = await execFileAsync(
      "powershell",
      [
        "-NoProfile",
        "-Command",
        "$b = Get-CimInstance Win32_Battery | Select-Object -First 1; " +
          "if ($null -eq $b) { 'none' } else { \"$($b.EstimatedChargeRemaining) $($b.BatteryStatus)\" }",
      ],
      { timeout: 20000, windowsHide: true },
    );
    const text = stdout.trim();
    if (!text || text === "none") return null;
    const [percentText, statusText] = text.split(/\s+/);
    const percent = Number(percentText);
    const status = Number(statusText);
    if (!Number.isFinite(percent) || !Number.isFinite(status)) return null;
    return { percent, onBattery: status === 1 };
  } catch (e: any) {
    // 읽기 실패로 PC를 끄지는 않는다. 다음 확인에서 다시 시도한다.
    console.warn(`Battery read failed - error: ${e.message} (이번 확인은 건너뛴다)`);
    return null;
  }
}

let batteryShutdownStarted = false;

/**
 * 임계치 아래면 종료를 예약한다. 한 번 예약하면 다시 걸지 않는다 - 유예 시간 동안 계속
 * 재예약하면 사용자가 `shutdown /a`로 취소해도 다음 확인에서 되살아난다.
 */
async function checkBatteryAndMaybeShutdown(): Promise<void> {
  if (BATTERY_SHUTDOWN_PERCENT <= 0 || batteryShutdownStarted) return;

  const battery = await readBattery();
  if (!battery) return;
  if (!battery.onBattery) return; // 충전 중이면 몇 퍼센트든 끄지 않는다
  if (battery.percent > BATTERY_SHUTDOWN_PERCENT) return;

  batteryShutdownStarted = true;
  console.warn(
    `Battery low, shutting down - percent: ${battery.percent}, threshold: ${BATTERY_SHUTDOWN_PERCENT}, graceSec: ${BATTERY_SHUTDOWN_GRACE_SEC} (취소: shutdown /a)`,
  );
  // Windows는 예약 종료를 하나만 허용한다. 이미 예약이 있으면(server-ocr_shutdown.bat의
  // 시간 예약 등) `shutdown /s`가 1190으로 실패하므로 먼저 지운다. 예약이 없을 때의 실패는
  // 무시한다. 배터리 쪽이 더 급하므로 기존 예약을 대체하는 것이 맞다.
  try {
    await execFileAsync("shutdown", ["/a"], { timeout: 20000, windowsHide: true });
    console.warn("Pending shutdown replaced by battery shutdown");
  } catch {
    // 예약이 없었다
  }
  try {
    await execFileAsync(
      "shutdown",
      ["/s", "/t", String(BATTERY_SHUTDOWN_GRACE_SEC), "/c", `ImageAnalyzer OCR worker: battery ${battery.percent}%`],
      { timeout: 20000, windowsHide: true },
    );
  } catch (e: any) {
    // 예약에 실패하면 재시도할 수 있어야 하므로 플래그를 되돌린다.
    batteryShutdownStarted = false;
    console.error(`Shutdown command failed - error: ${e.message}`);
  }
}

async function main() {
  const { logInferenceResources } = await import("./analysis-log");
  logInferenceResources({ mode: "worker", workerId: WORKER_ID });
  const startedAt = performance.now();
  const startup = { mode: "worker" as const, workerId: WORKER_ID, broker: BROKER_URL,
    kinds, powerSave: powerSaveEnabled, nodeVersion: process.version,
    onnxRuntimeVersion: require("onnxruntime-node/package.json").version };
  appendAnalysisLog({ event: "worker_start", ...startup, inference: inferenceResources() });
  console.log("Initializing worker - broker: " + BROKER_URL + ", workerId: " + WORKER_ID);
  console.log(
    BATTERY_SHUTDOWN_PERCENT > 0
      ? `Battery shutdown armed - threshold: ${BATTERY_SHUTDOWN_PERCENT}%, checkMs: ${BATTERY_CHECK_MS}, graceSec: ${BATTERY_SHUTDOWN_GRACE_SEC} (방전 중일 때만)`
      : "Battery shutdown disabled - set OCR_WORKER_BATTERY_SHUTDOWN_PERCENT to arm it",
  );

  if (!BROKER_SECRET) throw new Error("OCR_BROKER_SECRET is required");
  await connection.connect();
  await ensureModelsDownloaded(MODELS_DIR, !FULL_MODE);
  if (FULL_MODE) {
    const { initDB } = await import("./db");
    initDB(path.join(PROJECT_ROOT, "db"));
  }
  await loadAnalysisModels(MODELS_DIR, FULL_MODE);
  observeInferenceResources(refreshPrefetch);
  const inference = inferenceResources();
  appendAnalysisLog({ event: "worker_ready", ...startup, inference, initializationMs: Math.round(performance.now() - startedAt) });
  console.log(`Worker ready - kinds: ${FULL_MODE ? "ocr,image" : "ocr"}, powerSave: ${powerSaveEnabled}, parallelInferences: ${inference.concurrency}/${inference.maximum}, threadsPerInference: ${inference.threads}, logicalCpus: ${inference.cpus}, freeMemoryMiB: ${Math.floor(inference.resources.availableMemoryBytes / 1024 ** 2)}`);

  // Local status only. A sleeping worker sends no claims until a work signal arrives.
  setInterval(() => {
    if (connection.resume && connection.socket.live && brokerPollState === "connected")
      recordBrokerClaimSuccess(null);
  }, BROKER_IDLE_LOG_INTERVAL_MS).unref();

  if (BATTERY_SHUTDOWN_PERCENT > 0) {
    void checkBatteryAndMaybeShutdown();
    setInterval(() => {
      void checkBatteryAndMaybeShutdown();
    }, BATTERY_CHECK_MS).unref();
  }

  // Coalesce work hints during analysis. An empty claim sleeps until the next signed event.
  for (;;) {
    await connection.wait();
    try {
      await tick();
    } catch (e: any) {
      console.error(`Tick failed - error: ${e.message}`);
    }
  }
}

main().catch((err) => {
  console.error("Worker startup failed:", err);
  process.exit(1);
});
