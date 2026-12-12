/**
 * OCR 워커 - NAT 안쪽에서 브로커를 당겨 일하는 모드.
 *
 * 왜 이 모드가 있나
 * 크롬 확장은 공인 주소를 가진 **매우 사양이 낮은 머신**에서 돌고 이 프로그램은 집 노트북
 * (NAT 안)에서 돈다. 확장이 노트북을 호출할 수 없으므로 방향을 뒤집는다. 노트북이 브로커
 * (AnnouncementAggregator/ocr-broker)를 주기적으로 당겨 작업을 가져가고 결과를 올린다.
 * HTTP 서버 모드(`npm run server`)는 그대로 남아 있고, 같은 기계에서 부를 수 있을 때 쓴다.
 *
 * Default and OCR-only launchers claim OCR jobs without vision models or a gallery DB.
 * Explicit --all mode also claims image jobs and compares requested registered names.
 * Voice jobs belong to VoiceAnalyzer and are never claimed here.
 *
 * 이미지는 워커가 직접 받는다
 * job에는 URL만 실려 온다. pbs.twimg.com은 공개라 노트북이 자기 회선으로 받으면 되고,
 * 그래야 확장 쪽 머신의 업로드 대역폭과 브로커 용량을 둘 다 쓰지 않는다.
 *
 * 실패해도 job은 사라지지 않는다
 * 결과를 올려야만 브로커가 job을 지운다. 중간에 죽으면 lease가 만료되면서 다음 폴링에
 * 다시 잡힌다. 이미지를 한 장도 받지 못한 경우만 error를 실어 보고를 끝낸다 - 그건 재시도해도
 * 같은 결과이므로 job을 붙잡아 둘 이유가 없다.
 *
 * Env:
 *   OCR_BROKER_URL       브로커 주소. 보통 http://<브로커 머신>:3100
 *   OCR_BROKER_SECRET    요청 서명용 공유 비밀 (필수). 브로커의 OCR_BROKER_SECRET, 확장 팝업의
 *                        "공유 비밀"과 같은 값이어야 한다
 *   OCR_WORKER_INTERVAL_MS  기본 60000
 *   OCR_WORKER_ID        로그·lease 표시용
 */

import path from "path";
import { WorkerQueue } from "./worker-queue";
import { jobSignal, checkCancellation, runCancellable, JobCancelled } from "./job-cancellation";
import nodeCrypto from "crypto";
import { execFile } from "child_process";
import { promisify } from "util";
import { gzip as gzipCallback } from "zlib";

import { ensureModelsDownloaded } from "./model-downloader";
import { initOCR, parseSearchLists, parseKeywordBlocks, performOCR, KeywordBlock } from "./ocr";
import { loadConfig, PROJECT_ROOT } from "./config";
import { appendAnalysisLog, summarizeAnalysisError } from "./analysis-log";
import { CacheWindow, JobImageCache, TimedImageResultCache } from "./job-image-cache";

const execFileAsync = promisify(execFile);
const gzip = promisify(gzipCallback);

const MODELS_DIR = path.join(PROJECT_ROOT, "models");

const BROKER_URL = (process.env.OCR_BROKER_URL || "http://localhost:3100").replace(/\/+$/, "");
const BROKER_SECRET: string = require(path.join(PROJECT_ROOT, "scripts/shared-secret.cjs")).readSecret();
const INTERVAL_MS = Number(process.env.OCR_WORKER_INTERVAL_MS || 60000);
const WORKER_ID = process.env.OCR_WORKER_ID || `imageanalyzer-${process.pid}`;
// Broker requests carry JSON rather than media bytes. Bound connection and body reads so a
// stalled socket cannot hold the single polling loop forever.
const BROKER_REQUEST_TIMEOUT_MS = 60000;
const BROKER_RESPONSE_MAX_BYTES = 8 * 1024 * 1024;
let brokerAcceptsGzip = false;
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
}

/**
 * 요청 서명 (스킴 OCR1)
 *
 *   Authorization: OCR1 ts=<unix ms>,nonce=<hex>,sig=<hex>
 *   서명 대상: METHOD \n path+query \n ts \n nonce \n sha256hex(body)
 *   sig      = HMAC-SHA256(secret, 위 문자열), hex
 *
 * 비밀값 자체는 회선을 지나지 않고 요청에 대한 서명만 지나간다. 정적 토큰이었다면 경로 위의
 * 관찰자가 그대로 주워 재사용할 수 있다. ts가 가로챈 요청에 만료를 주고, nonce가 그 창 안에서의
 * 재전송을 막는다.
 *
 * 응답에는 `X-Ocr-Signature = HMAC(secret, nonce \n sha256hex(body))`가 붙는다. **이 요청의**
 * nonce에 묶여 있으므로 응답 재전송이 불가능하고, 포트만 차지한 프로그램(/health handshake를
 * 위조한 경우 포함)을 첫 실호출에서 걸러낸다.
 *
 * 이 형식은 브로커(ocr-broker/server.js)와 확장(ocr-queue-client.js)에도 동일하게 있다.
 * 리포가 다른 별개 배포물이라 코드로 공유할 수 없으니 어긋나면 안 된다.
 */
function sha256Hex(text: string | Buffer): string {
  return nodeCrypto.createHash("sha256").update(text).digest("hex");
}

function hmacHex(payload: string): string {
  return nodeCrypto.createHmac("sha256", BROKER_SECRET).update(payload, "utf8").digest("hex");
}

/** 브로커가 돌려준 HTTP status를 실은 에러. 호출자가 409를 메시지 파싱 없이 구분한다. */
type BrokerError = Error & { status?: number };

async function readBrokerBody(response: Response): Promise<Buffer> {
  const reader = response.body?.getReader();
  if (!reader) return Buffer.alloc(0);
  const chunks: Buffer[] = [];
  let size = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return Buffer.concat(chunks, size);
      size += value.byteLength;
      if (size > BROKER_RESPONSE_MAX_BYTES) {
        await reader.cancel();
        throw new Error("broker response too large (> 8 MiB decoded)");
      }
      chunks.push(Buffer.from(value.buffer, value.byteOffset, value.byteLength));
    }
  } finally {
    reader.releaseLock();
  }
}

async function brokerFetch(pathname: string, init: RequestInit = {}): Promise<any> {
  const method = (init.method || "GET").toUpperCase();
  const bodyText = typeof init.body === "string" ? init.body : "";
  let body = Buffer.from(bodyText, "utf8");
  const headers: Record<string, string> = { "Content-Type": "application/json", "Accept-Encoding": "gzip" };
  if (brokerAcceptsGzip && body.length >= 1024) {
    const compressed = await gzip(body, { level: 1 });
    if (body.length - compressed.length >= Math.max(64, Math.ceil(body.length * 0.05))) {
      body = compressed;
      headers["Content-Encoding"] = "gzip";
    }
  }

  let nonce = "";
  if (BROKER_SECRET) {
    const ts = String(Date.now());
    nonce = nodeCrypto.randomBytes(12).toString("hex");
    const payload = [method, pathname, ts, nonce, sha256Hex(body)].join("\n");
    headers["Authorization"] = `OCR1 ts=${ts},nonce=${nonce},sig=${hmacHex(payload)}`;
  }

  const controller = new AbortController();
  const timeoutMs = pathname === "/queue/sync" ? 75000 : BROKER_REQUEST_TIMEOUT_MS;
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let response: Response;
  let responseBody: Buffer;
  try {
    response = await fetch(`${BROKER_URL}${pathname}`, {
      ...init,
      body: init.body === undefined || init.body === null ? undefined : body,
      headers: { ...headers, ...(init.headers as Record<string, string> | undefined) },
      signal: controller.signal,
      redirect: "error",
    });
    // 응답 헤더만 도착하고 본문이 멈춘 경우에도 다음 폴링으로 넘어가야 한다.
    responseBody = await readBrokerBody(response);
  } catch (e) {
    if (controller.signal.aborted) {
      const timeoutError = new Error(`broker request timeout after ${timeoutMs}ms - path: ${pathname}`) as Error & { cause?: unknown };
      timeoutError.cause = e;
      throw timeoutError;
    }
    throw e;
  } finally {
    clearTimeout(timer);
  }

  // Fetch decodes HTTP gzip before exposing the body. Verify those original JSON
  // bytes; request signatures instead cover the bytes uploaded on the wire.
  // /health는 설계상 서명이 없다 (handshake이며 그것으로 아무것도 신뢰하지 않는다).
  if (BROKER_SECRET && nonce && pathname !== "/health") {
    const responseSignature = response.headers.get("x-ocr-signature");
    if (responseSignature !== hmacHex(`${nonce}\n${sha256Hex(responseBody)}`)) {
      // An unsigned gateway error and a signed response with the wrong key need different
      // diagnoses. Do not trust the unverified body or treat its HTTP status as a BrokerError.
      throw new Error(`response signature mismatch - path: ${pathname}, httpStatus: ${response.status}, signature: ${responseSignature ? "present" : "missing"}, bodyBytes: ${responseBody.length}`);
    }
    brokerAcceptsGzip = (response.headers.get("accept-encoding") || "").split(",").some(value => value.trim().toLowerCase() === "gzip");
  }

  const text = responseBody.toString("utf8");
  if (!response.ok) {
    const err = new Error(`HTTP ${response.status}${text ? ` ${text.slice(0, 200)}` : ""}`) as BrokerError;
    err.status = response.status;
    throw err;
  }

  return JSON.parse(text);
}

/**
 * 기동 시 상대가 정말 브로커인지 확인한다.
 *
 * 포트를 쥐고 있는 것과 브로커인 것은 다르다. 다른 프로그램이 그 포트를 잡고 있으면 claim이
 * 매번 빈 응답처럼 보여 "할 일이 없다"와 구분되지 않고, 워커는 영원히 조용히 놀게 된다.
 *
 * 두 실패를 구분한다:
 *  - 닿지 않음 → 경고만. 브로커가 아직 안 떴을 수 있으므로 계속 폴링한다
 *  - 닿았는데 브로커가 아님 → 설정이 틀린 것이고 폴링해도 낫지 않으므로 즉시 종료한다
 */
async function verifyBroker(): Promise<void> {
  let health: any;
  try {
    health = await brokerFetch("/health");
  } catch (e: any) {
    console.warn(`Broker not reachable yet - broker: ${BROKER_URL}, error: ${summarizeAnalysisError(e)} (계속 폴링한다. 브로커가 아직 안 떴거나 방화벽이 막고 있을 수 있다)`);
    return;
  }

  if (health?.service !== "ocr-broker") {
    console.error(`Not the OCR broker - broker: ${BROKER_URL}, service: ${health?.service ?? "none"} (다른 프로그램이 이 포트를 잡고 있다. OCR_BROKER_URL과 브로커 포트를 확인할 것)`);
    process.exit(1);
  }

  console.log(`Broker verified - broker: ${BROKER_URL}, protocol: ${health.protocol}, jobs: ${health.jobs}, results: ${health.results}`);
}

const queue = new WorkerQueue<Job>();
const kinds = FULL_MODE ? ["ocr", "image"] : ["ocr"];

function claimRequest() {
  const cacheKeys = [...ocrResultCache.probeKeys(64), ...visionResultCache.probeKeys(64)];
  return { max: 1, workerId: WORKER_ID, watchCancellation: true, includeRelated: FULL_MODE,
    kinds, cacheKeys, queueCursor: queue.cursor, relatedPending: queue.pending > 0 };
}

async function receiveQueue(data: any, active?: () => boolean) {
  for (;;) {
    if (active && !active()) return;
    if (data.cacheWindows) {
      ocrResultCache.sync(data.cacheWindows);
      visionResultCache.sync(data.cacheWindows);
      for (const job of data.jobs || []) job.cacheWindows = data.cacheWindows;
    }
    queue.receive(data);
    if (!data.queueSync?.more) return;
    data = await brokerFetch("/queue/sync", {
      method: "POST", body: JSON.stringify({ kinds, queueCursor: queue.cursor }),
    });
  }
}

function watchClaim(job: Job) {
  if (!job.cancelToken) return undefined;
  let deadline = queue.nextCheck(performance.now());
  return async (active: () => boolean) => {
    const data = await brokerFetch("/queue/sync", { method: "POST", body: JSON.stringify({
      jobId: job.jobId, cancelToken: job.cancelToken, wait: true,
      waitMs: Math.max(1, Math.ceil(deadline - performance.now())), kinds, queueCursor: queue.cursor,
    }) });
    if (!data.cancelled && active()) {
      await receiveQueue(data, active);
      do { deadline += 60000; } while (deadline <= performance.now());
    }
    return data;
  };
}

async function claimJob(next?: any): Promise<Job | null> {
  if (next) await receiveQueue(next);
  else if (!queue.pending) {
    await receiveQueue(await brokerFetch("/claim", { method: "POST", body: JSON.stringify(claimRequest()) }));
  }
  return queue.take() || null;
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

async function fetchImageOnce(url: string): Promise<Buffer> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), IMAGE_FETCH_TIMEOUT_MS);
  try {
    for (let redirects = 0; redirects <= 5; redirects++) {
      if (!isAllowedImageUrl(url)) throw new Error("image URL rejected");
      const signal = jobSignal();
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
      if (Number(response.headers.get("content-length")) > 32 * 1024 * 1024) {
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
          if (size > 32 * 1024 * 1024) throw new Error("image exceeds 32 MiB");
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

  for (const [imageIndex, url] of job.imageUrls.entries()) {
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
      continue;
    }
    if (!isAllowedImageUrl(url)) {
      // 정상 job에는 절대 나오지 않는다. 나왔다면 브로커에 이상한 것이 들어온 것이므로
      // 눈에 띄게 남긴다.
      console.warn(`Image URL rejected - jobId: ${job.jobId}, url: ${url} (허용 호스트: ${[...ALLOWED_IMAGE_HOSTS].join(", ")})`);
      appendAnalysisLog({ event: "image_result", ...imageRef, status: "rejected_url" });
      continue;
    }

    const started = Date.now();
    const brokerKey = job.mediaCacheKeys?.[imageIndex];
    const cached = !job.analysisOnly && !job.forceAnalysis ? ocrResultCache.get(url, analysisKey) : undefined;
    let result = cached?.result;
    let imageSha256 = cached?.imageSha256;
    let bytes = cached?.bytes;
    let reusedFromImageUrl: string | undefined;
    if (!cached) {
      const buffer = await fetchImage(url);
      checkCancellation();
      if (!buffer) {
        appendAnalysisLog({ event: "image_result", ...imageRef, status: "fetch_failed" });
        continue;
      }
      imageSha256 = nodeCrypto.createHash("sha256").update(buffer).digest("hex");
      bytes = buffer.length;
      try {
        ({ result, reusedFromImageUrl } = await analyzed.getOrAnalyze(
          imageSha256, url, () => performOCR(buffer, searchLists, cfg.ocr),
        ));
      } catch (e: any) {
        checkCancellation();
        appendAnalysisLog({ event: "image_result", ...imageRef, status: "ocr_failed", imageSha256, error: e.message });
        throw e;
      }
      checkCancellation();
      if (!job.analysisOnly) ocrResultCache.set(url, analysisKey, result, imageSha256, bytes, brokerKey,
        brokerKey ? job.cacheWindows?.[brokerKey] : undefined);
    }
    if (!result) throw new Error("OCR result missing after cache lookup");
    fetched++;
    regions += result.regions;
    for (const line of result.found) found.add(line);
    for (const keyword of result.matchedKeywords) matchedKeywords.add(keyword);
    for (const detail of result.detail) {
      if (detail.keyword && detail.excludedBy.length) excluded.push({ imageUrl: url, keyword: detail.keyword, terms: detail.excludedBy });
    }
    appendAnalysisLog({
      event: "image_result", ...imageRef, status: cached ? "cached" : reusedFromImageUrl ? "reused" : "analyzed", imageSha256,
      reusedFromImageUrl,
      bytes, found: result.found, detail: result.detail, regions: result.regions,
      elapsedMs: Date.now() - started,
    });
    console.log(
      `Image analyzed - jobId: ${job.jobId}, image: ${imageIndex + 1}/${job.imageUrls.length}, url: ${url}, ms: ${Date.now() - started}, regions: ${result.regions}, found: ${result.found.length}, source: ${cached ? "7d-url-cache" : reusedFromImageUrl ? "job-image-cache" : "inference"}, reusedFrom: ${reusedFromImageUrl || "none"}`,
    );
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
  const matches = [];
  const warnings: string[] = [];
  let fetched = 0;
  const cfg = loadConfig();
  const analyzed = new JobImageCache<Awaited<ReturnType<typeof analyzeNamedImage>>>();
  const { getDB } = await import("./db");
  const galleryRevision = (getDB().prepare("PRAGMA data_version").get() as { data_version: number }).data_version;
  const analysisKey = JSON.stringify([names.slice().sort(), cfg, galleryRevision]);
  for (const [imageIndex, url] of job.imageUrls.entries()) {
    const imageRef = { mode: "worker" as const, kind: "image" as const, workerId: WORKER_ID,
      attemptId, jobId: job.jobId, postUrl: job.postUrl, imageIndex, imageCount: job.imageUrls.length, imageUrl: url };
    appendAnalysisLog({ event: "image_request", ...imageRef, requestedNames: job.names, names, skippedNames });
    if (!names.length) {
      appendAnalysisLog({ event: "image_result", ...imageRef, status: "no_registered_names" });
      continue;
    }
    if (!isAllowedImageUrl(url)) {
      console.warn(`Image URL rejected - jobId: ${job.jobId}, url: ${url} (허용 호스트: ${[...ALLOWED_IMAGE_HOSTS].join(", ")})`);
      warnings.push(`image URL rejected: ${url}`);
      appendAnalysisLog({ event: "image_result", ...imageRef, status: "rejected_url" });
      continue;
    }
    const started = Date.now();
    const brokerKey = job.mediaCacheKeys?.[imageIndex];
    const cached = !job.analysisOnly && !job.forceAnalysis ? visionResultCache.get(url, analysisKey) : undefined;
    let result = cached?.result;
    let imageSha256 = cached?.imageSha256;
    let bytes = cached?.bytes;
    let reusedFromImageUrl: string | undefined;
    if (!cached) {
      let fetchError = "image fetch failed";
      const buffer = await fetchImage(url, error => { fetchError = error; });
      checkCancellation();
      if (!buffer) {
        warnings.push(`${url}: ${fetchError}`);
        appendAnalysisLog({ event: "image_result", ...imageRef, status: "fetch_failed", error: fetchError });
        continue;
      }
      imageSha256 = nodeCrypto.createHash("sha256").update(buffer).digest("hex");
      bytes = buffer.length;
      try {
        ({ result, reusedFromImageUrl } = await analyzed.getOrAnalyze(
          imageSha256, url, () => analyzeNamedImage(buffer, names, cfg),
        ));
      } catch (e: any) {
        checkCancellation();
        appendAnalysisLog({ event: "image_result", ...imageRef, status: "analysis_failed", imageSha256, error: summarizeAnalysisError(e) });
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
      reusedFromImageUrl, bytes, names, matches: result, elapsedMs: Date.now() - started });
    console.log(`Image analyzed - jobId: ${job.jobId}, image: ${imageIndex + 1}/${job.imageUrls.length}, url: ${url}, ms: ${Date.now() - started}, matches: ${result.length}, source: ${cached ? "7d-url-cache" : reusedFromImageUrl ? "job-image-cache" : "inference"}`);
  }
  const error = names.length > 0 && fetched === 0 ? `none of ${job.imageUrls.length} images could be fetched` : null;
  return { found: foundNames(matches, names, registeredKinds()), regions: 0, error, matches, skippedNames, warnings };
}

async function tick(): Promise<void> {
  let job: Job | null;
  try {
    job = await claimJob();
  } catch (e: any) {
    // 브로커가 꺼져 있거나 네트워크가 끊긴 상태. 다음 폴링에서 자연히 복구된다.
    recordBrokerClaimFailure(e);
    console.warn(`Claim failed - broker: ${BROKER_URL}, error: ${summarizeAnalysisError(e)}`);
    return;
  }

  recordBrokerClaimSuccess(job);

  // 큐가 비면 한 번만 상태를 내고, 이후 콘솔과 파일에 각각 드문 heartbeat를 남긴다.
  while (job) {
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
        try {
          job = await claimJob();
          recordBrokerClaimSuccess(job);
        } catch (claimError) {
          recordBrokerClaimFailure(claimError);
          return;
        }
        continue;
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
      return;
    }

    const elapsedMs = Date.now() - startedAt;
    let next;
    let deliveryStatus: "uploaded" | "already_completed" = "uploaded";
    try {
      const reportAt = performance.now();
      const reply = await brokerFetch(`/jobs/${encodeURIComponent(job.jobId)}/result`, {
        method: "POST",
        body: JSON.stringify({ ...payload, elapsedMs, cancelToken: job.cancelToken,
          ...(queue.cursor && { nextClaim: claimRequest() }) }),
      });
      queue.reported(reportAt);
      if (reply.matched && job.relatedJobId) {
        queue.discardRelated(job);
        console.log(`Related job cancelled - winner: ${job.jobId}, related: ${job.relatedJobId}`);
      }
      next = reply.next;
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
        return;
      }
    }
    appendAnalysisLog({ event: "job_delivery", mode: "worker", workerId: WORKER_ID, attemptId, jobId: job.jobId, status: deliveryStatus });

    // 대기 중인 job이 더 있으면 다음 폴링을 기다리지 않고 이어서 비운다. 노트북이 오래
    // 꺼져 있다가 켜졌을 때 1분에 하나씩 처리하면 하루치를 따라잡지 못한다.
    try {
      job = await claimJob(next);
    } catch (e: any) {
      recordBrokerClaimFailure(e);
      console.warn(`Claim failed - broker: ${BROKER_URL}, error: ${summarizeAnalysisError(e)}`);
      return;
    }
    recordBrokerClaimSuccess(job);
  }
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
  console.log(`Initializing ${FULL_MODE ? "OCR/image" : "OCR"} worker - broker: ${BROKER_URL}, intervalMs: ${INTERVAL_MS}, workerId: ${WORKER_ID}, auth: ${BROKER_SECRET ? "OCR1 signed" : "none"}`);
  console.log(
    BATTERY_SHUTDOWN_PERCENT > 0
      ? `Battery shutdown armed - threshold: ${BATTERY_SHUTDOWN_PERCENT}%, checkMs: ${BATTERY_CHECK_MS}, graceSec: ${BATTERY_SHUTDOWN_GRACE_SEC} (방전 중일 때만)`
      : "Battery shutdown disabled - set OCR_WORKER_BATTERY_SHUTDOWN_PERCENT to arm it",
  );

  // 모델 로드 전에 확인한다. 주소가 틀렸으면 ONNX를 몇 초 들여 올릴 이유가 없다.
  await verifyBroker();

  if (!BROKER_SECRET) throw new Error("OCR_BROKER_SECRET is required");
  await ensureModelsDownloaded(MODELS_DIR, !FULL_MODE);
  if (FULL_MODE) {
    const { initDB } = await import("./db");
    const { loadModels } = await import("./inference");
    initDB(path.join(PROJECT_ROOT, "db"));
    await loadModels(MODELS_DIR);
    const { assertFaceVerifierReady } = await import("./analyze");
    assertFaceVerifierReady();
  }
  await initOCR(MODELS_DIR);
  console.log(`Worker ready - kinds: ${FULL_MODE ? "ocr,image" : "ocr"}`);

  // 폴링 루프와 독립적으로 돈다 - 아래 for(;;)는 한 틱이 밀리면 그만큼 늦어지는데,
  // 배터리는 그 사이에도 계속 줄기 때문이다. 첫 확인은 즉시.
  if (BATTERY_SHUTDOWN_PERCENT > 0) {
    void checkBatteryAndMaybeShutdown();
    setInterval(() => {
      void checkBatteryAndMaybeShutdown();
    }, BATTERY_CHECK_MS).unref();
  }

  // 겹치지 않게 한 틱이 끝난 뒤에 다음 간격을 잰다. OCR은 장당 수십 초라 setInterval이면
  // 앞 틱이 끝나기 전에 다음 틱이 겹칠 수 있다.
  for (;;) {
    try {
      await tick();
    } catch (e: any) {
      console.error(`Tick failed - error: ${e.message}`);
    }
    await new Promise((resolve) => setTimeout(resolve, INTERVAL_MS));
  }
}

main().catch((err) => {
  console.error("Worker startup failed:", err);
  process.exit(1);
});
