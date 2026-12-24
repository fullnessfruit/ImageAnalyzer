/**
 * 분석 오케스트레이션. HTTP와 분리해 CLI(scripts/analyze.ts)에서도 같은 경로를 쓴다.
 */

import path from "path";
import fs from "node:fs/promises";
import { getDB, getGallery, l2normalize, Kind } from "./db";
import { checkCancellation } from "./job-cancellation";
import { performOCR, SearchList, OcrResult } from "./ocr";
import { cosineSimilarity, matchGallery, scoreEntry } from "./matching";
import { collectCandidate, CandidateConfig } from "./candidates";
import { parallelTasks, runImageTask } from "./inference-scheduling";

/** 후보 크롭이 쌓이는 곳. server/src 와 server/dist 어느 쪽에서 실행해도 프로젝트 루트를 가리킨다. */
const DATA_DIR = path.resolve(__dirname, "..", "..", "data");
import {
  alignedRegisteredFace,
  loadRaw,
  detectFaces,
  redetectSmallFace,
  detectAnimeFaces,
  detectAnimePersons,
  detectionsInside,
  alignFace,
  extractFaceEmbedding,
  extractFaceVerifierEmbedding,
  faceQualityOk,
  MIN_FACE_SIZE,
  extractCcipEmbedding,
  runTagger,
  costumeAnchorMatch,
  cropRegion,
  cropWithMask,
  hasArcFace,
  hasFaceVerifier,
  hasCcip,
  hasWdTagger,
  Box,
  Detection,
} from "./inference";

export interface Config {
  /**
   * face는 확정 판정 경계다. faceWeak는 검토용 하한이며, 신원별 오검출 분포가
   * 확인된 이름은 faceWeakByName으로 별도 하한을 둔다.
   */
  similarityThreshold: {
    face: number;
    faceWeak: number;
    faceWeakByName: Record<string, number>;
    facePose: number;
    faceVerify: number;
    faceVerifyPose: number;
    faceVerifyBelow: number;
    character: number;
    costume: number;
  };
  margin: { face: number; facePose: number; character: number; costume: number };
  ocr: { scoreThreshold: number; detScales: number[] };
  wdTagger: { characterTagThreshold: number };
  /**
   * WD-Tagger는 danbooru 로마자 태그(uehara_ayumu)를 내지만 갤러리 이름은 보통
   * 일본어 표기(上原歩夢)다. 두 경로의 출력을 같은 이름으로 통일하기 위한 매핑.
   */
  characterAliases: Record<string, string>;
  /**
   * 확정 매칭된 크롭을 data/_candidates/ 에 모아두는 설정. 갤러리에 자동으로 넣지는 않는다 -
   * 사람이 검토해서 data/faces|characters|costumes/ 로 옮긴 뒤 register를 돌린다.
   */
  candidates: CandidateConfig;
}

/**
 * 임계값은 모델마다 코사인 분포가 달라 서로 비교 불가능한 스케일 위에 있다.
 * 실제 얼굴과 다른 인물의 ArcFace 점수가 겹치므로 0.5만으로는 확정할 수 없다.
 * 기본 약한 하한은 0.28이지만 오검출이 확인된 두 이름은 이름별로 높인다.
 * 점수가 겹치는 확정 후보는 독립 모델이 승인된 같은 사람의 사진도 지지해야 한다.
 * 사진 속 실제 본인 얼굴의 약한 점수 분포는 아직 검증되지 않았다.
 * ArcFace에서 0.8 같은 값은 동일 인물조차 전부 기각한다.
 */
export const DEFAULT_CONFIG: Config = {
  similarityThreshold: {
    face: 0.5,
    faceWeak: 0.28,
    faceWeakByName: { "大西亜玖璃": 0.49, "楡井希実": 0.32 },
    facePose: 0.5,
    faceVerify: 0.575,
    faceVerifyPose: 0.52,
    faceVerifyBelow: 0.6,
    character: 0.85,
    costume: 0.52,
  },
  margin: { face: 0.06, facePose: 0.3, character: 0.04, costume: 0.05 },
  ocr: { scoreThreshold: 0.5, detScales: [960, 1600] },
  wdTagger: { characterTagThreshold: 0.6 },
  characterAliases: {},
  candidates: { enabled: true, dedupThreshold: 0.95, maxPerName: 50 },
};

export interface Match {
  name: string;
  score: number;
  margin: number;
  box?: Box;
  source?: string;
}

// Omitted targets preserve manual full analysis; an empty map disables vision.
export type AnalysisTargets = Partial<Record<Kind, ReadonlySet<string>>>;

export interface AnalyzeResult {
  ocr: OcrResult;
  /** 등록된 실사 인물의 얼굴. 사진·화면·등신대에 인쇄된 얼굴도 포함한다. */
  faces: Match[];
  /** 신원별 약한 하한 이상 face 미만. 원인과 무관하게 검토만 한다. */
  facesWeak: Match[];
  /** 등록된 태거 이름만 지지하고 CCIP는 임계값을 넘지 못한 검토용 결과. */
  charactersWeak: Match[];
  characters: Match[];
  costumes: Match[];
  _detections: { realFaces: number; animeFaces: number; animePersons: number; textRegions: number };
  _elapsedMs: number;
}

// Older approved galleries can predate the independent verifier model.
// Only derive a reference from the local approved image if the primary
// model reproduces its stored embedding. Never change the user's gallery.
export async function prepareFaceVerifier(): Promise<void> {
  if (!hasArcFace() || !hasFaceVerifier()) return assertFaceVerifierReady();
  const db = getDB();
  const rows = db.prepare(`
    SELECT p.name, p.image_path, p.embedding FROM embeddings p
    WHERE p.kind='face' AND p.space='arcface' AND p.auto=0
      AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.kind='face-verifier' AND e.image_path=p.image_path)
  `).all() as {name: string; image_path: string; embedding: Uint8Array}[];
  const root = path.resolve(DATA_DIR, "faces") + path.sep;
  const put = db.prepare("INSERT OR REPLACE INTO temp.derived_verifiers VALUES (?, ?, ?, ?)");
  await parallelTasks(rows.map(row => () => runImageTask(async () => {
    const filename = path.resolve(DATA_DIR, "..", row.image_path);
    const fail = () => new Error("Cannot verify the original approved face. Check the gallery and run npm run register:faces.");
    if (!filename.startsWith(root) || !(await fs.realpath(filename)).startsWith(root)) throw fail();
    const aligned = await alignedRegisteredFace(await fs.readFile(filename));
    if (!aligned) throw fail();
    const [primary, secondary] = await parallelTasks([
      () => extractFaceEmbedding(aligned), () => extractFaceVerifierEmbedding(aligned),
    ]);
    const original = new Float32Array(Uint8Array.from(row.embedding).buffer);
    if (!primary || primary.length !== original.length || !(cosineSimilarity(primary, original) >= 0.99999)) throw fail();
    if (!secondary) throw fail();
    put.run(row.image_path, row.name, row.embedding, Buffer.from(secondary.buffer, secondary.byteOffset, secondary.byteLength));
  })));
  assertFaceVerifierReady();
}

/** Every approved primary reference needs an independent verifier. */
export function assertFaceVerifierReady(): void {
  const primary = getGallery("face", "arcface");
  if (primary.length === 0) return;
  if (!hasArcFace()) throw new Error("Primary face models missing; run setup and restart the full worker/server");
  if (!hasFaceVerifier()) throw new Error("Face verifier model missing; run setup and restart the full worker/server");
  const verifier = new Map(getGallery("face-verifier", "glintr100").map((entry) => [entry.name, entry.vectors.length]));
  if (primary.some((entry) => verifier.get(entry.name) !== entry.vectors.length)) {
    throw new Error("Face verifier gallery incomplete; run npm run register:faces before starting the full worker/server");
  }
}

/**
 * 실사 인물. ArcFace는 5점 유사변환으로 정규 템플릿에 워프된 얼굴로만 학습되었으므로
 * 랜드마크가 없으면 임베딩이 분포 밖이 된다 - 등록하지도 질의하지도 않는다.
 */
async function recognizeFaces(
  imageBuffer: Buffer,
  faces: Detection[],
  cfg: Config,
  names?: ReadonlySet<string>,
): Promise<{ strong: Match[]; weak: Match[] }> {
  const empty = { strong: [], weak: [] };
  if (!hasArcFace() || faces.length === 0) return empty;
  const gallery = getGallery("face", "arcface");
  if (gallery.length === 0) return empty;
  assertFaceVerifierReady();
  const verifierGallery = getGallery("face-verifier", "glintr100");
  const verifier = new Map(verifierGallery.map((entry) => [entry.name, entry] as const));

  const raw = await loadRaw(imageBuffer);

  // Preserve the eight-pass budget and give 30–39px faces their existing priority.
  const minSide = (det: Detection) => Math.min(det.box[2], det.box[3]);
  const smallFaces = faces.filter(det => minSide(det) < MIN_FACE_SIZE);
  const eligible = smallFaces.filter(det => det.landmarks && Math.max(det.box[2], det.box[3]) <= 60 &&
    (minSide(det) >= 30 ? det.confidence >= 0.75 : minSide(det) >= 24 && det.confidence >= 0.85));
  eligible.sort((a, b) => Number(minSide(b) >= 30) - Number(minSide(a) >= 30) || b.confidence - a.confidence);
  const retryFaces = new Set(eligible.slice(0, 8));
  if (smallFaces.length) {
    console.log(`[face-small] candidates: ${smallFaces.length}, eligible: ${eligible.length}, selected: ${retryFaces.size}, below24px: ${smallFaces.filter(det => minSide(det) < 24).length}`);
  }
  const weakThresholdFor = (name: string): number => {
    const override = cfg.similarityThreshold.faceWeakByName?.[name];
    return typeof override === "number" && Number.isFinite(override) &&
      override >= 0 && override <= cfg.similarityThreshold.face
      ? override
      : cfg.similarityThreshold.faceWeak;
  };

  const results = await parallelTasks(faces.map(det => async () => {
    const strong: Match[] = [];
    const weak: Match[] = [];

    checkCancellation();
    if (!det.landmarks) return { strong, weak };
    const small = det.box[2] < MIN_FACE_SIZE || det.box[3] < MIN_FACE_SIZE;
    if (small && !retryFaces.has(det)) return { strong, weak };
    let recognitionRaw = raw;
    let recognitionDet = det;
    if (small) {
      const started = Date.now();
      const rescanned = await redetectSmallFace(raw, det);
      const status = !rescanned ? "no-face" : faceQualityOk(rescanned.detection) ? "ready" : "pose-rejected";
      console.log(`[face-small] recheck - originalBox: ${JSON.stringify(det.box.map(Math.round))}, enlargedBox: ${JSON.stringify(rescanned?.detection.box.map(Math.round) ?? null)}, status: ${status}, ms: ${Date.now() - started}`);
      if (status !== "ready" || !rescanned) return { strong, weak };
      recognitionRaw = rescanned.raw;
      recognitionDet = rescanned.detection;
    }
    const extremePose = !faceQualityOk(recognitionDet);

    const aligned = alignFace(recognitionRaw, recognitionDet.landmarks!);
    const embedding = await extractFaceEmbedding(aligned);
    if (!embedding) return { strong, weak };

    // 측면·하향 얼굴은 5점 정합이 불안정하므로 더 높은 점수와 큰 신원 간격을 요구한다.
    // 원본 작은 얼굴은 재검출 후에도 포즈 품질을 통과해야 이 경로에 들어온다.
    const best = matchGallery(
      embedding,
      gallery,
      extremePose ? cfg.similarityThreshold.facePose : weakThresholdFor,
      extremePose ? cfg.margin.facePose : cfg.margin.face,
      extremePose ? "face-pose" : "face",
    );
    if (!best || (names && !names.has(best.name))) return { strong, weak };

    // R50의 경계 점수는 실제 작은 굿즈 얼굴과 다른 사람의 얼굴이 겹친다.
    // 이 구간의 확정 후보만 독립 학습된 모델로 확인해 운영 중 새 반례 등록을 요구하지 않는다.
    if ((minSide(det) < 30 || best.score < cfg.similarityThreshold.faceVerifyBelow) &&
        (extremePose || best.score >= cfg.similarityThreshold.face)) {
      const secondEmbedding = await extractFaceVerifierEmbedding(aligned);
      if (!secondEmbedding) throw new Error("Face verifier model unavailable");
      const secondScore = scoreEntry(secondEmbedding, verifier.get(best.name)!, "hybrid");
      const threshold = extremePose ? cfg.similarityThreshold.faceVerifyPose : cfg.similarityThreshold.faceVerify;
      const secondBest = matchGallery(secondEmbedding, verifierGallery, threshold, 0);
      if (!secondBest || secondBest.name !== best.name) {
        console.log(`[face-verifier] REJECT - name: ${best.name}, faceScore: ${best.score.toFixed(4)}, verifierScore: ${secondScore.toFixed(4)}, verifierBest: ${secondBest?.name ?? "none"}, threshold: ${threshold}`);
        return { strong, weak };
      }
    }

    const match: Match = {
      name: best.name,
      score: +best.score.toFixed(4),
      margin: +best.margin.toFixed(4),
      box: det.box.map(Math.round) as Box,
      source: small ? "arcface-small" : extremePose ? "arcface-pose" : undefined,
    };
    if (extremePose) {
      // 등록기가 거르는 포즈다. 강한 증거가 있을 때 보고하되 갤러리 후보로 수집하지 않는다.
      strong.push(match);
      return { strong, weak };
    }
    if (best.score >= cfg.similarityThreshold.face) {
      strong.push(match);
      // 확정된 것만 후보로 모은다. 등록 시 SCRFD가 다시 얼굴을 찾아야 하므로
      // 박스를 60% 넓혀 여유를 준 크롭을 남긴다.
      const [x, y, w, h] = det.box;
      const pad = 0.6;
      // 작은 원본 얼굴은 검토 후 등록해도 40px 게이트에서 탈락하므로 후보로 모으지 않는다.
      if (!small) await collectCandidate({
        dataDir: DATA_DIR,
        kind: "face",
        space: "arcface",
        name: best.name,
        embedding,
        crop: await cropRegion(imageBuffer, [x - w * pad / 2, y - h * pad / 2, w * (1 + pad), h * (1 + pad)]),
        score: best.score,
        source: "arcface",
        config: cfg.candidates,
      });
    } else weak.push(match);
    return { strong, weak };
  }));
  return { strong: results.flatMap(result => result.strong), weak: results.flatMap(result => result.weak) };
}

/**
 * 캐릭터. **등록한 캐릭터만 보고한다.**
 *
 * 신원 판정의 주축은 CCIP다 - 갤러리 기반이라 등록만 되어 있으면 어떤 캐릭터든 잡고,
 * 서로 다른 작가·화풍의 같은 캐릭터를 positive로 학습해서 등록 1장으로도 의상·구도가
 * 달라진 이미지를 매칭한다(실측: 1장 등록 → 다른 의상 0.85, 다른 교복 0.87).
 *
 * WD-Tagger는 보조 신호일 뿐이다. 어휘가 약 2,751종으로 고정돼 있어 신작 캐릭터를
 * 아예 모른다 - 蓮ノ空 학원 캐릭터는 12명 전원이 어휘에 없다. 그래서 태거가 낸 이름은
 * 갤러리에 등록된 것만 통과시키되 CCIP가 기각하면 검토용 약한 결과로 분리한다.
 * CCIP가 확정하면 태거는 돌리지 않는다. 신원 결과가 이미 정해졌기 때문이다.
 */
async function recognizeCharacters(
  imageBuffer: Buffer,
  persons: Detection[],
  cfg: Config,
  names?: ReadonlySet<string>,
): Promise<{ strong: Match[]; weak: Match[] }> {
  const ccipGallery = hasCcip() ? getGallery("character", "ccip") : [];
  const registered = new Set(ccipGallery.map((g) => g.name));
  if (registered.size === 0) return { strong: [], weak: [] };


  // 캐릭터 영역이 없으면 이미지 전체를 하나의 영역으로 본다.
  const regions: (Box | null)[] = persons.length > 0 ? persons.map((p) => p.box) : [null];

  const results = await parallelTasks(regions.map(box => async () => {
    const strong: Match[] = [];
    const weak: Match[] = [];

    checkCancellation();
    const buf = box ? await cropRegion(imageBuffer, box) : imageBuffer;
    const embedding = ccipGallery.length > 0 ? await extractCcipEmbedding(buf) : null;
    const best = embedding
      ? matchGallery(embedding, ccipGallery, cfg.similarityThreshold.character, cfg.margin.character, "character")
      : null;
    if (best && embedding) {
      if (names && !names.has(best.name)) return { strong, weak };
      strong.push({
        name: best.name,
        score: +best.score.toFixed(4),
        margin: +best.margin.toFixed(4),
        box: box ? box.map(Math.round) as Box : undefined,
        source: "ccip",
      });
      await collectCandidate({
        dataDir: DATA_DIR,
        kind: "character",
        space: "ccip",
        name: best.name,
        embedding,
        crop: buf,
        score: best.score,
        source: "ccip",
        config: cfg.candidates,
      });
      return { strong, weak };
    }

    // CCIP가 확정하지 못했을 때만 태거를 실행한다. 태거는 등록된 이름 중
    // 가장 높은 하나만 검토용으로 남기며, 높은 확률도 확정 신원을 뜻하지 않는다.
    if (hasWdTagger()) {
      const result = await runTagger(buf, cfg.wdTagger.characterTagThreshold);
      let tagged: { name: string; prob: number } | null = null;
      for (const c of result?.characters ?? []) {
        const name = cfg.characterAliases[c.name] ?? c.name;
        if (!registered.has(name)) continue;
        if (!tagged || c.prob > tagged.prob) tagged = { name, prob: c.prob };
      }
      if (!tagged || (names && !names.has(tagged.name))) return { strong, weak };

      // 태거는 겹친 인물 크롭에도 높은 확률로 잘못된 이름을 낼 수 있다.
      // CCIP가 기각한 경우에는 신원을 확정하거나 후보 갤러리에 쓰지 않는다.
      weak.push({
        name: tagged.name,
        score: +tagged.prob.toFixed(4),
        margin: 0,
        box: box ? box.map(Math.round) as Box : undefined,
        source: "tagger",
      });
    }
    return { strong, weak };
  }));
  return { strong: results.flatMap(result => result.strong), weak: results.flatMap(result => result.weak) };
}

/**
 * 캐릭터 의상.
 *
 * 요구사항이 "다른 그림체로 그려져도, 다른 캐릭터가 입고 있어도 같은 의상으로 발견"이라
 * CLIP·CCIP 임베딩은 쓸 수 없다 - 전자는 화풍을, 후자는 착용자 신원을 함께 인코딩하므로
 * 둘 중 하나만 바뀌어도 거리가 벌어진다. 대신 WD-Tagger의 의류 태그 확률 벡터를 쓴다.
 * 태그는 의미 단위라 화풍에 불변이고, 옷만 기술하므로 착용자에도 불변이다.
 * 머리·얼굴은 마스킹해 신원 단서를 제거한다.
 * 한 이름에 여러 의상 변형이 등록될 수 있으므로 각 참조 중 가장 가까운 것을 판정한다.
 */
async function recognizeCostumes(
  imageBuffer: Buffer,
  persons: Detection[],
  animeFaces: Detection[],
  cfg: Config,
  names?: ReadonlySet<string>,
): Promise<Match[]> {
  if (!hasWdTagger()) return [];
  const gallery = getGallery("costume", "wdtag");
  if (gallery.length === 0 || persons.length === 0) return [];

  const results = await parallelTasks(persons.map(person => async () => {
    const matches: Match[] = [];

    checkCancellation();
    const heads = detectionsInside(person.box, animeFaces).map((f) => f.box);
    const region = await cropWithMask(imageBuffer, person.box, heads);

    const tagged = await runTagger(region, cfg.wdTagger.characterTagThreshold);
    if (!tagged) return matches;

    const anchorCompatibleGallery = gallery.map(entry => ({
      ...entry,
      vectors: entry.vectors.filter(reference => costumeAnchorMatch(tagged.costumeVector, reference)),
    })).filter(entry => entry.vectors.length > 0);
    const best = matchGallery(
      l2normalize(tagged.costumeVector),
      anchorCompatibleGallery,
      cfg.similarityThreshold.costume,
      cfg.margin.costume,
      "costume",
      "max",
    );
    if (best && (!names || names.has(best.name))) {
      matches.push({
        name: best.name,
        score: +best.score.toFixed(4),
        margin: +best.margin.toFixed(4),
        box: person.box.map(Math.round) as Box,
        source: tagged.topClothing.slice(0, 6).map((t) => t.name).join(","),
      });
      await collectCandidate({
        dataDir: DATA_DIR,
        kind: "costume",
        space: "wdtag",
        name: best.name,
        embedding: tagged.costumeVector,
        crop: region,
        score: best.score,
        source: "wdtag",
        config: cfg.candidates,
      });
    }
    return matches;
  }));
  return results.flat();
}

export function analyzeImage(imageBuffer: Buffer, searchLists: SearchList[], cfg: Config, targets?: AnalysisTargets): Promise<AnalyzeResult> {
  return runImageTask(() => analyzeAdmittedImage(imageBuffer, searchLists, cfg, targets));
}

async function analyzeAdmittedImage(
  imageBuffer: Buffer,
  searchLists: SearchList[],
  cfg: Config,
  targets?: AnalysisTargets,
): Promise<AnalyzeResult> {
  const started = Date.now();
  const enabled = (kind: Kind) => targets === undefined || (targets[kind]?.size ?? 0) > 0;
  const facesEnabled = enabled("face");
  const charactersEnabled = enabled("character");
  const costumesEnabled = enabled("costume");

  // Each recognition branch waits only for the detections it consumes. Shared
  // anime detections live inside the same cancellation scope as all consumers.
  let realFaces: Detection[] = [], animeFaces: Detection[] = [], animePersons: Detection[] = [];
  let persons: Promise<Detection[]> | undefined;
  const detectPersons = () => persons ??= detectAnimePersons(imageBuffer).then(value => animePersons = value);
  const [ocr, faces, characters, costumes] = await parallelTasks([
    () => performOCR(imageBuffer, searchLists, cfg.ocr),
    async () => {
      if (!facesEnabled) return { strong: [], weak: [] };
      realFaces = await detectFaces(imageBuffer);
      return recognizeFaces(imageBuffer, realFaces, cfg, targets?.face);
    },
    async () => charactersEnabled
      ? recognizeCharacters(imageBuffer, await detectPersons(), cfg, targets?.character) : { strong: [], weak: [] },
    async () => {
      if (!costumesEnabled) return [];
      const [detectedPersons, detectedFaces] = await parallelTasks([
        detectPersons, () => detectAnimeFaces(imageBuffer),
      ]);
      animeFaces = detectedFaces;
      return recognizeCostumes(imageBuffer, detectedPersons, animeFaces, cfg, targets?.costume);
    },
  ], 4);

  return {
    ocr,
    faces: faces.strong,
    facesWeak: faces.weak,
    characters: characters.strong,
    charactersWeak: characters.weak,
    costumes,
    _detections: {
      realFaces: realFaces.length,
      animeFaces: animeFaces.length,
      animePersons: animePersons.length,
      textRegions: ocr.regions,
    },
    _elapsedMs: Date.now() - started,
  };
}
