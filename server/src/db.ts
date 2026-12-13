/**
 * 임베딩 저장소.
 *
 * 과제(kind)와 임베딩 공간(space)을 분리해 저장한다. ArcFace / CCIP / WD-Tagger는
 * 서로 다른 기하를 가진 공간이라 코사인 값을 섞어 비교하면 무의미하다. space가 다르면
 * 애초에 조회되지 않도록 스키마 수준에서 막는다.
 */

import { DatabaseSync } from "node:sqlite";
import path from "path";
import fs from "fs";

/** face-verifier는 승인된 얼굴 사진의 독립 모델 벡터이며 별도 판정 대상은 아니다. */
export type Kind = "face" | "face-verifier" | "character" | "costume";
/** 임베딩을 만든 모델. 같은 space끼리만 비교 가능하다. */
export type Space = "arcface" | "glintr100" | "ccip" | "wdtag";

let db: DatabaseSync;

export function initDB(dbDir: string): DatabaseSync {
  fs.mkdirSync(dbDir, { recursive: true });
  const dbPath = path.join(dbDir, "embeddings.db");
  if (db?.isOpen) db.close();
  db = new DatabaseSync(dbPath);
  db.exec("PRAGMA busy_timeout=5000");

  db.exec(`
    CREATE TABLE IF NOT EXISTS embeddings (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      kind TEXT NOT NULL,
      space TEXT NOT NULL,
      name TEXT NOT NULL,
      image_path TEXT NOT NULL,
      embedding BLOB NOT NULL,
      auto INTEGER NOT NULL DEFAULT 0,
      created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
      UNIQUE (kind, image_path)
    );
    CREATE INDEX IF NOT EXISTS idx_embeddings_lookup ON embeddings (kind, space);

    CREATE TEMP TABLE derived_verifiers (
      image_path TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      original BLOB NOT NULL,
      embedding BLOB NOT NULL
    );

    CREATE TABLE IF NOT EXISTS candidates (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      kind TEXT NOT NULL,
      space TEXT NOT NULL,
      name TEXT NOT NULL,
      file_path TEXT NOT NULL UNIQUE,
      embedding BLOB NOT NULL,
      score REAL NOT NULL,
      source TEXT NOT NULL,
      created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX IF NOT EXISTS idx_candidates_lookup ON candidates (kind, name);
  `);

  console.log(`Database initialized - path: ${dbPath}`);
  return db;
}

export function getDB(): DatabaseSync {
  if (!db) throw new Error("Database not initialized. Call initDB first.");
  return db;
}

export function isImageRegistered(kind: Kind, imagePath: string): boolean {
  return !!getDB().prepare(`SELECT id FROM embeddings WHERE kind = ? AND image_path = ?`).get(kind, imagePath);
}

export function insertEmbedding(
  kind: Kind,
  space: Space,
  name: string,
  imagePath: string,
  embedding: Float32Array,
  auto = false,
): void {
  getDB()
    .prepare(
      `INSERT OR REPLACE INTO embeddings (kind, space, name, image_path, embedding, auto)
       VALUES (?, ?, ?, ?, ?, ?)`,
    )
    .run(kind, space, name, imagePath, Buffer.from(embedding.buffer, embedding.byteOffset, embedding.byteLength), auto ? 1 : 0);
}

/** 한 신원에 등록된 모든 임베딩과 그 평균(centroid). */
export interface GalleryEntry {
  name: string;
  /** L2 정규화된 개별 등록 임베딩. */
  vectors: Float32Array[];
  /** vectors의 평균을 다시 L2 정규화한 것. 등록 노이즈를 상쇄한다. */
  centroid: Float32Array;
}

// Copy the exact SQLite BLOB range to its own aligned array before reading floats.
function bufferToFloat32(buf: Uint8Array): Float32Array {
  return new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
}

export function l2normalize(v: Float32Array): Float32Array {
  let norm = 0;
  for (let i = 0; i < v.length; i++) norm += v[i] * v[i];
  norm = Math.sqrt(norm);
  if (norm === 0) return v;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / norm;
  return out;
}

export function getGallery(kind: Kind, space: Space): GalleryEntry[] {
  const extra = kind === "face-verifier" && space === "glintr100" ? `
    UNION ALL SELECT d.name, d.embedding FROM temp.derived_verifiers d
      JOIN embeddings p ON p.image_path=d.image_path AND p.name=d.name AND p.embedding=d.original
      WHERE p.kind='face' AND p.space='arcface' AND p.auto=0
        AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.kind='face-verifier' AND e.image_path=d.image_path)
  ` : "";
  const rows = getDB()
    .prepare(`SELECT name, embedding FROM embeddings WHERE kind = ? AND space = ?` + extra)
    .all(kind, space) as { name: string; embedding: Uint8Array }[];

  const byName = new Map<string, Float32Array[]>();
  for (const row of rows) {
    const vec = l2normalize(bufferToFloat32(row.embedding));
    const list = byName.get(row.name);
    if (list) list.push(vec);
    else byName.set(row.name, [vec]);
  }

  const entries: GalleryEntry[] = [];
  for (const [name, vectors] of byName) {
    const dim = vectors[0].length;
    const sum = new Float32Array(dim);
    for (const v of vectors) {
      for (let i = 0; i < dim; i++) sum[i] += v[i];
    }
    for (let i = 0; i < dim; i++) sum[i] /= vectors.length;
    entries.push({ name, vectors, centroid: l2normalize(sum) });
  }
  return entries;
}

export function countEmbeddings(kind: Kind): number {
  const row = getDB().prepare(`SELECT COUNT(*) AS n FROM embeddings WHERE kind = ?`).get(kind) as { n: number };
  return row.n;
}

// ============================================================
// 후보 수집
// ============================================================

/**
 * 확정 매칭된 크롭을 갤러리에 바로 넣지 않고 후보로 모아둔다.
 *
 * 자동 등록을 하지 않는 이유 - 잘못 들어간 항목이 조용히 이후 매칭을 바꾸고, 되돌리려면
 * 어느 항목이 잘못됐는지 알아야 한다. 그런데 분석 중 잘라낸 크롭은 디스크에 파일이 없어
 * 눈으로 확인할 수가 없다. 결국 전부 지우는 맹목 롤백밖에 남지 않는다.
 * 후보를 파일로 남기고 사람이 추려서 data/ 로 옮기면 갤러리에는 승인된 것만 들어간다.
 * 여기엔 학습이 없고 등록 = 임베딩 추출이라 검토 후 등록 비용이 사실상 없다.
 */
export interface CandidateRow {
  id: number;
  kind: string;
  name: string;
  file_path: string;
  score: number;
  source: string;
  created_at: string;
}

/** 같은 신원의 기존 후보 임베딩. 중복 판정에 쓴다. */
export function getCandidateVectors(kind: Kind, name: string): Float32Array[] {
  const rows = getDB()
    .prepare(`SELECT embedding FROM candidates WHERE kind = ? AND name = ?`)
    .all(kind, name) as { embedding: Uint8Array }[];
  return rows.map((r) => l2normalize(bufferToFloat32(r.embedding)));
}

export function countCandidates(kind: Kind, name: string): number {
  const row = getDB()
    .prepare(`SELECT COUNT(*) AS n FROM candidates WHERE kind = ? AND name = ?`)
    .get(kind, name) as { n: number };
  return row.n;
}

export function insertCandidate(
  kind: Kind,
  space: Space,
  name: string,
  filePath: string,
  embedding: Float32Array,
  score: number,
  source: string,
): void {
  getDB()
    .prepare(
      `INSERT OR IGNORE INTO candidates (kind, space, name, file_path, embedding, score, source)
       VALUES (?, ?, ?, ?, ?, ?, ?)`,
    )
    .run(kind, space, name, filePath, Buffer.from(embedding.buffer, embedding.byteOffset, embedding.byteLength), score, source);
}

export function listCandidates(kind?: Kind, name?: string): CandidateRow[] {
  const where: string[] = [];
  const args: string[] = [];
  if (kind) { where.push("kind = ?"); args.push(kind); }
  if (name) { where.push("name = ?"); args.push(name); }
  const sql = `SELECT id, kind, name, file_path, score, source, created_at FROM candidates
               ${where.length ? "WHERE " + where.join(" AND ") : ""} ORDER BY kind, name, score DESC`;
  return getDB().prepare(sql).all(...args) as unknown as CandidateRow[];
}

export function deleteCandidateByPath(filePath: string): void {
  getDB().prepare(`DELETE FROM candidates WHERE file_path = ?`).run(filePath);
}

export function deleteCandidates(kind?: Kind, name?: string): number {
  const where: string[] = [];
  const args: string[] = [];
  if (kind) { where.push("kind = ?"); args.push(kind); }
  if (name) { where.push("name = ?"); args.push(name); }
  const sql = `DELETE FROM candidates ${where.length ? "WHERE " + where.join(" AND ") : ""}`;
  return Number(getDB().prepare(sql).run(...args).changes);
}
