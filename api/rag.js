/**
 * 4·5주차 통합 실습 — api/rag.js
 * 요청마다 ① KIPRIS에서 특허 수집 → ② 임베딩 → ③ 질문과 코사인 유사도로 Top-k 검색 → ④ LLM 답변 생성
 * 을 한 번에 수행하는 '미니 RAG' 서버리스 함수. (Colab에서 만든 RAG를 Node.js로 옮긴 버전)
 *
 * 호출 예
 *   GET /api/rag?keyword=인공지능&question=이 기술과 유사한 선행특허는?
 *   GET /api/rag?dummy=1&question=...     (KIPRIS 없이 실습용 샘플로 동작 — 수업 중 비상용)
 *
 * 환경변수(Vercel > Settings > Environment Variables)
 *   OPENAI_API_KEY (필수), KIPRIS_API_KEY (dummy=1이면 불필요), API_TOKEN (선택: x-api-token 헤더와 일치해야 동작)
 *
 * 참고: 서버리스는 상태를 저장하지 않으므로 벡터DB 대신 '요청마다 임베딩'합니다. 수십 건 규모에서만 적합합니다.
 */
import { parseKipris } from "./search.js";

const KIPRIS_URL =
  "https://plus.kipris.or.kr/kipo-api/kipi/patUtiModInfoSearchSevice/getWordSearch";
const EMBED_MODEL = "text-embedding-3-small";
const CHAT_MODEL = "gpt-4o-mini";

const DUMMY = [
  { applicationNumber: "10-2024-0000001", inventionTitle: "AI 기반 이상탐지 시스템", abstract: "센서 데이터를 AI로 분석해 이상 여부를 판단하는 시스템" },
  { applicationNumber: "10-2024-0000002", inventionTitle: "딥러닝 영상 분류 장치", abstract: "합성곱 신경망을 이용해 이미지를 자동으로 분류하는 장치" },
  { applicationNumber: "10-2024-0000003", inventionTitle: "자연어처리 기반 챗봇", abstract: "사용자 질의를 이해하고 응답을 생성하는 대화형 AI 시스템" },
];

// ① 수집
export async function fetchPatents(keyword, numRows = 20) {
  const params = new URLSearchParams({
    word: keyword, patent: "true", utility: "false",
    numOfRows: String(numRows), pageNo: "1",
    ServiceKey: decodeURIComponent(process.env.KIPRIS_API_KEY),
  });
  const r = await fetch(`${KIPRIS_URL}?${params}`);
  if (!r.ok) throw new Error(`KIPRIS HTTP ${r.status}`);
  return parseKipris(await r.text()).map((it) => ({
    applicationNumber: String(it.applicationNumber ?? ""),
    inventionTitle: String(it.inventionTitle ?? ""),
    abstract: String(it.astrtCont ?? ""),
  }));
}

// ② 임베딩 (문서 여러 개 + 질문을 한 번의 호출로)
export async function embed(texts) {
  const r = await fetch("https://api.openai.com/v1/embeddings", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${process.env.OPENAI_API_KEY}` },
    body: JSON.stringify({ model: EMBED_MODEL, input: texts }),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(`OpenAI embeddings ${r.status}: ${data?.error?.message ?? ""}`);
  return data.data.map((d) => d.embedding);
}

// ③ 코사인 유사도 = 내적 / (길이 × 길이)
export function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

export function topK(queryVec, docVecs, k) {
  return docVecs
    .map((v, i) => ({ i, score: cosine(queryVec, v) }))
    .sort((x, y) => y.score - x.score)
    .slice(0, k);
}

// ④ 생성
async function generate(question, context) {
  const prompt = `아래는 검색된 관련 특허 정보입니다. 이 자료에 있는 내용만 근거로 질문에 답하세요.
자료에 없는 내용이면 '제공된 자료에서 확인되지 않습니다'라고 답하세요.
답변 마지막에 참고한 특허의 출원번호와 제목을 나열하세요.

[관련 특허]
${context}

[질문]
${question}`;
  const r = await fetch("https://api.openai.com/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${process.env.OPENAI_API_KEY}` },
    body: JSON.stringify({ model: CHAT_MODEL, temperature: 0.2, messages: [{ role: "user", content: prompt }] }),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(`OpenAI chat ${r.status}: ${data?.error?.message ?? ""}`);
  return data?.choices?.[0]?.message?.content ?? "답변 생성 실패";
}

export default async function handler(req, res) {
  if (process.env.API_TOKEN && req.headers["x-api-token"] !== process.env.API_TOKEN) {
    return res.status(401).json({ error: "인증이 필요합니다." });
  }
  const q = req.query ?? {};
  const keyword = String(q.keyword ?? "").trim();
  const question = String(q.question ?? "이 기술과 유사한 선행특허는?").trim();
  const k = Math.min(Math.max(parseInt(q.k ?? "3", 10) || 3, 1), 10);
  const useDummy = String(q.dummy ?? "") === "1";

  if (!process.env.OPENAI_API_KEY) return res.status(500).json({ error: "OPENAI_API_KEY 환경변수가 없습니다." });
  if (!useDummy && !keyword) return res.status(400).json({ error: "keyword 파라미터가 필요합니다. (또는 dummy=1)" });
  if (!useDummy && !process.env.KIPRIS_API_KEY) return res.status(500).json({ error: "KIPRIS_API_KEY 환경변수가 없습니다." });

  try {
    const patents = useDummy ? DUMMY : await fetchPatents(keyword);
    if (!patents.length) return res.status(200).json({ keyword, question, count: 0, answer: "검색된 특허가 없습니다.", retrieved: [] });

    const docs = patents.map((p) => `출원번호: ${p.applicationNumber}\n제목: ${p.inventionTitle}\n초록: ${p.abstract || "(초록 없음)"}`);
    const vecs = await embed([...docs, question]);               // 마지막이 질문 벡터
    const hits = topK(vecs[vecs.length - 1], vecs.slice(0, -1), k);

    const retrieved = hits.map((h) => ({
      applicationNumber: patents[h.i].applicationNumber,
      title: patents[h.i].inventionTitle,
      score: Number(h.score.toFixed(4)),
    }));
    const answer = await generate(question, hits.map((h) => docs[h.i]).join("\n\n"));

    return res.status(200).json({
      keyword: useDummy ? "(dummy)" : keyword, question, count: patents.length,
      source: useDummy ? "DUMMY" : "KIPRIS", retrieved, answer,
      notice: "AI가 만든 초안입니다. 출원번호·제목을 KIPRIS 원문과 대조하세요.",
    });
  } catch (err) {
    console.error(err);
    return res.status(500).json({ error: "RAG 처리 중 오류가 발생했습니다.", detail: err.message });
  }
}
