/**
 * WEEK 5 실습 예제 — api/search.js  (수정판)
 * 키워드로 KIPRIS Plus에서 특허를 검색(XML 응답)하고, LLM으로 동향을 요약해 JSON으로 돌려주는
 * Vercel 서버리스 함수.
 *
 * 환경변수(Vercel > Settings > Environment Variables)
 *   KIPRIS_API_KEY, OPENAI_API_KEY
 *   API_TOKEN (선택) — 설정하면 요청 헤더 x-api-token 이 같아야만 동작 (키 소진 방지)
 *
 * 호출 예: GET /api/search?keyword=LLM
 */
import { XMLParser } from "fast-xml-parser";

const KIPRIS_URL =
  "https://plus.kipris.or.kr/kipo-api/kipi/patUtiModInfoSearchSevice/getWordSearch";

const parser = new XMLParser({ ignoreAttributes: true, trimValues: true, parseTagValue: false });

// XML 문자열 -> 항목 배열. 오류 응답이면 Error 를 던진다.
export function parseKipris(xml) {
  const root = parser.parse(xml)?.response;
  if (!root) throw new Error("XML 응답 형식이 아닙니다: " + String(xml).slice(0, 200));

  const h = root.header ?? {};
  const code = String(h.resultCode ?? "").trim();
  if (String(h.successYN ?? "").toUpperCase() === "N" || !["", "0", "00"].includes(code)) {
    throw new Error(`KIPRIS 오류 응답: resultCode=${code}, resultMsg=${h.resultMsg ?? ""}`);
  }
  let items = root.body?.items;
  items = items && typeof items === "object" ? Object.values(items).flat() : [];
  return items.filter((x) => x && typeof x === "object");
}

export default async function handler(req, res) {
  if (process.env.API_TOKEN && req.headers["x-api-token"] !== process.env.API_TOKEN) {
    return res.status(401).json({ error: "인증이 필요합니다." });
  }
  const keyword = String(req.query?.keyword ?? "").trim();
  if (!keyword) return res.status(400).json({ error: "keyword 파라미터가 필요합니다." });
  if (!process.env.KIPRIS_API_KEY) {
    return res.status(500).json({ error: "KIPRIS_API_KEY 환경변수가 없습니다." });
  }

  try {
    const params = new URLSearchParams({
      word: keyword,
      patent: "true",
      utility: "false",
      numOfRows: "10",
      pageNo: "1",
      ServiceKey: decodeURIComponent(process.env.KIPRIS_API_KEY),
    });
    const r = await fetch(`${KIPRIS_URL}?${params}`);
    if (!r.ok) throw new Error(`KIPRIS HTTP ${r.status}`);
    const items = parseKipris(await r.text()).map((it) => ({
      applicationNumber: it.applicationNumber,
      inventionTitle: it.inventionTitle,
      applicantName: it.applicantName,
      applicationDate: it.applicationDate,
      abstract: it.astrtCont,
    }));

    const summary = await summarizeWithLLM(items);
    return res.status(200).json({ keyword, count: items.length, items, summary });
  } catch (err) {
    console.error(err);
    return res.status(500).json({ error: "특허 검색 중 오류가 발생했습니다.", detail: err.message });
  }
}

async function summarizeWithLLM(items) {
  if (!items.length) return "검색된 특허가 없습니다.";
  if (!process.env.OPENAI_API_KEY) return "(OPENAI_API_KEY 없음 — 요약 생략)";

  const titles = items.map((it) => it.inventionTitle).filter(Boolean).join(", ");
  const r = await fetch("https://api.openai.com/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${process.env.OPENAI_API_KEY}`,
    },
    body: JSON.stringify({
      model: "gpt-4o-mini",
      messages: [{ role: "user", content: `다음 특허 제목들의 기술 동향을 2~3문장으로 요약하세요.\n\n${titles}` }],
      temperature: 0.3,
    }),
  });
  const data = await r.json();
  return data?.choices?.[0]?.message?.content ?? "요약 생성 실패";
}
