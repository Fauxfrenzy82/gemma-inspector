export const dynamic = "force-static";
export function GET() {
  const body = `# Gemma Research Atlas

This is a public, read-only research portal for technical investigation of Google's Gemma model family.

## Start here
- /api/research/overview — compact live research overview
- /api/stats — collection counts and storage use
- /api/quality — data-quality and ingestion diagnostics
- /api/models — model catalogue
- /api/architectures — normalized architecture profiles
- /api/tensors?limit=5000 — tensor inventory (bounded; use pagination where supported)
- /api/documents — research document index
- /api/findings — evidence-classified findings
- /api/experiments — experiment registry
- /api/benchmarks — benchmark records
- /api/sources — source provenance
- /api/runs — ingestion history
- /openapi.json — backend API schema
- /api/research/export — curated JSON export

## Evidence policy
Distinguish verified, officially documented, experimentally observed, inferred and unknown claims. Static metadata analysis and synthetic numerical checks are not real model inference benchmarks. Cite record IDs and original source URLs.

## Access
All endpoints exposed through this portal are intended for public read-only research. Do not attempt write operations or infer access to private infrastructure.
`;
  return new Response(body, { headers: { "content-type": "text/plain; charset=utf-8", "cache-control": "public, max-age=300" }});
}
