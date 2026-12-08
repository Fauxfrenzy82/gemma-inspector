import { NextRequest, NextResponse } from "next/server";
export const dynamic = "force-dynamic";
const BASE = (process.env.RENDER_API_BASE_URL || "https://gemma-inspector.onrender.com").replace(/\/$/, "");
async function proxy(req: NextRequest, context: { params: { path: string[] } }) {
  const path = (context.params.path || []).join("/");
  const incoming = new URL(req.url);
  const target = `${BASE}/${path}${incoming.search}`;
  try {
    const upstream = await fetch(target, { cache: "no-store", headers: { accept: "application/json" } });
    const body = await upstream.arrayBuffer();
    return new NextResponse(body, { status: upstream.status, headers: {
      "content-type": upstream.headers.get("content-type") || "application/json",
      "cache-control": "no-store",
      "x-content-type-options": "nosniff",
    }});
  } catch {
    return NextResponse.json({ error: "Research backend temporarily unavailable", backend: BASE }, { status: 502 });
  }
}
export const GET = proxy;
