import { NextRequest, NextResponse } from "next/server";
export const dynamic = "force-dynamic";
const BASE = (process.env.RENDER_API_BASE_URL || "https://gemma-inspector.onrender.com").replace(/\/$/, "");
async function proxy(req: NextRequest, context: { params: Promise<{ path: string[] }> }) {
 const {path:parts=[]}=await context.params; const path=parts.join("/"); const incoming=new URL(req.url);
 try { const upstream=await fetch(`${BASE}/api/${path}${incoming.search}`,{cache:"no-store",headers:{accept:"application/json"}});
 return new NextResponse(await upstream.arrayBuffer(),{status:upstream.status,headers:{"content-type":upstream.headers.get("content-type")||"application/json","cache-control":"no-store","x-content-type-options":"nosniff"}});}
 catch{return NextResponse.json({error:"Research backend temporarily unavailable"},{status:502});}
}
export const GET=proxy;
