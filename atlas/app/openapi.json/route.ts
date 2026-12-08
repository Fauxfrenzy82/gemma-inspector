export const dynamic = "force-dynamic";
export async function GET() {
 const base=(process.env.RENDER_API_BASE_URL||"https://gemma-inspector.onrender.com").replace(/\/$/,"");
 try { const r=await fetch(base+"/openapi.json",{cache:"no-store"}); return new Response(await r.arrayBuffer(),{status:r.status,headers:{"content-type":"application/json","cache-control":"public, max-age=300"}}); }
 catch { return Response.json({error:"Research API schema temporarily unavailable"},{status:502}); }
}
