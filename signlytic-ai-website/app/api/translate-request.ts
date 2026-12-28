import { NextRequest, NextResponse } from "next/server";
import { MAX_TEXT_LENGTH } from "@/app/api/limits";

// Shared by the two translation routes. Anyone can call them, and each call
// spends the site's Groq quota, so the text length and the rate are limited.
const MAX_PER_MINUTE = 20;

const refuse = (error: string, status: number, headers?: HeadersInit) =>
  NextResponse.json({ error }, { status, headers });

// The text in `field` of the request's JSON, or the reply that refuses it.
export async function readText(
  req: NextRequest,
  field: "text" | "glosses"
): Promise<string | NextResponse> {
  let text: unknown;
  try {
    text = (await req.json())?.[field];
  } catch {
    return refuse("The request is not valid JSON", 400);
  }
  if (typeof text !== "string" || !text.trim()) return refuse(`Missing ${field}`, 400);
  if (text.length > MAX_TEXT_LENGTH) {
    return refuse(`Text is too long (at most ${MAX_TEXT_LENGTH} characters)`, 413);
  }
  if (await tooManyRequests(req)) {
    return refuse("Too many requests. Try again in a minute.", 429, { "Retry-After": "60" });
  }
  return text.trim();
}

// Counts each visitor's requests per minute in the Redis store the sign cache
// uses, because one server's memory is not shared with the others. Only a hash
// of the address is stored, and it expires after a minute. If Redis is missing
// or does not answer, the request is let through.
async function tooManyRequests(req: NextRequest): Promise<boolean> {
  const url = process.env.KV_REST_API_URL;
  const token = process.env.KV_REST_API_TOKEN;
  const address = req.headers.get("x-real-ip");
  if (!url || !token || !address) return false;
  try {
    const minute = Math.floor(Date.now() / 60_000);
    const hash = await crypto.subtle.digest(
      "SHA-256",
      new TextEncoder().encode(`${token}:${minute}:${address}`)
    );
    const id = Array.from(new Uint8Array(hash).slice(0, 12), (b) => b.toString(16).padStart(2, "0")).join("");
    const key = `translate-rate:${id}`;
    const res = await fetch(`${url}/pipeline`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
      body: JSON.stringify([["INCR", key], ["EXPIRE", key, "60"]]),
      signal: AbortSignal.timeout(1000),
    });
    if (!res.ok) return false;
    const [count] = await res.json();
    return Number(count?.result) > MAX_PER_MINUTE;
  } catch {
    return false;
  }
}
