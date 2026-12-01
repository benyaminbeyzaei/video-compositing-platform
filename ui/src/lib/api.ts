// The back end's API (tools/serve.py, docs/PLATFORM.md). This front end only shows what these calls answer.
import { useEffect, useState } from "react"

export type Version = {
  name: string
  kind: "exact" | "estimated"
  config?: string
}
export type Item = { id: string; title: string; versions: Version[] }
export type Catalog = {
  backgrounds: Item[]
  objects: Item[]
  configs: { name: string; title: string }[]
}
export type Choice = {
  label: string
  default: string
  options: { id: string; label: string }[]
}
export type Method = {
  name: string
  kind: "object_layer" | "frame"
  title: string
  state: "ready" | "loading" | "missing" | "failed" | "offline"
  detail: string
  choices: Record<string, Choice>
}
export type Session = {
  state:
    | "unknown"
    | "none"
    | "starting"
    | "queued"
    | "running"
    | "connected"
    | "ended"
    | "nobackend"
  mode?: "cluster" | "local"
  gpu?: string
  node?: string
  job?: string
  minutes?: number
  minutes_left?: number
  reason?: string
  log?: string[]
  methods: Method[]
}
export type Environment = {
  id: "cluster" | "local"
  title: string
  ready: boolean
  detail: string
  fix: string
}

async function json<T>(path: string): Promise<T> {
  const r = await fetch(path)
  if (!r.ok) throw new Error(`${path}: ${r.status}`)
  return r.json()
}
export const getCatalog = () => json<Catalog>("/api/catalog")
export const getEnvironments = (fresh = false) =>
  json<Environment[]>(`/api/environments${fresh ? "?fresh" : ""}`)

export async function setSession(
  method: "POST" | "DELETE",
  body?: { env: string; minutes: number }
) {
  const r = await fetch("/api/session", {
    method,
    headers: { "Content-Type": "application/json" },
    body: body && JSON.stringify(body),
  })
  if (!r.ok) throw new Error(await r.text())
}

// The session, asked every 3 s while one is starting, else every 5 s; refresh() asks now.
export function useSession(): [Session, () => void] {
  const [session, set] = useState<Session>({ state: "unknown", methods: [] })
  const [tick, setTick] = useState(0)
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>
    let gone = false
    const poll = async () => {
      const s = await json<Session>("/api/session").catch((): Session => ({
        state: "nobackend",
        methods: [],
      }))
      if (gone) return
      set(s)
      timer = setTimeout(
        poll,
        ["starting", "queued", "running"].includes(s.state) ? 3000 : 5000
      )
    }
    poll()
    return () => {
      gone = true
      clearTimeout(timer)
    }
  }, [tick])
  return [session, () => setTick((n) => n + 1)]
}

// Why a live method cannot be used now, "" when it can.
export const blocked = (session: Session, m: Method) =>
  session.state !== "connected"
    ? "no session is connected"
    : m.state === "ready"
      ? ""
      : m.detail || m.state

// The same in a word or two, for the list of methods: the full reason (files with their paths) is under the picture and on Connections.
export const brief = (session: Session, m: Method) =>
  !blocked(session, m) || session.state !== "connected"
    ? blocked(session, m)
    : ({ missing: "files missing", loading: "loading", failed: "failed" } as Record<string, string>)[m.state] || m.state
