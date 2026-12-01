import { useEffect, useState } from "react"
import { Compose, type Stage } from "@/components/compose"
import { Connections } from "@/components/connections"
import { Frames } from "@/components/frames"
import { getCatalog, useSession, type Catalog } from "@/lib/api"
import { cn } from "@/lib/utils"

const VIEWS = [
  ["truth", "Ground truth"],
  ["prepared", "Prepared"],
  ["object", "Live object"],
  ["frames", "Live frames"],
  ["connections", "Connections"],
] as const
const view = () =>
  VIEWS.find(([id]) => id === location.hash.slice(1))?.[0] ?? "truth"

// The whole site: four stages and Connections (docs/PLATFORM.md), over the back end's API.
export function App() {
  const [current, setCurrent] = useState(view)
  const [catalog, setCatalog] = useState<Catalog | null | "missing">(null)
  const [session, refresh] = useSession()
  useEffect(() => {
    const onHash = () => setCurrent(view())
    addEventListener("hashchange", onHash)
    getCatalog().then(setCatalog, () => setCatalog("missing"))
    return () => removeEventListener("hashchange", onHash)
  }, [])
  const status =
    session.state === "connected"
      ? `Session: ${session.gpu}, ${session.minutes_left} min left`
      : ["starting", "queued", "running"].includes(session.state)
        ? "Session starting…"
        : session.state === "nobackend"
          ? "Back end not running"
          : "No session"

  return (
    <div className="mx-auto flex min-h-svh max-w-6xl flex-col gap-6 p-4 md:p-6">
      <nav className="flex flex-wrap items-center gap-1 border-b pb-3 text-sm">
        <span className="mr-3 font-semibold">Compositing studio</span>
        {VIEWS.map(([id, title]) => (
          <a
            key={id}
            href={`#${id}`}
            aria-current={id === current ? "page" : undefined}
            className={cn(
              "rounded-full px-3 py-1 text-muted-foreground hover:text-foreground",
              id === current && "bg-secondary text-foreground"
            )}
          >
            {title}
          </a>
        ))}
        <a
          href={`${import.meta.env.BASE_URL}/story/`}
          className="rounded-full px-3 py-1 text-muted-foreground hover:text-foreground"
        >
          Story
        </a>
        <a
          href="#connections"
          className="ml-auto flex items-center gap-2 text-muted-foreground"
          role="status"
        >
          <span
            className={cn(
              "size-2 rounded-full border",
              session.state === "connected" && "border-primary bg-primary"
            )}
          />
          {status}
        </a>
      </nav>
      <main>
        {current === "connections" ? (
          <Connections session={session} refresh={refresh} />
        ) : current === "frames" ? (
          <Frames session={session} />
        ) : catalog === "missing" ? (
          <p className="text-muted-foreground">
            No catalogue yet: run tools/setup.py (the starter set) or
            tools/build_catalog.py, then reload.
          </p>
        ) : catalog ? (
          <Compose
            key={current}
            stage={current as Stage}
            catalog={catalog}
            session={session}
          />
        ) : null}
      </main>
    </div>
  )
}
