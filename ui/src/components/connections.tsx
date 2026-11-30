import { useEffect, useState } from "react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import {
  getEnvironments,
  setSession,
  type Environment,
  type Session,
} from "@/lib/api"

const STATE: Record<string, string> = {
  unknown: "Checking…",
  none: "No session.",
  ended: "No session.",
  starting: "Starting: copying the files and asking for a machine…",
  queued: "Waiting in the cluster’s queue for a GPU…",
  running: "The program is starting on the machine…",
  connected: "Connected.",
  nobackend: "The back end is not running: .venv/bin/python tools/serve.py",
}
const METHOD: Record<string, string> = {
  ready: "Ready",
  loading: "Loading",
  missing: "Something is missing",
  failed: "Failed",
  offline: "Can run",
}

// Where a session can run, the one session there is, and every live method's state. The buttons only call the back end.
export function Connections({
  session,
  refresh,
}: {
  session: Session
  refresh: () => void
}) {
  const [envs, setEnvs] = useState<Environment[] | null>(null)
  const [error, setError] = useState("")
  const [busy, setBusy] = useState(false)
  const load = (fresh = false) =>
    getEnvironments(fresh).then(setEnvs, () => setEnvs([]))
  useEffect(() => void load(), [])
  const act = async (work: () => Promise<void>) => {
    setBusy(true)
    setError("")
    await work().catch((e) => setError(e.message))
    setBusy(false)
    refresh()
  }
  const on = ["starting", "queued", "running", "connected"].includes(
    session.state
  )
  const idle = ["none", "ended"].includes(session.state)

  return (
    <section className="flex flex-col gap-6">
      <header>
        <h1 className="text-2xl font-semibold">Connections</h1>
        <p className="max-w-prose text-muted-foreground">
          Live object and Live frames need a session: one program that runs the
          live methods, on a cluster GPU with your own login or on this machine.
        </p>
      </header>
      {error && <p className="text-sm text-destructive">{error}</p>}

      <Card>
        <CardHeader>
          <CardTitle>Session</CardTitle>
          <CardDescription>
            {STATE[session.state]}{" "}
            {session.state === "connected" &&
              `${session.gpu}${session.node ? ` on ${session.node}` : ""}, ${session.minutes_left} min left${session.job ? `, job ${session.job}` : ""}`}
            {session.state === "ended" &&
              session.reason &&
              `The last one ended: ${session.reason}.`}
            {on && session.state !== "connected" && session.log?.at(-1)}
          </CardDescription>
        </CardHeader>
        {on && (
          <CardFooter className="gap-2">
            <Button
              variant="outline"
              disabled={busy}
              onClick={() => act(() => setSession("DELETE"))}
            >
              Stop
            </Button>
            <span className="text-sm text-muted-foreground">
              It also ends by itself after 10 minutes with no page using it.
            </span>
          </CardFooter>
        )}
      </Card>

      <div className="grid gap-4 md:grid-cols-2">
        {(envs ?? []).map((e) => (
          <Card key={e.id}>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                {e.title}{" "}
                <Badge variant={e.ready ? "secondary" : "destructive"}>
                  {e.ready ? "Ready" : "Not ready"}
                </Badge>
              </CardTitle>
              <CardDescription>{e.detail}</CardDescription>
            </CardHeader>
            {e.fix && (
              <CardContent className="text-sm">
                In a terminal:{" "}
                <code className="rounded bg-muted px-1">{e.fix}</code>
              </CardContent>
            )}
            <CardFooter className="flex-wrap gap-2">
              {[15, 30, 60].map((minutes) => (
                <Button
                  key={minutes}
                  disabled={!e.ready || !idle || busy}
                  onClick={() =>
                    act(() => setSession("POST", { env: e.id, minutes }))
                  }
                >
                  Start for {minutes} min
                </Button>
              ))}
              {!e.ready && (
                <Button variant="outline" onClick={() => load(true)}>
                  Check again
                </Button>
              )}
            </CardFooter>
          </Card>
        ))}
        {!envs && (
          <p className="text-sm text-muted-foreground">
            Checking where a session can run…
          </p>
        )}
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Live methods</CardTitle>
          <CardDescription>
            {session.state === "connected"
              ? "As the running session reports them."
              : "No session: checked against the files on this machine only."}
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          {session.methods.map((m) => (
            <div
              key={m.name}
              className="flex flex-wrap items-baseline gap-2 text-sm"
            >
              <span className="font-medium">{m.title}</span>
              <span className="text-muted-foreground">
                {m.kind === "frame" ? "Live frames" : "Live object"}
              </span>
              <Badge
                variant={
                  ["ready", "offline"].includes(m.state)
                    ? "secondary"
                    : "destructive"
                }
              >
                {METHOD[m.state] ?? m.state}
              </Badge>
              <span className="min-w-0 break-words text-muted-foreground">
                {m.detail}
              </span>
            </div>
          ))}
        </CardContent>
      </Card>
    </section>
  )
}
