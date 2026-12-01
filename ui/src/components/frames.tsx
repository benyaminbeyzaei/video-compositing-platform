import { useState } from "react"
import { Pick } from "@/components/pick"
import { Screen, ToConnections } from "@/components/screen"
import { blocked, brief, type Session } from "@/lib/api"

// What the frame page posts (web/frame/frame.js): the method's hello, an error, and each second its figures.
type Got = {
  error?: string
  hello?: { click?: boolean; resize?: boolean }
  stats?: {
    fps: number | null
    size: number[]
    render_ms: number | null
    delay_ms: number | null
    rtt_ms: number | null
    placed?: boolean
    relit?: boolean
    shadowed?: boolean
  }
}

const ms = (v: number | null | undefined) =>
  v == null ? "–" : `${Math.round(v)} ms`

// Live frames: a method in the session makes whole frames; the browser shows them (/web/frame/) and sends input.
export function Frames({ session }: { session: Session }) {
  const methods = session.methods
    .filter((m) => m.kind === "frame")
    .sort(
      (a, b) =>
        Number(a.name.startsWith("test")) - Number(b.name.startsWith("test"))
    )
  const [picked, setPicked] = useState<Record<string, string>>({})
  const [got, setGot] = useState<Got>({})
  const method = methods.find((m) => m.name === picked.method) ?? methods[0]
  const choices = Object.entries(method?.choices ?? {})
  const value = (key: string, c: (typeof choices)[number][1]) =>
    c.options.some((o) => o.id === picked[key]) ? picked[key] : c.default
  const pick = (key: string) => (v: string) => {
    setGot({})
    setPicked((p) => ({ ...p, [key]: v }))
  }
  const why = !method
    ? "no live method makes whole frames"
    : blocked(session, method)
  const query =
    method &&
    new URLSearchParams({
      method: method.name,
      ...Object.fromEntries(choices.map(([k, c]) => [k, value(k, c)])),
    })
  const s = got.stats

  return (
    <section className="flex flex-col gap-4">
      <header>
        <h1 className="text-2xl font-semibold">Live frames</h1>
        <p className="max-w-prose text-muted-foreground">
          A live method makes every finished frame itself. The browser only
          shows the frames and sends what you do.
        </p>
      </header>
      <div className="flex flex-wrap gap-3">
        <Pick
          label="Method"
          value={method?.name ?? null}
          options={methods.map((m) => ({
            value: m.name,
            label:
              m.title +
              (brief(session, m) ? ` (${brief(session, m)})` : ""),
          }))}
          onChange={pick("method")}
        />
        {choices.map(([key, c]) => (
          <Pick
            key={key}
            label={c.label}
            value={value(key, c)}
            options={c.options.map((o) => ({ value: o.id, label: o.label }))}
            onChange={pick(key)}
          />
        ))}
      </div>
      <Screen
        src={why ? null : `/web/frame/?${query}`}
        notice={why ? <ToConnections why={why} /> : null}
        keys={["KeyW", "KeyA", "KeyS", "KeyD", "Minus", "Equal"]}
        sizeButtons={got.hello?.resize}
        onMessage={(d) =>
          d.type === "frames" && setGot((g) => ({ ...g, ...(d as Got) }))
        }
      >
        {got.hello?.click && (
          <span className="text-sm text-muted-foreground">
            Click the picture to place the object
          </span>
        )}
      </Screen>
      <p className="text-sm text-muted-foreground tabular-nums" role="status">
        {got.error
          ? got.error
          : s
            ? `${s.fps == null ? "–" : s.fps.toFixed(1)} frames/s · ${s.size.join(" × ")} · made in ${ms(s.render_ms)} · key to picture ${ms(s.delay_ms)} · round trip ${ms(s.rtt_ms)}${s.placed === false ? " · models loading" : ""}${s.relit ? " · relit" : ""}${s.shadowed ? " · shadow" : ""}`
            : ""}
      </p>
    </section>
  )
}
