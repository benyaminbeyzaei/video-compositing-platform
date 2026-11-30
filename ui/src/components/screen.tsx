import { useEffect, useRef, type MouseEvent, type ReactNode } from "react"
import { Button } from "@/components/ui/button"

const MOVE = ["KeyW", "KeyA", "KeyS", "KeyD"]

// The picture: the client's compose page (/web/) or frame page (/web/frame/) in a frame, or a notice over an empty one.
// Keys pressed anywhere on the view go into the frame (same origin); `onMessage` gets what the page posts back.
export function Screen(props: {
  src: string | null
  notice?: ReactNode
  keys: string[]
  onMessage: (data: { type?: string }) => void
  sizeButtons?: boolean // the frame page's resize(step)
  children?: ReactNode
}) {
  const ref = useRef<HTMLIFrameElement>(null)
  const frame = () => ref.current?.contentWindow ?? null
  const send = (type: string, code: string) => {
    const w = frame() as (Window & typeof globalThis) | null
    if (w?.KeyboardEvent) w.dispatchEvent(new w.KeyboardEvent(type, { code }))
  }
  const resize = (e: MouseEvent<HTMLButtonElement>) => {
    const w = frame() as (Window & { resize?: (step: number) => void }) | null
    w?.resize?.(Number(e.currentTarget.dataset.step))
  }
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const inField = (e.target as HTMLElement).closest?.(
        "input, textarea, [role=combobox], [role=listbox]"
      )
      if (
        !props.keys.includes(e.code) ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        inField
      )
        return
      e.preventDefault()
      if (!e.repeat) send(e.type, e.code)
    }
    const onMessage = (e: MessageEvent) =>
      e.source === frame() && props.onMessage(e.data)
    addEventListener("keydown", onKey)
    addEventListener("keyup", onKey)
    addEventListener("message", onMessage)
    return () => {
      removeEventListener("keydown", onKey)
      removeEventListener("keyup", onKey)
      removeEventListener("message", onMessage)
    }
  })
  return (
    <div className="flex flex-col gap-3">
      <div className="relative aspect-video overflow-hidden rounded-2xl bg-black">
        {props.src && (
          <iframe
            ref={ref}
            key={props.src}
            src={props.src}
            title="The picture"
            className="absolute inset-0 size-full border-0"
          />
        )}
        {props.notice && (
          <div className="absolute inset-0 grid place-items-center bg-card p-6 text-center text-sm text-card-foreground">
            <div>{props.notice}</div>
          </div>
        )}
      </div>
      {props.src && !props.notice && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm text-muted-foreground">Move</span>
          {MOVE.map((code) => (
            <Button
              key={code}
              variant="outline"
              size="sm"
              onPointerDown={() => send("keydown", code)}
              onPointerUp={() => send("keyup", code)}
              onPointerLeave={() => send("keyup", code)}
            >
              {code.slice(3)}
            </Button>
          ))}
          {props.sizeButtons &&
            [-1, 1].map((step) => (
              <Button
                key={step}
                variant="outline"
                size="sm"
                data-step={step}
                onClick={resize}
              >
                {step < 0 ? "Smaller" : "Larger"}
              </Button>
            ))}
          {props.children}
        </div>
      )}
    </div>
  )
}

export const ToConnections = ({ why }: { why: string }) => (
  <p>
    This stage needs a running session ({why}).{" "}
    <a className="font-medium underline" href="#connections">
      Open Connections
    </a>
  </p>
)
