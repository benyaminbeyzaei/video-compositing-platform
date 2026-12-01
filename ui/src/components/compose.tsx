import { useState } from "react"
import { Pick } from "@/components/pick"
import { Screen, ToConnections } from "@/components/screen"
import {
  blocked,
  brief,
  type Catalog,
  type Item,
  type Session,
  type Version,
} from "@/lib/api"

// The three stages the browser's shader composes (docs/PLATFORM.md): which versions of a background and of an object
// each one offers, or (object: null) a live method as the object.
export const STAGES = {
  truth: {
    title: "Ground truth",
    lead: "Blender’s own data for a rendered scene: the exact camera, depth, light and cut-out. Nothing is estimated.",
    bg: (v: Version) => v.kind === "exact",
    obj: (v: Version) => v.kind === "exact",
  },
  prepared: {
    title: "Prepared",
    lead: "A config prepared each background and each object once, from a plain video. The two configs may differ.",
    bg: (v: Version) => v.kind === "estimated",
    obj: (v: Version) => v.kind === "estimated",
  },
  object: {
    title: "Live object",
    lead: "A live method makes the object picture by picture; the browser composes it on a background.",
    bg: () => true,
    obj: null,
  },
} as const
export type Stage = keyof typeof STAGES

// What the compose page posts about itself (web/main.js).
type PageState = {
  error?: string
  x?: number
  z?: number
  frame?: number
  fps?: number
}

// The page's keys (web/README.md): walk, turn and raise the light, reset it.
const KEYS = [
  "KeyW",
  "KeyA",
  "KeyS",
  "KeyD",
  "Semicolon",
  "Quote",
  "Digit9",
  "Digit0",
  "KeyL",
]

// One shelf's two lists: the item, and which version of it (who made it). Returns the chosen version's page name.
function useShelf(items: Item[], offers: ((v: Version) => boolean) | null) {
  const offered = offers
    ? items
        .map((item) => ({ item, versions: item.versions.filter(offers) }))
        .filter((o) => o.versions.length)
    : []
  const [name, setName] = useState<string | null>(null)
  const mine =
    offered.find((o) => o.versions.some((v) => v.name === name)) ?? offered[0]
  const chosen =
    mine?.versions.find((v) => v.name === name) ?? mine?.versions[0]
  return { offered, mine, chosen, setName }
}

export function Compose({
  stage,
  catalog,
  session,
}: {
  stage: Stage
  catalog: Catalog
  session: Session
}) {
  const spec = STAGES[stage]
  const madeBy = (v: Version) =>
    v.kind === "exact"
      ? "Blender (ground truth)"
      : (catalog.configs.find((c) => c.name === v.config)?.title ??
        "An earlier preparation")
  const bg = useShelf(catalog.backgrounds, spec.bg)
  const obj = useShelf(catalog.objects, spec.obj)
  const methods = session.methods.filter((m) => m.kind === "object_layer")
  const [methodName, setMethod] = useState<string | null>(null)
  const method = methods.find((m) => m.name === methodName) ?? methods[0]
  const [state, setState] = useState<PageState>({})

  const shelf = (label: string, s: ReturnType<typeof useShelf>) => (
    <>
      <Pick
        label={label}
        value={s.mine?.item.id ?? null}
        options={s.offered.map((o) => ({
          value: o.item.id,
          label: o.item.title,
        }))}
        onChange={(id) => {
          const o = s.offered.find((x) => x.item.id === id)!
          s.setName(
            (
              o.versions.find((v) => v.config === s.chosen?.config) ??
              o.versions[0]
            ).name
          )
        }}
      />
      {stage !== "truth" && (
        <Pick
          label={`${label} made by`}
          value={s.chosen?.name ?? null}
          options={(s.mine?.versions ?? []).map((v) => ({
            value: v.name,
            label: madeBy(v),
          }))}
          onChange={s.setName}
        />
      )}
    </>
  )

  const why = spec.obj
    ? ""
    : !method
      ? "no live method makes an object"
      : blocked(session, method)
  const object = spec.obj
    ? obj.chosen && `obj=${encodeURIComponent(obj.chosen.name)}`
    : method && `live=gpu:${method.name}`
  const src =
    bg.chosen && object && !why
      ? `/web/?embed=1&normals=model&bg=${encodeURIComponent(bg.chosen.name)}&${object}`
      : null
  const notice = why ? (
    <ToConnections why={why} />
  ) : !src ? (
    <p>
      Nothing for this stage is on this machine yet. Run tools/setup.py for the
      starter set.
    </p>
  ) : null

  return (
    <section className="flex flex-col gap-4">
      <header>
        <h1 className="text-2xl font-semibold">{spec.title}</h1>
        <p className="max-w-prose text-muted-foreground">{spec.lead}</p>
      </header>
      <div className="flex flex-wrap gap-3">
        {shelf("Background", bg)}
        {spec.obj ? (
          shelf("Object", obj)
        ) : (
          <Pick
            label="Object made live by"
            value={method?.name ?? null}
            options={methods.map((m) => ({
              value: m.name,
              label:
                m.title +
                (brief(session, m) ? ` (${brief(session, m)})` : ""),
            }))}
            onChange={setMethod}
          />
        )}
      </div>
      <Screen
        src={src}
        notice={notice}
        keys={KEYS}
        onMessage={(d) =>
          d.type === "state" && setState((s) => ({ ...s, ...(d as PageState) }))
        }
      >
        <span className="text-sm text-muted-foreground">
          Light: ; and ' turn it, 9 and 0 lower and raise it, L resets
        </span>
      </Screen>
      <p className="text-sm text-muted-foreground tabular-nums" role="status">
        {state.error
          ? `The page reports: ${state.error}`
          : state.x !== undefined && state.z !== undefined
            ? `Position ${state.x.toFixed(2)} m across, ${state.z.toFixed(2)} m away · frame ${state.frame ?? "–"}${state.fps ? ` · ${Math.round(state.fps)} fps` : ""}`
            : ""}
      </p>
    </section>
  )
}
