# ui: the website again, with shadcn/ui

A second front end for the same back end (`tools/serve.py`): the four stages and Connections of [`../docs/PLATFORM.md`](../docs/PLATFORM.md), built with Astro, React and shadcn/ui (preset `b1G4KWQSI`, Base UI, pointer cursor). It changes nothing else: it calls the same API and embeds the same two client pages, `/web/` (compose) and `/web/frame/` (frame). The first front end, `app/`, keeps working beside it.

```bash
cd ui
pnpm install
pnpm build          # writes ui/dist/, which the back end serves as plain files
```

Then, with the back end running (`.venv/bin/python tools/serve.py --port 8000`), open `http://127.0.0.1:8000/ui/dist/`.

While changing it: `pnpm dev` and open `http://localhost:4321/ui/dist/`; it passes `/api`, `/web` and `/data` on to the back end (`BACKEND=http://127.0.0.1:8000` by default). `pnpm typecheck`, `pnpm lint`, `pnpm format`. More components: `pnpm dlx shadcn@latest add <name>`.

| File | What |
|---|---|
| `src/lib/api.ts` | the back end's calls and their types; `useSession` polls the session |
| `src/components/app.tsx` | the navigation and which view is shown (by the address's `#`) |
| `src/components/compose.tsx` | Ground truth, Prepared, Live object: pickers and the composed picture |
| `src/components/frames.tsx` | Live frames: the method, what it lets you pick, its frames |
| `src/components/connections.tsx` | the session, where it can run, the live methods' states |
| `src/pages/story.astro`, `src/styles/story.css` | the Story page: the build reads the text of `../app/article.html` and shows it in this look; its pictures stay in `app/article/`. Rebuild after the article changes |
| `src/components/screen.tsx` | the embedded picture, with the keys passed into it |
| `src/components/ui/` | shadcn/ui components, as its CLI wrote them |
