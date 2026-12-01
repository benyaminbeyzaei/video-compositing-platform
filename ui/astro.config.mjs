// @ts-check

import tailwindcss from "@tailwindcss/vite"
import { defineConfig } from "astro/config"
import react from "@astrojs/react"

// The back end (tools/serve.py) serves the built site as plain files at /ui/dist/, so nothing in it changes.
// `pnpm dev` passes the back end's addresses on to it (BACKEND, default http://127.0.0.1:8000).
const backend = process.env.BACKEND ?? "http://127.0.0.1:8000"

// https://astro.build/config
export default defineConfig({
  base: "/ui/dist",
  vite: {
    plugins: [tailwindcss()],
    server: {
      proxy: Object.fromEntries(
        ["/api", "/web", "/data", "/app"].map((path) => [path, { target: backend, ws: true }])
      ),
    },
  },
  integrations: [react()],
})
