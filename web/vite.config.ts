import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // The server's content policy refuses data: fonts, so keep small assets as files.
  // index.html is the dashboard, studio.html the page for the research graph alone.
  build: { assetsInlineLimit: 0, rollupOptions: { input: ["index.html", "studio.html"] } },
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
