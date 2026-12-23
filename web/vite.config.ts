import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The Pages workflow builds with VITE_BASE=/banshee-44/; local development stays at the root.
export default defineConfig({
  base: process.env.VITE_BASE || "/",
  plugins: [react()],
  test: { include: ["src/**/*.test.ts"] },
});
