import react from "@vitejs/plugin-react";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

// The ONNX runtime wasm binary is 28 MiB, over the 25 MiB single-file limit of
// Cloudflare Pages Free. transformers.js loads the matching wasm and loader
// from the jsDelivr CDN at runtime (env.backends.onnx.wasm.wasmPaths), so the
// locally emitted copy is unused. Drop it from the static build.
function dropUnusedOnnxWasm(): Plugin {
  return {
    name: "drop-unused-onnx-wasm",
    generateBundle(_options, bundle) {
      for (const fileName of Object.keys(bundle)) {
        if (fileName.endsWith(".wasm") && fileName.includes("ort-wasm")) {
          delete bundle[fileName];
        }
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), dropUnusedOnnxWasm()],
  base: "./",
  test: {
    environment: "jsdom",
    setupFiles: "./src/test/setup.ts",
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
