/** @type {import('next').NextConfig} */
const nextConfig = {
  experimental: {
    serverComponentsExternalPackages: ["@huggingface/transformers", "onnxruntime-node", "sharp"],
    // Files read at runtime via fs + process.cwd() aren't traced automatically.
    outputFileTracingIncludes: {
      "/": ["./data/eval-results.json", "./eval/questions.json", "./data/graph.json"],
      "/api/retrieve": ["./data/chunks.json", "./data/graph.json", "./data/vectors.bin", "./models/**/*"],
    },
    // Keep the function under Vercel's 250 MB limit: Linux x64 only, no web runtime.
    outputFileTracingExcludes: {
      "*": [
        "node_modules/onnxruntime-node/bin/napi-v3/darwin/**",
        "node_modules/onnxruntime-node/bin/napi-v3/win32/**",
        "node_modules/onnxruntime-node/bin/napi-v3/linux/arm64/**",
        "node_modules/onnxruntime-web/**",
        "node_modules/@huggingface/transformers/.cache/**",
        "node_modules/@huggingface/transformers/dist/*.map",
        "node_modules/@huggingface/transformers/dist/*.wasm",
        "node_modules/@huggingface/transformers/dist/transformers.js",
        "node_modules/@huggingface/transformers/dist/transformers.min.js",
        "node_modules/@huggingface/transformers/dist/transformers.web*",
        "node_modules/@img/sharp-*darwin*/**",
        "data/raw/**",
      ],
    },
  },
};
export default nextConfig;
